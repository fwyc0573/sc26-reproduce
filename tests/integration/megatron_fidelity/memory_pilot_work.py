"""Participation at the optimizer and pipeline dispatches of the marked PP4 replay."""
from collections import defaultdict, deque
from contextlib import ExitStack, contextmanager
from functools import wraps
from importlib import import_module
from pathlib import Path
from unittest.mock import patch
from weakref import ref

from target_dense_timing_matrix import require


def tensor_location(t):
    # Both FusedAdam's .data aliases and the PP schedule's views can share a storage.
    return (t.device, t.data_ptr(), t.dtype, tuple(t.shape), tuple(t.stride()), t.storage_offset())


@contextmanager
def optimizer_dispatch(optimizer, parameters, completed, diagnose):
    """Count only returned update dispatches. No device reads, clones or weight-change test."""
    import torch
    names = {id(p): name for name, p in parameters}
    with ExitStack() as stack:
        for child in getattr(optimizer, 'chained_optimizers', (optimizer,)):
            inner = getattr(child, 'optimizer', child)
            for model_group, main_group in zip(getattr(child, 'float16_groups', ()),
                                               getattr(child, 'fp32_from_float16_groups', ()), strict=True):
                for model, main in zip(model_group, main_group, strict=True):
                    names[id(main)] = names[id(model)]
            owners = {tensor_location(p): names[id(p)] for group in inner.param_groups for p in group['params']}

            def witness(fn, tensors, owners=owners):
                @wraps(fn)
                def run(*args, **kwargs):
                    result = fn(*args, **kwargs)
                    diagnose(lambda: completed.extend(owners[tensor_location(p)] for p in tensors(args)))
                    return result
                return run

            if isinstance(inner, torch.optim.SGD):  # CPU training fixture
                module = import_module('torch.optim.sgd')
                name = '_single_tensor_sgd'
                stack.enter_context(patch.object(module, name, witness(getattr(module, name), lambda args: args[0])))
            else:
                from transformer_engine.pytorch.optimizers import FusedAdam
                require(isinstance(inner, FusedAdam), 'No registered optimizer update dispatch')
                # The registered BF16 workload updates FP32 main parameters. MultiTensorApply
                # calls this function after filtering empty tensors and splitting large lists.
                name = 'multi_tensor_adam'
                stack.enter_context(patch.object(inner, name, witness(getattr(inner, name), lambda args: args[2][1])))
        yield


def pipeline_lane(case, rank):
    return list(range(rank % case.cp, case.world, case.cp))


def pipeline_fields(case, rank):
    previous, following = case.pipeline_neighbors(rank)
    return {'input': ('irecv', previous), 'output': ('isend', following),
            'input_gradient': ('isend', previous), 'output_gradient': ('irecv', following)}


class PipelinePosts:
    """Pair a returned c10d post with the same tensor at the schedule (FIFO per leg)."""
    def __init__(self, case, rank):
        self.case, self.rank = case, rank
        self.fields = pipeline_fields(case, rank)
        self.pending = defaultdict(deque)
        self.records = []

    @contextmanager
    def installed(self):
        import torch.distributed as dist
        from megatron.core import parallel_state
        from capture_target_native import load_module
        group = parallel_state.get_pipeline_model_parallel_group()
        self.members = dist.get_process_group_ranks(group)
        require(self.members == pipeline_lane(self.case, self.rank), 'Wrong pipeline group')
        capture = load_module('memory_pp_posts', Path(__file__).resolve().parents[3] / 'megatron/profiler/core020_capture.py')

        def post(execute, endpoints, primitive):
            works = execute()
            require(bool(works), 'Pipeline post returned no Work')
            for direction, tensor, peer in endpoints:
                key = direction, peer
                require(key in self.fields.values(), 'Wrong pipeline post peer or direction')
                observed = dict(direction=direction, peer=peer, members=self.members,
                                shape=list(tensor.shape), dtype=str(tensor.dtype))
                if direction == 'isend':
                    self.records.append(observed | self.match(key, tensor))
                else:
                    self.save(key, tensor, observed)
            return works

        with capture.intercept_cp(group, lambda g: g is group, post):
            yield
        require(not any(self.pending.values()), 'Unpaired pipeline post or scheduled send')

    def save(self, key, tensor, row):
        self.pending[key].append((ref(tensor), tensor_location(tensor), row))

    def match(self, key, tensor):
        require(bool(self.pending[key]), 'Missing pipeline post or scheduled send')
        original, location, row = self.pending[key].popleft()
        require(original() is tensor and location == tensor_location(tensor), 'Pipeline post and schedule buffer differ')
        return row

    def schedule(self, field, value, mb):
        direction, peer = key = self.fields[field]
        if peer is None:
            return
        tensor = value[0] if isinstance(value, list) else value
        scheduled = dict(field=field, microbatch=mb)
        if direction == 'irecv':
            self.records.append(self.match(key, tensor) | scheduled)
        else:
            self.save(key, tensor, scheduled)
