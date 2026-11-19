"""Verify pinned TP and shared embedding gradient finalization metadata on CPU."""

import argparse
from contextlib import ExitStack
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from probe_target_capture import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    sys.path.insert(0, str(options.target_source))
    import torch
    finalization = import_module('megatron.core.distributed.finalize_model_grads')
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / 'megatron-sim-engine'))
    from src.core import simu_engine
    capture = load('gradient_finalization_capture', root / 'megatron/profiler/core020_capture.py')
    cmd = load('gradient_finalization_cmd', root / 'megatron/profiler/cmd.py')

    class Command(cmd.CMD):
        def __init__(self, **kwargs):
            super().__init__(use_cuda=False, **kwargs)

    class Group:
        def __init__(self, members, rank):
            self.members, self.local_rank = members, members.index(rank)
        def size(self):
            return len(self.members)
        def rank(self):
            return self.local_rank

    cases = []
    for metadata_only in (False, True):
        for sequence_parallel in (False, True):
            for rank in (0, 4):
                tp = Group([rank, rank + 1], rank)
                embedding = Group([0, 4], rank)
                model = torch.nn.Module()
                model.pre_process = True
                model.share_embeddings_and_output_weights = True
                model.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
                model.sequence_weight = torch.nn.Parameter(torch.ones(2))
                model.sequence_weight.sequence_parallel = True
                model.average_weight = torch.nn.Parameter(torch.ones(3))
                model.average_weight.average_gradients_across_tp_domain = True
                model.q_layernorm = torch.nn.Linear(2, 2, bias=False)
                model.embedding = torch.nn.Parameter(torch.ones(2, 3))
                model.shared_embedding_or_output_weight = lambda: model.embedding
                for parameter in model.parameters():
                    parameter.main_grad = torch.arange(1, parameter.numel() + 1,
                        dtype=torch.float32).reshape(parameter.shape)
                before = {name: parameter.main_grad.clone() for name, parameter in model.named_parameters()}
                original_gradients = {name: parameter.main_grad for name, parameter in model.named_parameters()}
                config = SimpleNamespace(sequence_parallel=sequence_parallel,
                    qk_layernorm=not sequence_parallel, mtp_num_layers=None)
                meter = capture.CoarseCapture(Command, 0, 'on')
                meter.rank, meter.stage = rank, int(rank == 4)
                meter.current = {'ordinal': 0, 'commands': []}
                meter.cmd_args.is_scaling_mode = metadata_only
                calls = []
                def transport(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
                    calls.append((tensor, op, group, async_op))
                    if op == torch.distributed.ReduceOp.SUM:
                        tensor.mul_(group.size())
                    return None

                with ExitStack() as stack:
                    stack.enter_context(patch.object(torch.cuda, 'synchronize', lambda: None))
                    stack.enter_context(patch.object(torch.distributed, 'is_initialized', lambda: True))
                    stack.enter_context(patch.object(torch.distributed, 'get_rank', lambda: rank))
                    stack.enter_context(patch.object(torch.distributed, 'get_process_group_ranks', lambda group: group.members))
                    stack.enter_context(patch.object(torch.distributed, 'all_reduce', transport))
                    for name, group_type in (('_allreduce_non_tensor_model_parallel_grads', 'tp'),
                                             ('_allreduce_embedding_grad', 'ep')):
                        stack.enter_context(patch.object(finalization, name,
                            meter.finalization_allreduce(getattr(finalization, name), group_type)))
                    with meter.operation('dp_allreduce', 'finalize'):
                        finalization._allreduce_non_tensor_model_parallel_grads([model], config, tp)
                        finalization._allreduce_word_embedding_grads([model], config, embedding, embedding)
                        finalization._allreduce_embedding_grad([model], None, embedding, lambda model: model.embedding)
                assert len(calls) == 3
                assert [call[1] for call in calls] == [torch.distributed.ReduceOp.SUM,
                    torch.distributed.ReduceOp.AVG, torch.distributed.ReduceOp.SUM]
                assert [call[2] for call in calls] == [tp, tp, embedding]
                assert all(not call[3] for call in calls)
                reduced = 'sequence_weight' if sequence_parallel else 'q_layernorm.weight'
                for name, parameter in model.named_parameters():
                    expected = before[name] * (2 if name in (reduced, 'embedding') else 1)
                    assert torch.equal(parameter.main_grad, expected), name
                    assert parameter.main_grad is original_gradients[name], name
                command = meter.current['commands'][0]
                assert len(command['sub_operations']) == 3
                name, fields = simu_engine.parse_megatron_cmd(command['trace'].split(':', 2)[2])
                assert name == 'dp_allreduce'
                predictions = []
                with patch.object(simu_engine, 'get_comm_op_exc_time',
                        lambda **kwargs: predictions.append(kwargs) or 0.1):
                    operations = simu_engine.extract_sub_operations(fields['sub_operations'],
                        float(fields['timestamp']) - float(fields['duration']), float(fields['timestamp']),
                        float(fields['duration']), rank, False,
                        SimpleNamespace(tp_groups=tp.members, ep_groups=embedding.members))
                comms = [operation for operation in operations if operation.op_kind == 'comm']
                assert [operation.group_kind for operation in comms] == ['tp', 'tp', 'ep']
                assert [prediction['comm_group'] for prediction in predictions] == [tp.members, tp.members, embedding.members]
                sizes = [(2 if sequence_parallel else 4) * 4, 12, 24]
                assert [simu_engine.get_tensor_data_size(op.tensor_shape, op.tensor_dtype) for op in comms] == sizes
                manager = simu_engine.TimelinesManager.__new__(simu_engine.TimelinesManager)
                manager.optimization_enabled = False
                manager.comm_matching_relationship = {}
                for operation, members in zip(comms, (tp.members, tp.members, embedding.members), strict=True):
                    assert manager._get_comm_matching_operation_name_and_wrank_id(operation,
                        'allreduce', operation.group_kind, SimpleNamespace(wrank_id=rank))[1] == [peer for peer in members if peer != rank]
                if metadata_only:
                    assert all('duration=0.0,' in row for row in command['sub_operations'])
                assert cmd.CMD.get_current_cmd() is None
                cases.append({'metadata_only': metadata_only, 'sequence_parallel': sequence_parallel,
                    'qk_layernorm': not sequence_parallel, 'rank': rank,
                    'native_collectives': 3, 'prediction_bytes': sizes,
                    'group_kinds': ['tp', 'tp', 'ep'], 'tp_group': tp.members,
                    'embedding_group': embedding.members, 'gradients_and_copy_back_exact': True,
                    'gradient_tensor_identity_preserved': True, 'trace': command['trace']})
    result = {'passed': True, 'execution_completed': True, 'python': sys.version,
        'torch': torch.__version__, 'cases': cases,
        'scope': 'Actual pinned TP and shared-word-embedding CPU gradient finalization with transport fixtures, exact local gradients/copy-back and parser/group/prediction/matching. Distributed numerical reduction, GPU timing, target overlap and complete simulator accuracy remain unqualified.'}
    with options.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print('TARGET_GRADIENT_FINALIZATION_PASS', len(cases), flush=True)


if __name__ == '__main__':
    main()
