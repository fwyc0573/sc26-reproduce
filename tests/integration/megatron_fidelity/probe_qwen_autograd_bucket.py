"""Exercise the native backward and DDP post-hook on a named CPU parameter fixture."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from observe_qwen_bucket_backward import observe_native_backward
from probe_target_gradient_buckets import bucket_transport


def probe(evidence, *, observe=observe_native_backward):
    import torch
    from megatron.core.distributed import param_and_grad_buffer as buffers
    from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel
    from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
    from megatron.core.transformer.module import Float16Module
    from megatron.core.pipeline_parallel import schedules

    row, = (r for r in evidence['bucket_evidence'] if r['buffer'] == 'expert' and r['bucket'] == 0)
    names = row['parameters']
    module = torch.nn.Module()
    for name in names:
        parent = module
        *path, leaf = name.split('.')
        for part in path:
            if not hasattr(parent, part):
                parent.add_module(part, torch.nn.Module())
            parent = getattr(parent, part)
        parent.register_parameter(leaf, torch.nn.Parameter(torch.ones(())))
    wrapped = Float16Module(SimpleNamespace(fp16=False, bf16=True, virtual_pipeline_model_parallel_size=None), module)
    params = [module.get_parameter(name) for name in names]
    bucket = buffers._ParamAndGradBucket(params, None, torch.ones(len(params)), 0, len(params),
        1., 0, {p: (i, i + 1, i) for i, p in enumerate(params)}, [])
    dp = object()
    config = DistributedDataParallelConfig(overlap_grad_reduce=True, use_distributed_optimizer=False)
    group = buffers._ParamAndGradBucketGroup([bucket], config, dp, 2)
    chunk = SimpleNamespace(module=wrapped, expert_parallel_buffers=[SimpleNamespace(buckets=[bucket],
        data_parallel_group=dp)], param_to_bucket_group=dict.fromkeys(params, group), ddp_config=config,
        force_all_reduce=False)
    accumulators = []
    for param in params:
        param.main_grad = torch.zeros_like(param, dtype=torch.float32)
        param.grad_added_to_main_grad = False
        accumulator = param.expand_as(param).grad_fn.next_functions[0][0]
        accumulator.register_hook(DistributedDataParallel._make_backward_post_hook(chunk, param))
        accumulators.append(accumulator)
    transport = bucket_transport(torch, dp)
    backward_config = SimpleNamespace(timers=None, grad_scale_func=None, deallocate_pipeline_outputs=False)
    rank = 0
    distributed = torch.distributed

    def train_step(model, iteration):
        for mb in range(8):
            group.is_last_microbatch = mb == 7
            out = sum((i + 1) * param for i, param in enumerate(params))
            schedules.backward_step(None, out, torch.ones_like(out), backward_config)
        group.finish_grad_sync()
        group.reset()
        return iteration

    training = SimpleNamespace(train_step=train_step)
    original = schedules.backward_step
    with ExitStack() as stack:
        stack.enter_context(patch.object(torch.cuda, 'current_stream', return_value=object()))
        stack.enter_context(patch.object(distributed, 'get_rank', lambda: rank))
        stack.enter_context(patch.object(distributed, 'get_process_group_ranks', lambda g: [0, 2] if g is dp else None))
        stack.enter_context(patch.object(torch.distributed, 'all_reduce', transport.all_reduce))
        stack.enter_context(patch.object(buffers, '_coalescing_manager', transport.coalescing))
        with observe(training, schedules, distributed, evidence) as result:
            for iteration in range(5):
                assert training.train_step([chunk], iteration) == iteration and not result
            rank = 1
            assert training.train_step([chunk], 5) == 5 and not result
            rank = 0
            assert training.train_step([chunk], 5) == 5
        assert training.train_step is train_step and schedules.backward_step is original
    sync, = result['host_events']['start_grad_sync']
    arrivals = result['host_events']['registrations']
    assert result['registrations_at_backward_return'] == len(arrivals) == len(names)
    assert result['sync_entries_at_backward_return'] == 1 and sync['counts_match'] and not sync['first_batch']
    assert arrivals[-1]['parameter'] == sync['registering_parameter']
    assert {event['parameter'] for event in arrivals} == set(names)
    assert all(event['count_before'] == 0 and event['count_after'] == 1 for event in arrivals)
    assert len(transport.calls) == len(transport.waits) == 7
    assert all(float(param.main_grad) == (i + 1) * 7 * 8 for i, param in enumerate(params))
    return dict(result, cpu_fixture=True, python=sys.version, torch=torch.__version__, total_fixture_steps=7,
                fixture_steps_recorded=1, all_gradients_matched=True,
                scope='Native backward_step, AccumulateGrad and DDP post-hook on scalar CPU parameters; '
                      'step driver and transport are fixtures. No Qwen hardware order or device completion.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bucket-evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    result = probe(json.loads(options.bucket_evidence.read_bytes()))
    with options.output.open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
