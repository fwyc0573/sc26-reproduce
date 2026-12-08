"""Observe the pinned Qwen expert bucket's ready hook on CPU with two input orders."""

import argparse
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

from probe_target_gradient_buckets import bucket_transport


@contextmanager
def observe_ready_hooks(group, parameter_names):
    """Record which registration actually calls start_grad_sync for this group."""
    if set(parameter_names) != group.params:
        raise ValueError("The parameter names must cover this bucket group exactly")
    register, start = group.register_grad_ready, group.start_grad_sync
    active = ContextVar('ready_parameter', default=None)
    records = {'registrations': [], 'start_grad_sync': []}

    def record_ready(param, *args, **kwargs):
        before = group.per_param_grad_ready_counts.get(param, 0)
        event = {'parameter': parameter_names[param], 'count_before': before}
        records['registrations'].append(event)
        token = active.set(parameter_names[param])
        try:
            return register(param, *args, **kwargs)
        finally:
            active.reset(token)
            event['count_after'] = group.per_param_grad_ready_counts.get(param, 0)

    def record_start(*args, **kwargs):
        records['start_grad_sync'].append({
            'registering_parameter': active.get(),
            'counts_match': group.per_param_grad_ready_counts == group.golden_per_param_grad_ready_counts,
            'first_batch': group.is_first_batch,
        })
        return start(*args, **kwargs)

    with patch.object(group, 'register_grad_ready', record_ready), patch.object(group, 'start_grad_sync', record_start):
        yield records


def probe(torch, buffers, config_type, names, target):
    parameters = {name: torch.nn.Parameter(torch.ones(1)) for name in names}
    members = list(parameters.values())
    group = object()
    transport = bucket_transport(torch, group)
    bucket = buffers._ParamAndGradBucket(members, None, torch.ones(len(members)), 0, len(members),
        1.0, 0, {param: (i, i + 1, i) for i, param in enumerate(members)}, [])
    config = config_type(overlap_grad_reduce=True, use_distributed_optimizer=False)
    ddp = buffers._ParamAndGradBucketGroup([bucket], config, group, 2)
    by_parameter = {param: name for name, param in parameters.items()}
    other = [name for name in names if name != target]
    windows = {}
    with ExitStack() as stack:
        stack.enter_context(patch.object(torch.cuda, 'current_stream', return_value=object()))
        stack.enter_context(patch.object(torch.distributed, 'get_rank', return_value=0))
        stack.enter_context(patch.object(torch.distributed, 'all_reduce', transport.all_reduce))
        stack.enter_context(patch.object(buffers, '_coalescing_manager', transport.coalescing))
        for title, order in [('learn_counts', names), ('necessary_parameter_first', [target, *other]),
                             ('necessary_parameter_last', [*other, target])]:
            before = len(transport.calls)
            with observe_ready_hooks(ddp, by_parameter) as events:
                for name in order:
                    ddp.register_grad_ready(parameters[name])
                after_hooks = len(transport.calls) - before
                ddp.finish_grad_sync()
            entries = events['start_grad_sync']
            assert [event['registering_parameter'] for event in entries] == [None if title == 'learn_counts' else order[-1]]
            assert [event['first_batch'] for event in entries] == [title == 'learn_counts']
            assert [(e['parameter'], e['count_before'], e['count_after']) for e in events['registrations']] == [(n, 0, 1) for n in order]
            assert (len(transport.calls) - before, after_hooks) == (1, int(title != 'learn_counts'))
            assert entries[0]['counts_match'] is (title != 'learn_counts')
            windows[title] = {**events, 'transport_calls_during_hooks': after_hooks, 'transport_calls_total': 1}
            ddp.reset()
        assert len(transport.waits) == len(windows)
    return windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-source', type=Path, required=True)
    parser.add_argument('--bucket-evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.target_source.resolve()))
    import torch
    from megatron.core.distributed import param_and_grad_buffer as buffers
    from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig

    source = args.target_source / 'megatron/core/distributed/param_and_grad_buffer.py'
    assert Path(buffers.__file__).resolve() == source.resolve()
    payload = args.bucket_evidence.read_bytes()
    evidence = json.loads(payload)
    assert (evidence['case'], evidence['rank'], evidence['step']) == ('expert_replicas_overlap', 0, 5)
    example = evidence['example']
    assert example['microbatch'] == 7 and example['exact_matching_EP_group_ordinals'] == example['exact_matching_EP_output_group_ordinals'] == [321]
    bucket, = (row for row in evidence['bucket_evidence'] if row['buffer'] == 'expert' and row['bucket'] == 0)
    names = bucket['parameters']
    target = 'decoder.layers.4.mlp.experts.linear_fc2.weight15'
    assert bucket['group'] == [0, 2] and len(set(names)) == len(names) == bucket['param_count'] and target in names
    result = {'scope': 'CPU fixture orders, native readiness methods and CPU transport stand-ins; no device timing or actual hook order.',
              'necessary_parameter': target, 'members': len(names), 'source_file': str(source),
              'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'evidence_sha256': hashlib.sha256(payload).hexdigest(),
              'python': sys.version, 'torch': torch.__version__, 'windows': probe(torch, buffers, DistributedDataParallelConfig, names, target)}
    with args.output.open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    print({k: v['start_grad_sync'] for k, v in result['windows'].items()})


if __name__ == '__main__':
    main()
