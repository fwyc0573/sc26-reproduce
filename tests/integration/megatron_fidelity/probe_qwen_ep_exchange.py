"""Exercise the selected native EP mapping on two CPU Gloo ranks using retained operands."""

import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from observe_qwen_ep_exchange import ExpertExchange, exchange_record, observe_native_exchange


def probe(layers, manifest, payloads):
    import numpy as np
    import torch
    from torch import distributed as dist
    from megatron.core.tensor_parallel import layers as tp_layers, mappings

    targets = {exchange_record(e, manifest)['group_ordinal']: (exchange_record(e, manifest), v)
               for e, v in zip(layers, payloads, strict=True)}
    ref, payload = next(iter(targets.values()))
    group = dist.group.WORLD
    rank = dist.get_rank()
    selected = ref['group_ordinal']
    marks = []
    native_returns = []
    token = object()

    @contextmanager
    def mark(label):
        marks.append((label, 'enter'))
        yield
        marks.append((label, 'exit'))

    def train_step(iteration):
        if iteration != ref['step']:
            return token
        tiny = torch.ones(2)
        for row in manifest['records']:
            if row['group_ordinal'] in targets:
                current, tensors = targets[row['group_ordinal']]
                send, receive = tensors['input'], tensors['output']
                local, remote = current['output_splits']
                if rank == 0:
                    src, ins, outs = send, current['input_splits'], current['output_splits']
                else:
                    src, ins, outs = receive[local:], [remote, 0], [current['input_splits'][1], 0]
                # The pinned unequal-split mapping otherwise allocates on current_device().
                with patch.object(torch.cuda, 'current_device', return_value=torch.device('cpu')):
                    value = mappings._AllToAll.apply(group, src, outs, ins, False)
                assert torch.equal(value, receive if rank == 0 else send[local:])
            elif row['kind'] == 'all_to_all':
                native_returns.append(dist.all_to_all_single(torch.empty_like(tiny), tiny, group=group))
            elif row['kind'] == 'all_gather':
                native_returns.append(mappings.dist_all_gather_func(torch.empty(4), tiny, group=group))
            else:
                raise ValueError(row['kind'])
        return token

    training = SimpleNamespace(train_step=train_step)
    originals = (dist.all_to_all_single, dist.distributed_c10d.all_to_all_single,
                 mappings.dist_all_gather_func, tp_layers.dist_reduce_scatter_func)
    with patch('capture_target_qwen_parallel_inputs.target_parallel_groups', return_value=(group,)), \
            observe_native_exchange(training, dist, layers, manifest, mark) as result:
        assert training.train_step(iteration=ref['step'] - 1) is token and not result
        assert training.train_step(iteration=ref['step']) is token
    assert all(a is b for a, b in zip(originals, (dist.all_to_all_single,
        dist.distributed_c10d.all_to_all_single, mappings.dist_all_gather_func, tp_layers.dist_reduce_scatter_func), strict=True))
    assert training.train_step is train_step and all(value is None for value in native_returns)
    if rank != ref['rank']:
        assert not marks and not result
        return
    labels = [f"qwen:ep:{rank}:{ref['step']}:{n}" for n in sorted(targets)]
    assert marks == [(label, action) for label in labels for action in ('enter', 'exit')]
    assert set(result) == set(map(str, targets)) and all(v['group_calls'] == len(manifest['records']) for v in result.values())
    # Fault injection on a separate observer: a rejected split must not run transport;
    # mutating the retained receive storage after return must invalidate identity.
    observer = ExpertExchange([(ref, None)], mark)
    observer.calls = selected
    def rejected():
        raise AssertionError('Unexpected transport for a mismatched split')
    arguments = dict(output_splits=np.array(ref['output_splits']), input_splits=[0], async_op=ref['async_op'])
    operands = payload['input'], payload['output'].clone()
    try:
        observer.collective(ref['kind'], *operands, ref['members'], rejected, **arguments)
    except ValueError as exc:
        assert 'differs from the original native call' in str(exc)
    else:
        raise AssertionError('Incorrect split accepted')
    observer.calls = selected
    arguments['input_splits'] = np.array(ref['input_splits'])
    assert observer.collective(ref['kind'], *operands, ref['members'], lambda: token, **arguments) is token
    operands[1].view(torch.uint8).reshape(-1)[0].bitwise_xor_(1)
    try:
        observer.finish()
    except ValueError as exc:
        assert 'output_identity raw_sha256' in str(exc)
    else:
        raise AssertionError('Changed output accepted')
    return dict(result, python=__import__('sys').version.split()[0], torch=torch.__version__, backend='gloo',
                group_kinds=dict(Counter(r['kind'] for r in manifest['records'])),
                selected_ranges=len(targets), aliases_restored=True, split_refusal=True, mutation_refusal=True,
                scope='One two-rank native CPU mapping with historical rank-0 bytes; peer send reconstructed '
                      'from the receive suffix. Other calls exercise order only; no CUDA activity measured.')


if __name__ == '__main__':
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bucket-evidence', 'operands'):
        parser.add_argument('--' + name, required=True, type=Path, action='append')
    for name in ('manifest', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    layers = [json.loads(path.read_bytes()) for path in args.bucket_evidence]
    raw = args.manifest.read_bytes()
    assert all(sha256(raw).hexdigest() == e['source_digests']['ep_manifest'] for e in layers)
    payloads = [torch.load(path, map_location='cpu', weights_only=True) for path in args.operands]
    torch.distributed.init_process_group(backend='gloo')
    try:
        assert torch.distributed.get_world_size() == 2
        result = probe(layers, json.loads(raw), payloads)
        if result:
            with args.output.open('x') as f:
                json.dump(result, f, indent=2)
                f.write('\n')
    finally:
        torch.distributed.destroy_process_group()
