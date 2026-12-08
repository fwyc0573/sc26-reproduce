"""Check the native c10d dispatch scopes on two CPU ranks using the selected EP split sizes."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch import distributed as dist
from torch.distributed.distributed_c10d import _coalescing_manager

from observe_qwen_ep_exchange import exchange_record
from qwen_process_group_calls import ProcessGroupCalls


def run(row):
    group = dist.group.WORLD
    rank = dist.get_rank()
    assert dist.get_world_size() == 2 and not row['async_op'] and row['members'] == [0,1]
    local, remote = row['input_splits'], row['output_splits']
    sent, received = (local, remote) if rank == 0 else ([remote[1],local[0]], [local[1],local[0]])
    source = torch.arange(sum(sent)) + rank * sum(local + remote)
    out = torch.empty(sum(received), dtype=source.dtype)
    grad = torch.tensor([rank + 1., 2 * (rank + 1.)]); events = []

    @contextmanager
    def mark(label):
        events.append(label)
        yield

    obs = ProcessGroupCalls(dist, mark, torch.cuda.current_stream)
    ref = dict(row, input_splits=sent, output_splits=received)
    with obs.exchange('ep', source, out, ref) as ep:
        dist.all_to_all_single(out, source, received, sent, group=group)
    if rank == 0:
        assert torch.equal(out, torch.cat([torch.arange(local[0]), torch.arange(remote[1]) + sum(local + remote)]))
    with obs.bucket('ddp', grad, group) as ddp:
        with _coalescing_manager(group, async_ops=True) as cm:
            dist.all_reduce(grad, group=group, async_op=True)
            events.append('public_all_reduce_return')
    cm.wait()
    assert events == ['ep:alltoall_base','public_all_reduce_return','ddp:allreduce_coalesced']
    assert grad.tolist() == [3.,6.] and ep[0]['async_op'] is False and ddp[0]['async_op'] is True
    assert ep[0]['returns_work'] and ddp[0]['returns_work'] and ep[0]['thread'] == ddp[0]['thread']
    # A distinct buffer of equal size must not stand in for the DDP bucket.
    try:
        with obs.bucket('other', grad.clone(), group):
            with _coalescing_manager(group, async_ops=True):
                dist.all_reduce(grad, group=group, async_op=True)
    except ValueError as exc:
        assert 'Unexpected allreduce_coalesced arguments' in str(exc)
    else:
        raise AssertionError('A different gradient buffer was accepted')
    return dict(scope='Two CPU Gloo ranks, one peer reconstructed from split sizes. DDP here uses WORLD; native Qwen uses [0,2]. No NCCL stream or native Qwen model execution.',
                ep=ep[0], ddp=ddp[0], events=events, reduced=grad.tolist(), distinct_buffer_refused=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bucket-evidence','manifest','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    opt = parser.parse_args()
    evidence = json.loads(opt.bucket_evidence.read_bytes()); raw = opt.manifest.read_bytes()
    assert sha256(raw).hexdigest() == evidence['source_digests']['ep_manifest']
    ref = exchange_record(evidence, json.loads(raw))
    dist.init_process_group('gloo')
    try:
        result = run(ref)
        if dist.get_rank() == 0:
            with opt.output.open('x') as file:
                json.dump(result,file,indent=2);file.write('\n')
    finally:
        dist.destroy_process_group()
