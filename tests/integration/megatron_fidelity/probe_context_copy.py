"""One H800: delay a replay copy, wait twice on distinct streams, check both consumers afterwards."""

import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from capture_target_native import load_module
from context_operand_runtime import ordered_copy


def cpu_order():
    log = []
    class Stream:
        def wait_event(self,e): log.append(('after',e))
        def record_event(self): log.append('ready'); return 'copied'
    class Buffer:
        is_cuda, device = True, 'cuda'
        def copy_(self,x): log.append('copy')
    class Payload:
        def record_stream(self,s): log.append('retain source')
    class Work:
        def wait(self, value): log.append('native wait'); return value
    @contextmanager
    def io():
        log.append('enter'); yield; log.append('exit')
    with patch.object(torch.cuda,'current_stream',lambda d:Stream()):
        handle, = ordered_copy(Buffer(), Payload(), [Work()], io, 'preloaded')
        for i in range(2):
            assert handle.wait(i) == i
            log.append('consumer')
    assert log == ['enter',('after','preloaded'),'retain source','copy','ready','exit'] + ['native wait',('after','copied'),'consumer'] * 2


def check_consumers(outputs, src, sentinel, *, timed, ordered):
    connections = os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS', 'unset')
    observations = []
    for out in outputs:
        if torch.equal(out, src):
            observation = 'copied'
        elif (out == sentinel).all().item():
            observation = 'stale'
        elif ((out == sentinel) | (out == src)).all().item():
            observation = 'stale+copied'
        else:
            observation = 'unexpected bytes'
        observations.append(observation)

    if not ordered:
        print('CP_COPY_MISSING_DEPENDENCY', 'timed' if timed else 'untimed',
              f'CUDA_DEVICE_MAX_CONNECTIONS={connections}', f'consumers={observations}', flush=True)
    if ordered or connections == '1':
        assert all(value == 'copied' for value in observations), (timed, ordered, connections, observations)
    else:
        assert 'unexpected bytes' not in observations, (timed, connections, observations)


def run_trial(cmd, dist, timed, ordered):
    args = SimpleNamespace(do_trace=timed, is_scaling_mode=True, trace_kernel_ground_truth=False,
                           trace_kernel_ground_truth_phase=False, trace_cmd_sync_mode='event', fake_current_rank_id=0)
    parent = cmd(rank_id=0, mg_state='steady', name_cmd='forward_step', stage_operations_trace_dict={},
                 micro_batch_ids_dict={'forward_step': -1}, stage_id=0, simu_start=True, trace_start=1,
                 current_iter=0, args=args)
    producer = torch.cuda.Stream()
    readers = [torch.cuda.Stream(), torch.cuda.Stream()]
    src = torch.full((1048576,), 17., device='cuda', dtype=torch.bfloat16)
    sentinel = -91.
    storage = torch.full((src.numel() + 2,), sentinel, device=src.device, dtype=src.dtype)
    dest = storage[1:-1]
    outputs = [torch.empty_like(src) for _ in readers]
    seeded = torch.cuda.current_stream().record_event()
    cmd.set_current_cmd(parent)
    try:
        with torch.cuda.stream(producer), parent:
            producer.wait_event(seeded)
            works = dist.batch_isend_irecv([dist.P2POp(dist.isend, src, 1), dist.P2POp(dist.irecv, dest, 1)])
            torch.cuda._sleep(80_000_000)
            handles = ordered_copy(dest, src, works, lambda: cmd.replay_io_range(args), seeded)
            for stream, out in zip(readers, outputs, strict=True):
                with torch.cuda.stream(stream):
                    stream.wait_event(seeded)
                    # The negative control omits only the added stream dependency.
                    for handle in (handles if ordered else works):
                        handle.wait()
                    out.copy_(storage[1:-1])
    finally:
        cmd.set_current_cmd(None)
    # Both consumers are already queued. No host read or synchronization could have protected them.
    for stream in readers:
        stream.synchronize()
    producer.synchronize()
    check_consumers(outputs, src, sentinel, timed=timed, ordered=ordered)
    assert storage[0].item() == storage[-1].item() == sentinel and torch.equal(dest, src)
    assert len(parent._replay_intervals) == int(timed)


def main():
    import torch.distributed as dist
    from torch.testing._internal.distributed.fake_pg import FakeStore
    assert torch.cuda.device_count() == 1 and 'H800' in torch.cuda.get_device_name()
    cmd = load_module('copy_cmd', Path(__file__).resolve().parents[3] / 'megatron/profiler/cmd.py').CMD
    dist.init_process_group('fake', store=FakeStore(), world_size=2, rank=0)
    try:
        for timed in (False, True):
            for ordered in (False, True):
                run_trial(cmd, dist, timed, ordered)
            print('H800_CP_ORDER_PASS', 'timed' if timed else 'untimed')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
