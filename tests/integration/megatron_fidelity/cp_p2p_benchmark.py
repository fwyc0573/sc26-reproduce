"""One rank of the Ticket 05 capture. Run via run_cp_p2p_benchmark.py."""

import argparse
from contextlib import ExitStack, nullcontext
import json
import math
import os
from pathlib import Path
import socket
from threading import get_native_id
import time
from unittest.mock import patch

from cp_p2p_protocol import (
    ELEMENTS,
    OFFSETS,
    PAIRS,
    POISON,
    TARGET_TRANSPORT,
    operation_order,
    require,
    schedule,
    tokens,
)


def raw():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


def native_nccl_environment():
    # NCCL can install settings from its config files via libc setenv during
    # initialization. Python's os.environ only snapshots the startup environment.
    import ctypes

    env = ctypes.POINTER(ctypes.c_char_p).in_dll(ctypes.CDLL(None), 'environ')
    result = {}
    for entry in env:
        if entry is None:
            break
        if entry.startswith(b'NCCL_'):
            key, value = os.fsdecode(entry).split('=', 1)
            result[key] = value
    return result


def capture(directory, mode, registration):
    import torch
    from torch import cuda, distributed as dist
    from late_peer_native import regime

    rank = int(os.environ['RANK'])
    require(
        rank == int(os.environ['LOCAL_RANK']) and os.environ['WORLD_SIZE'] == '8', 'need one eight-GPU node'
    )
    cuda.set_device(rank)
    dist.init_process_group('gloo')  # CPU rendezvous stays off the observed NCCL streams
    for p in PAIRS:
        g = dist.new_group(list(p), backend='nccl')
        if rank in p:
            group = g
    settings = regime(
        torch,
        group,
        dict(
            environment={
                'CUDA_DEVICE_MAX_CONNECTIONS': '1',
                'TORCH_NCCL_BLOCKING_WAIT': None,
                'NCCL_BLOCKING_WAIT': None,
            },
            device='H800',
            te_version='2.20.2',
        ),
    )
    require(
        settings['group'] == list(PAIRS[rank // 2])
        and not settings['high_priority']
        and os.environ.get('NVTE_ALLOW_NONDETERMINISTIC_ALGO') == '0',
        'rank geometry or deterministic recipe changed',
    )
    settings.update(
        host=socket.gethostname(),
        time_namespace=os.readlink('/proc/self/ns/time'),
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        affinity=sorted(os.sched_getaffinity(0)),
        nondeterministic='0',
        rank=rank,
        tid=get_native_id(),
        resolution_ns=max(1, math.ceil(time.clock_getres(time.CLOCK_MONOTONIC_RAW) * 1e9)),
    )
    peer = rank ^ 1
    send = torch.zeros(ELEMENTS, device='cuda', dtype=torch.bfloat16)
    recv = torch.empty_like(send)
    offsets = torch.tensor(OFFSETS, device='cuda', dtype=torch.long)
    result = torch.empty(len(OFFSETS), device='cuda', dtype=torch.int16)
    marker = torch.zeros(1, device='cuda', dtype=torch.int32)
    consumer = cuda.Stream(priority=0)
    dist.all_reduce(marker, group=group)  # initialize every communicator before any isolated trial
    cuda.synchronize()
    transport = native_nccl_environment()
    debug_file = transport.pop('NCCL_DEBUG_FILE', None)
    require(
        debug_file == str(directory / f'{mode}.nccl.%h.%p.log'), 'unexpected NCCL channel log destination'
    )
    require(transport == TARGET_TRANSPORT['environment'], 'conflicting NCCL transport overrides')
    settings.update(
        transport=transport, transport_policy=TARGET_TRANSPORT['name'], nccl_debug_file=debug_file
    )
    traced = mode == 'profile'
    record = dict(mode=mode, registration=registration, settings=settings, waves={})
    original = dist.ProcessGroup._end_coalescing
    for wave in schedule():
        slot = wave['wave_id']
        order = operation_order(rank, wave['stratum'], wave['orientation'])
        active = list(PAIRS[rank // 2]) in wave['groups']
        reads = 'recv' in order

        def scope(name):
            return cuda.nvtx.range(f't05:{rank}:{slot}:{name}') if traced else nullcontext()

        anchors, probes = {}, {}

        def anchor(name):
            with scope(name):
                h = raw()
            anchors[name] = h

        def calibrate(name):
            lo = raw()
            with scope(name):
                marker.add_(1)
                cuda.synchronize()
            probes[name] = [lo, raw()]

        if active:
            # Scatter into BF16 storage through an int16 view, preserving every transmitted bit.
            values = torch.tensor(tokens(slot, rank), dtype=torch.int16, device='cuda')
            send.view(torch.int16).index_copy_(0, offsets, values)
            recv.view(torch.int16).index_fill_(0, offsets, POISON)
            result.fill_(POISON)
            cuda.synchronize()
            if traced:
                anchor('clock0')
                calibrate('cal0')
                anchor('clock1')
            ops = [
                dist.P2POp(dist.isend, send, peer, group)
                if op == 'send'
                else dist.P2POp(dist.irecv, recv, peer, group)
                for op in order
            ]
        # Preparations finish on *all* ranks before rank 0 publishes a near-future RAW deadline.
        dist.barrier()
        deadline = [raw() + 5_000_000 if rank == 0 else None]
        dist.broadcast_object_list(deadline, src=0)
        if active:
            works = []

            def end(pg, *args, **kwargs):
                require(pg is group, 'foreign group end')
                with scope('group_end'):
                    work = original(pg, *args, **kwargs)
                works.append(work)
                return work

            def scoped_issue(name):
                issue = getattr(dist.ProcessGroup, name)

                def observed(pg, *args, **kwargs):
                    require(pg is group, 'foreign P2P issuer')
                    with scope('issue.' + name):
                        return issue(pg, *args, **kwargs)

                return observed

            with ExitStack() as hooks:
                if traced:
                    hooks.enter_context(patch.object(dist.ProcessGroup, '_end_coalescing', end))
                    for name in order:
                        hooks.enter_context(patch.object(dist.ProcessGroup, name, scoped_issue(name)))
                while raw() < deadline[0]:
                    pass
                before = raw()
                with scope('ready'):
                    marker.add_(1)
                with scope('post'):
                    (work,) = dist.batch_isend_irecv(ops)
                if traced:
                    require(
                        len(works) == 1 and work is works[0], 'batch did not return the exact group-end Work'
                    )
                # In the minimal pass, a ready submission stream right after batch
                # return gives a tighter upper post witness without delaying Work.wait.
                eligible = raw() if not traced and cuda.current_stream().query() else None
                with cuda.stream(consumer):
                    with scope('wait'):
                        work.wait()
                    with scope('consume'):
                        # One tiny gather reads the actual received offsets and writes the result.
                        torch.index_select(
                            (recv if reads else send).view(torch.int16), 0, offsets, out=result
                        )
                # Off the consumer path: bound local queue eligibility in the clean run.
                # A negative query is a lower witness for this exact Work; success gives no lower witness.
                if eligible is None:
                    cuda.current_stream().synchronize()
                    eligible = raw()
                query = raw()
                completed = work.is_completed()
                consumer.synchronize()
                after = raw()
            actual = result.tolist()
            if traced:
                anchor('clock2')
                calibrate('held')
                calibrate('cal1')
                anchor('clock3')
            record['waves'][slot] = dict(
                anchors=anchors,
                probes=probes,
                token=actual,
                span_ns=[before, after],
                eligible=eligible,
                query=query,
                completed=completed,
            )
    with (directory / f'{mode}-{rank}.json').open('x') as f:
        json.dump(record, f)
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('mode', choices=('minimal', 'profile'))
    parser.add_argument('registration')
    capture(**vars(parser.parse_args()))
