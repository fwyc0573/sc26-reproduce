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
    C,
    DEADLINE_LEAD_NS,
    PROBE_SPACING_NS,
    PROBE_TIME_NS,
    ELEMENTS,
    OFFSETS,
    PAIRS,
    POISON,
    TARGET_TRANSPORT,
    WARM_PAIRS,
    affinity_request,
    operation_order,
    probe_limit,
    require,
    schedule,
    tokens,
)


def raw():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


def native_process_environment(names):
    # NCCL can install settings from its config files via libc setenv during
    # initialization. Python's os.environ only snapshots the startup environment.
    import ctypes

    env = ctypes.POINTER(ctypes.c_char_p).in_dll(ctypes.CDLL(None), 'environ')
    result = {}
    for entry in env:
        if entry is None:
            break
        key, value = os.fsdecode(entry).split('=', 1)
        if (names is None and key.startswith('NCCL_')) or (names is not None and key in names):
            result[key] = value
    return result


def native_nccl_environment():
    return native_process_environment(None)


def checked_launch_environment():
    key = 'TORCH_NCCL_USE_COMM_NONBLOCKING'
    environment = {key: os.environ.get(key)}
    require(environment[key] == '0' and native_process_environment((key,)) == environment,
            'conflicting NCCL communicator launch mode')
    return environment


def local_cores():
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        path = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        key = tuple(int((path / name).read_text()) for name in ('physical_package_id', 'core_id'))
        cores.setdefault(key, []).append(cpu)
    return [[*key, cores[key]] for key in sorted(cores)]


def pin(cpus):
    os.sched_setaffinity(0, cpus)  # current thread; threads it creates inherit this mask
    applied = sorted(os.sched_getaffinity(0))
    require(applied == cpus, 'could not apply registered CPU affinity')
    return applied


def thread_affinities():
    masks = {}
    for tid in os.listdir('/proc/self/task'):
        try:
            masks[tid] = sorted(os.sched_getaffinity(int(tid)))
        except ProcessLookupError:  # exited after enumeration
            continue
    require(str(get_native_id()) in masks, 'issuer absent from thread affinity audit')
    return masks


def pin_all_threads(cpus):
    # A thread born during the first pass may have inherited its parent's old mask.
    for _ in range(3):
        for tid in os.listdir('/proc/self/task'):
            try:
                os.sched_setaffinity(int(tid), cpus)
            except ProcessLookupError:
                continue
        if all(mask == cpus for mask in thread_affinities().values()):
            return
    raise ValueError('could not apply helper affinity to all threads')


def validate_thread_snapshot(masks, affinity, issuer_tid):
    issuer = str(issuer_tid)
    require(type(issuer_tid) is int and issuer_tid > 0 and isinstance(masks, dict) and issuer in masks,
            'missing issuer thread affinity')
    helpers = set(affinity['helpers'])
    for tid, mask in masks.items():
        require(isinstance(tid, str) and tid.isascii() and tid.isdecimal() and not tid.startswith('0')
                and isinstance(mask, list) and mask and all(type(c) is int and c >= 0 for c in mask)
                and mask == sorted(set(mask)) and
                (mask == affinity['requested'] if tid == issuer else set(mask) <= helpers),
                f'invalid issuer/helper thread affinity for TID {tid}')


def validate_thread_affinities(affinity, issuer_tid):
    for key in ('threads_before', 'threads_after'):
        validate_thread_snapshot(affinity.get(key), affinity, issuer_tid)


def rendezvous(dist, rank, payload):
    dist.barrier()
    if rank == 0:
        payload.fill_(raw() + DEADLINE_LEAD_NS)
    dist.broadcast(payload, src=0)  # preallocated int64 on the Gloo CPU group
    deadline = payload.item()
    receipt = raw()
    while (spin_exit := raw()) < deadline:
        pass
    return deadline, receipt, spin_exit


def probe_then_sync(work, consumer, limit):
    polls = []
    selected = completed = None
    start = raw()
    next_poll = start
    while len(polls) < limit:
        q = raw()
        if q >= start + PROBE_TIME_NS:
            break
        if q < next_poll:
            continue
        completed = work.is_completed()
        polls.append([q, completed])
        if completed:
            break
        selected = q
        next_poll = q + PROBE_SPACING_NS
    sync_entry = raw()
    consumer.synchronize()
    after = raw()
    return dict(probe_start_ns=start, polls=polls, query=selected, completed=completed, poll_count=len(polls),
                stop_reason='completed' if completed else 'budget_exhausted' if limit else 'no_poll_control',
                sync_entry_ns=sync_entry, sync_return_ns=after)


def capture(directory, mode, registration):
    rank = int(os.environ['RANK'])
    affinity = affinity_request(local_cores(), rank)
    # Leave non-issuer physical cores available when CUDA, Gloo and NCCL create their threads.
    pin_all_threads(affinity['helpers'])
    affinity['helpers_applied'] = sorted(os.sched_getaffinity(0))
    require(affinity['helpers_applied'] == affinity['helpers'], 'could not apply helper affinity')
    checked_launch_environment()
    import torch
    from torch import cuda, distributed as dist
    from late_peer_native import regime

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
    require(type(settings.get('nccl_options_blocking')) is int and settings['nccl_options_blocking'] != 0,
            'conflicting NCCL communicator options')
    settings.update(
        host=socket.gethostname(),
        time_namespace=os.readlink('/proc/self/ns/time'),
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        affinity=affinity,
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
    warm_ops = [dist.P2POp(dist.isend, send, peer, group) if op == 'send'
                else dist.P2POp(dist.irecv, recv, peer, group) for op in operation_order(rank, C, 0)]
    for work in dist.batch_isend_irecv(warm_ops):
        work.wait()
    cuda.synchronize()
    payload = torch.empty((), dtype=torch.int64, device='cpu')
    dist.barrier()
    if rank == 0:
        payload.fill_(0)
    dist.broadcast(payload, src=0)
    settings['environment'].update(checked_launch_environment())
    transport = native_nccl_environment()
    debug_file = transport.pop('NCCL_DEBUG_FILE', None)
    require(
        debug_file == str(directory / f'{mode}.nccl.%h.%p.log'), 'unexpected NCCL channel log destination'
    )
    require(transport == TARGET_TRANSPORT['environment'], 'conflicting NCCL transport overrides')
    settings.update(
        transport=transport, transport_policy=TARGET_TRANSPORT['name'], nccl_debug_file=debug_file
    )
    pin_all_threads(affinity['helpers'])
    affinity['applied'] = pin(affinity['requested'])
    traced = mode == 'profile'
    record = dict(mode=mode, registration=registration, settings=settings, waves={}, rendezvous={})
    original = dist.ProcessGroup._end_coalescing
    affinity['threads_before'] = thread_affinities()
    validate_thread_snapshot(affinity['threads_before'], affinity, settings['tid'])

    def scope(name):
        prefix = 't05-init' if initializing else 't05'
        return cuda.nvtx.range(f'{prefix}:{rank}:{slot}:{name}') if traced else nullcontext()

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

    # Execute one fixed probe/sham pair per condition before the registered schedule.
    # Reuse the entire path so lazy consumer and observation setup cannot remain first-use.
    for initializing in (True, False):
        phase_record = dict(rank=rank, mode=mode, waves={}, rendezvous={}) if initializing else record
        if traced and not initializing:
            slot = 'baseline'
            anchors, probes = {}, {}
            anchor('clock0')
            calibrate('cal0')
            anchor('clock1')
            anchor('clock2')
            calibrate('held')
            calibrate('cal1')
            anchor('clock3')
            record['baseline_calibration'] = dict(anchors=anchors, probes=probes)
            dist.barrier()
        for wave in schedule():
            if initializing and (wave['repetition'] != 0 or wave['trial'] not in WARM_PAIRS[0]):
                continue
            slot = wave['wave_id']
            order = operation_order(rank, wave['stratum'], wave['orientation'])
            active = list(PAIRS[rank // 2]) in wave['groups']
            reads = 'recv' in order

            anchors, probes = {}, {}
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
            # All allocations, context construction and profile hook installation precede the barrier.
            with ExitStack() as hooks:
                if active:
                    works = []
                    ready, post, wait, consume = (scope(name) for name in ('ready', 'post', 'wait', 'consume'))
                    submission = cuda.current_stream()
                    consumer_context = cuda.stream(consumer)
                    source = (recv if reads else send).view(torch.int16)
                    limit = probe_limit(mode, wave['trial'])

                    group_end_scope = scope('group_end') if traced else None

                    def end(pg, *args, **kwargs):
                        require(pg is group, 'foreign group end')
                        with group_end_scope:
                            work = original(pg, *args, **kwargs)
                        works.append(work)
                        return work

                    def scoped_issue(name):
                        issue = getattr(dist.ProcessGroup, name)
                        issue_scope = scope('issue.' + name)

                        def observed(pg, *args, **kwargs):
                            require(pg is group, 'foreign P2P issuer')
                            with issue_scope:
                                return issue(pg, *args, **kwargs)

                        return observed

                    if traced:
                        hooks.enter_context(patch.object(dist.ProcessGroup, '_end_coalescing', end))
                        for name in order:
                            hooks.enter_context(patch.object(dist.ProcessGroup, name, scoped_issue(name)))
                deadline, receipt, spin_exit = rendezvous(dist, rank, payload)
                if active:
                    before = raw()
                    with ready:
                        marker.add_(1)
                    with post:
                        batch_entry = raw()
                        (work,) = dist.batch_isend_irecv(ops)
                        batch_return = raw()
                    if traced:
                        require(len(works) == 1 and work is works[0], 'batch did not return the exact group-end Work')
                    # The eligible timestamp follows proof that the submission stream is ready.
                    eligible = raw() if not traced and submission.query() else None
                    with consumer_context:
                        with wait:
                            work.wait()
                        with consume:
                            torch.index_select(source, 0, offsets, out=result)
                    gather_enqueued = raw()
                    if eligible is None:
                        submission.synchronize()
                        eligible = raw()
                        path = 'profile_synchronize' if traced else 'query_false_synchronize'
                    else:
                        path = 'query_true'
                    probe = probe_then_sync(work, consumer, limit)
            dist.barrier()
            measure_barrier_exit = raw()
            phase_record['rendezvous'][slot] = dict(measure_barrier_exit_ns=measure_barrier_exit, deadline_ns=deadline,
                                              receipt_ns=receipt, spin_exit_ns=spin_exit,
                                              receipt_slack_ns=deadline - receipt, deadline_missed=receipt >= deadline,
                                              spin_late_ns=spin_exit - deadline)
            if active:
                actual = result.tolist()
                if traced:
                    anchor('clock2')
                    calibrate('held')
                    calibrate('cal1')
                    anchor('clock3')
                phase_record['waves'][slot] = dict(
                    anchors=anchors,
                    probes=probes,
                    token=actual,
                    span_ns=[before, probe['sync_return_ns']],
                    batch_entry_ns=batch_entry, batch_return_ns=batch_return,
                    gather_enqueued_ns=gather_enqueued, eligibility_path=path,
                    eligible=eligible,
                    **probe,
                )
            # No rank may prepare its next CUDA buffers until every active rank has drained this wave.
            dist.barrier()
        if initializing:
            print('T05 initialization: ' + json.dumps(phase_record), flush=True)
            dist.barrier()
    affinity['threads_after'] = thread_affinities()
    validate_thread_affinities(affinity, settings['tid'])
    with (directory / f'{mode}-{rank}.json').open('x') as f:
        json.dump(record, f)
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('mode', choices=('minimal', 'profile'))
    parser.add_argument('registration')
    capture(**vars(parser.parse_args()))
