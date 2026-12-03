"""Reopen a frozen eight-rank acquisition. Every scheduled wave has an outcome, including refusals."""

import argparse
from bisect import bisect_left
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from statistics import median

from cp_p2p_benchmark import validate_thread_affinities
from cp_p2p_profile import Profile, ProfileIdentityError, WarmContaminationError
from cp_p2p_protocol import (
    A,
    B,
    C,
    D,
    BASIS,
    CASE,
    DIRECTED,
    PAIRS,
    SIZE,
    SIMULTANEITY_REJECTIONS,
    WARM_EXCUSABLE_REJECTIONS,
    ClockMap,
    SPREAD_NS,
    DEADLINE_LEAD_NS,
    PROBE_DELTA_NS,
    PROBE_SPACING_NS,
    PROBE_TIME_NS,
    WARM_PAIRS,
    WARM_PAIR_SPREAD_DIFF_NS,
    capture_policy,
    affinity_request,
    probe_limit,
    matched_skew_policy,
    TARGET_TRANSPORT,
    interval,
    require,
    service_interval,
    simultaneous,
    verify_tokens,
)
from late_peer_profile import Missing
from target_dense_timing_matrix import sha256, write_json


def normalize_uuid(uuid):
    return uuid.strip().lower().removeprefix('gpu-')


def nvml_by_uuid(cards):
    require(isinstance(cards, list) and len(cards) == 8, 'expected eight cards in NVML inventory')
    by_uuid = {}
    for card in cards:
        fields = card.split(',') if isinstance(card, str) else []
        require(len(fields) == 5, 'invalid NVML card record')
        index, name, uuid, pci_device_id, _driver = fields
        require(
            'H800' in name and pci_device_id.strip().lower() == '0x232410de',
            'unexpected NVML card model or PCI ID',
        )
        uuid = normalize_uuid(uuid)
        require(uuid and uuid not in by_uuid, 'empty or duplicate NVML card UUID')
        raw_index = index.strip()
        require(raw_index.isascii() and raw_index.isdigit() and raw_index == str(int(raw_index)),
                f'invalid NVML card index: {index!r}')
        by_uuid[uuid] = int(raw_index)
    require(set(by_uuid.values()) == set(range(8)), 'NVML card indices must cover 0 through 7 exactly once')
    return by_uuid


def verify_profile_bus(db, settings):
    """Bind the recorded GPU UUID to its physical PCI address, independent of ordinals."""
    rank = settings['rank']
    try:
        rows = db.execute('select uuid, busLocation from TARGET_INFO_GPU').fetchall()
    except sqlite3.Error as exc:
        raise ProfileIdentityError(f'cannot read TARGET_INFO_GPU for rank {rank}: {exc}') from exc
    by_uuid, buses = {}, set()
    for uuid, location in rows:
        uuid = normalize_uuid(uuid) if isinstance(uuid, str) else None
        address = re.fullmatch(r'([0-9a-f]{4}):([0-9a-f]{2}):([01][0-9a-f])\.([0-7])',
                               location if isinstance(location, str) else '', re.ASCII | re.IGNORECASE)
        if not address:
            raise ProfileIdentityError(f'invalid TARGET_INFO_GPU busLocation for rank {rank}: {location!r}')
        domain, bus, device, function = (int(x, 16) for x in address.groups())
        packed = (domain << 20) | (bus << 12) | (device << 4) | function
        if not uuid or uuid in by_uuid or packed in buses:
            raise ProfileIdentityError(f'empty or duplicate TARGET_INFO_GPU identity for rank {rank}')
        by_uuid[uuid] = packed
        buses.add(packed)
    uuid = normalize_uuid(settings['uuid'])
    if uuid not in by_uuid or by_uuid[uuid] != settings['bus_id']:
        raise ProfileIdentityError(f'TARGET_INFO_GPU UUID/busLocation does not match NCCL busId for rank {rank}')


def nccl_transport_records(text, settings):
    rank, host = settings['rank'], settings['host']
    for line in text.splitlines():
        # Select candidate records before checking the emitter: a foreign record must refuse the log.
        if not re.search(r'\b(?:(?:Init|Destroy) (?:START|COMPLETE)|ncclCommDestroy|Channel\b|'
                         r'(?i:(?:coll|p2p) channels))', line):
            continue
        record = re.fullmatch(r'([^:\s]+):(\d+):\d+ \[(\d+)\] NCCL INFO (.+)', line, re.ASCII)
        require(record and record[1] in (host, host.split('.')[0])
                and int(record[2]) == settings['pid'] and int(record[3]) == rank,
                f'foreign or malformed NCCL emitter for rank {rank}: {line}')
        yield record[4]


def nccl_init_window(records, rank, nvml_rank):
    pattern = re.compile(
        r'ncclCommInitRankConfig comm (0x[0-9a-fA-F]+) rank (\d+) nranks (\d+) cudaDev (\d+) nvmlDev (\d+) '
        r'busId ([0-9a-fA-F]+) commId (0x[0-9a-fA-F]+) - Init (START|COMPLETE)', re.ASCII,
    )

    def marker(phase):
        matches = [(idx, body) for idx, body in enumerate(records) if f'Init {phase}' in body]
        require(len(matches) == 1, f'expected one NCCL Init {phase} for rank {rank}, found {len(matches)}')
        idx, body = matches[0]
        init = pattern.fullmatch(body)
        require(init and init[8] == phase, f'NCCL Init {phase} does not match rank {rank} on GPU{nvml_rank}: {body}')
        return idx, init

    start_idx, start = marker('START')
    require(tuple(map(int, start.groups()[1:5])) == (rank % 2, 2, rank, nvml_rank),
            f'NCCL Init START does not match rank {rank} on GPU{nvml_rank}: {start[0]}')
    complete_idx, complete = marker('COMPLETE')
    require(complete.groups()[:-1] == start.groups()[:-1], f'NCCL Init COMPLETE identity mismatch for rank {rank}')
    require(start_idx < complete_idx, f'NCCL Init COMPLETE before START for rank {rank}')
    bus_id = int(start[6], 16)
    destroy_idx = None
    for idx, body in enumerate(records):
        if 'Destroy' not in body:
            continue
        destroy = re.fullmatch(r'(?:ncclCommDestroy )?comm (0x[\da-fA-F]+) rank (\d+) nranks (\d+) '
                               r'cudaDev (\d+) busId ([\da-fA-F]+) - Destroy (START|COMPLETE)', body, re.ASCII)
        require(destroy, f'malformed NCCL destroy record for rank {rank}: {body}')
        if int(destroy[1], 16) != int(start[1], 16):
            continue  # A different communicator's teardown does not close this window.
        require(tuple(map(int, destroy.groups()[1:4])) == (rank % 2, 2, rank) and int(destroy[5], 16) == bus_id,
                f'NCCL destroy identity mismatch for rank {rank}: {body}')
        if destroy[6] == 'COMPLETE':
            require(destroy_idx is None and idx > complete_idx,
                    f'duplicate or premature NCCL Destroy COMPLETE for rank {rank}')
            destroy_idx = idx
    return start_idx, complete_idx, destroy_idx, start[7], bus_id


def is_power_of_two(n):
    return n > 0 and (n & (n - 1)) == 0


def routes(text, settings, nvml_peer):
    rank, nvml_rank = settings['rank'], settings['nvml_index']
    records = list(nccl_transport_records(text, settings))
    start_idx, complete_idx, destroy_idx, comm_id, bus_id = nccl_init_window(records, rank, nvml_rank)
    declared = {}
    channel_counts = None
    selections = {}
    mechanisms = set()
    for idx, body in enumerate(records):
        if idx in (start_idx, complete_idx) or 'Destroy' in body:
            continue
        if re.search(r'(?:coll|p2p) channels', body, re.IGNORECASE):
            summary = re.fullmatch(
                r'(0|[1-9]\d*) coll channels, (0|[1-9]\d*) collnet channels, (0|[1-9]\d*) nvls channels, '
                r'(0|[1-9]\d*) p2p channels, (0|[1-9]\d*) p2p channels per peer', body, re.ASCII,
            )
            require(summary and channel_counts is None, f'invalid P2P channel count for rank {rank}: {body}')
            require(start_idx < idx < complete_idx, f'channel summary outside NCCL initialization for rank {rank}')
            channel_counts = dict(zip(('coll', 'collnet', 'nvls', 'p2p', 'p2p_per_peer'), map(int, summary.groups())))
            continue
        declaration = re.fullmatch(r'Channel (\d+)/(\d+)\s*:\s*0 1', body, re.ASCII)
        if declaration:
            require(start_idx < idx < complete_idx, f'channel declaration outside NCCL initialization for rank {rank}')
            ch, total = map(int, declaration.groups())
            require(ch not in declared, f'duplicate channel declaration for rank {rank}: {body}')
            declared[ch] = total
            continue
        route = re.fullmatch(
            r'Channel (\d+)/(\d+)\s*:\s*(\d+)\[(\d+)\] -> (\d+)\[(\d+)\] via P2P/(CUMEM|IPC)', body, re.ASCII,
        )
        require(route is not None, 'channel route is not target P2P: ' + body)
        require(start_idx < idx, f'channel route before NCCL Init START for rank {rank}')
        require(destroy_idx is None or idx < destroy_idx, f'channel route after NCCL Destroy COMPLETE for rank {rank}')
        ch, conn, src, gpu, dst, peer = map(int, route.groups()[:6])
        require((src, gpu, dst, peer) == (rank % 2, nvml_rank, (rank ^ 1) % 2, nvml_peer),
                f'channel route does not belong to rank {rank} and its CP peer: {body}')
        require(selections.setdefault((ch, conn), body) == body,
                f'conflicting channel routes for rank {rank}: {body}')
        mechanisms.add('P2P/' + route[7])

    require(channel_counts is not None, f'missing P2P channel count for rank {rank}')
    # Only communicator-local rank 0 enumerates collective rings. These do not prove the P2P counts.
    if rank % 2 == 0:
        total = len(declared)
        require(total > 0 and all(ch < total and n == total for ch, n in declared.items()),
                f'incomplete channel declarations for rank {rank}')
        require(total == channel_counts['coll'], f'channel declarations disagree with coll count for rank {rank}')
    else:
        require(not declared, f'unexpected channel declarations for rank {rank}')
    count = channel_counts['p2p_per_peer']
    require(1 <= count <= 64 and is_power_of_two(count) and 0 <= channel_counts['nvls'] <= 64
            and channel_counts['coll'] == channel_counts['collnet'] == channel_counts['p2p'] == count,
            f'uncharacterized NCCL channel layout for rank {rank}: {channel_counts}')
    # In this characterized layout both peers select both connectors on every P2P channel.
    require(len(selections) == 2 * count and all((ch, conn) in selections for ch in range(count) for conn in (0, 1)),
            f'incomplete P2P channel/connector coverage for rank {rank}: expected /0 and /1 on channels 0..{count-1}')
    require(len(mechanisms) == 1, f'mixed P2P transport mechanisms for rank {rank}: {sorted(mechanisms)}')
    return dict(comm_id=comm_id, bus_id=bus_id, channel_counts=channel_counts, p2p_channels=count,
                p2p_transport=next(iter(mechanisms)), routes=sorted(selections.values()))


def nvlink_pairs(topology):
    """Read the labeled device columns once; a pair needs an NVLink cell in both directions."""
    require(isinstance(topology, str), 'invalid NVLink topology')
    lines = (line for line in re.sub(r'\x1b\[[0-9;]*m', '', topology).splitlines() if line.strip())
    header_line = next(lines, '')
    if '\t' in header_line:
        header = [cell.strip() for cell in header_line.removeprefix('\t').split('\t')]
    else:
        header = re.findall(r'CPU Affinity|NUMA Affinity|GPU NUMA ID|\S+', header_line)
    gpus = {f'GPU{i}' for i in range(8)}
    affinities = {'CPU Affinity', 'NUMA Affinity', 'GPU NUMA ID'}
    columns = [name for name in header if name not in affinities]
    require(all(header) and len(set(header)) == len(header) and header[:len(columns)] == columns
            and all(name in gpus or re.fullmatch(r'NIC[0-9]+', name) for name in columns)
            and {name for name in columns if name.startswith('GPU')} == gpus, 'invalid NVLink topology header')
    seen, links = set(), set()
    for line in lines:
        cells = [cell.strip() for cell in line.split('\t')] if '\t' in line else line.split()
        name = cells[0]
        if not name.startswith('GPU'):
            require(not any(c in gpus for c in cells), 'duplicate or malformed NVLink topology header')
            continue  # NIC rows and the legend do not describe a GPU's links.
        require(name in gpus and name not in seen, f'unexpected or duplicate NVLink topology row: {name}')
        seen.add(name)
        # Affinity values can have extra tab padding; link cells cannot.
        values = cells[1:]
        suffix = [v for v in values[len(columns):] if v]
        require(len(values) >= len(header) and (len(header) > len(columns) or len(values) == len(header))
                and len(suffix) <= len(header) - len(columns)
                and all(re.fullmatch(r'N/A|[-0-9,]+', v, re.ASCII) for v in suffix),
                f'invalid NVLink topology row width: {name}')
        for col, value in zip(columns, values):
            if col == name:
                require(value == 'X', f'invalid NVLink topology diagonal: {name}')
            elif re.fullmatch(r'NV[1-9]\d*', value, re.ASCII):
                if col in gpus:
                    links.add((int(name[3:]), int(col[3:])))
            else:
                require(value in ('SYS', 'NODE', 'PHB', 'PXB', 'PIX'), f'invalid NVLink topology cell: {name}/{col}')
    require(seen == gpus, 'incomplete NVLink topology GPU rows')
    return {(gpu, peer) for gpu, peer in links if (peer, gpu) in links}


def nvlink_pair(topology, gpu, peer=None):
    return (gpu, gpu ^ 1 if peer is None else peer) in nvlink_pairs(topology)


def verify_transport(directory, topology, receipt, log_names):
    links = nvlink_pairs(topology)
    for mode in ('minimal', 'profile'):
        require(len({receipt[r][mode]['pid'] for r in range(8)}) == 8, f'{mode} duplicate PID across ranks')
    for a, b in PAIRS:
        for rank, peer in ((a, b), (b, a)):
            gpu, nvml_peer = (receipt[r]['profile']['nvml_index'] for r in (rank, peer))
            require((gpu, nvml_peer) in links,
                    f'no registered NVLink peer for GPU{gpu} to GPU{nvml_peer} (rank {rank})')
            for mode, settings in receipt[rank].items():
                text = (directory / log_names[rank, mode]).read_text()
                settings.update(routes(text, settings, nvml_peer))
        for mode in ('minimal', 'profile'):
            left, right = receipt[a][mode], receipt[b][mode]
            require(left['comm_id'] == right['comm_id'], f'{mode} commId mismatch for CP pair {(a, b)}')
            require(left['channel_counts'] == right['channel_counts'], f'{mode} channel layout mismatch for CP pair {(a, b)}')
        for rank in (a, b):
            require(receipt[rank]['minimal']['channel_counts'] == receipt[rank]['profile']['channel_counts'],
                    f'unmatched minimal/profile channel layout for rank {rank}')
            require(receipt[rank]['minimal']['routes'] == receipt[rank]['profile']['routes'],
                    f'unmatched minimal/profile routes for rank {rank}')
        for mode in ('minimal', 'profile'):
            left, right = receipt[a][mode], receipt[b][mode]
            require(left['p2p_transport'] == right['p2p_transport'], f'{mode} P2P transport mismatch for CP pair {(a, b)}')
    for mode in ('minimal', 'profile'):
        buses = {receipt[r][mode]['bus_id'] for r in range(8)}
        if None in buses or len(buses) != 8:
            raise ProfileIdentityError(f'{mode} NCCL busIds must identify eight distinct devices')
    for rank in range(8):
        if receipt[rank]['minimal']['bus_id'] != receipt[rank]['profile']['bus_id']:
            raise ProfileIdentityError(f'unmatched minimal/profile NCCL busId for rank {rank}')


class MalformedControl(ValueError):
    """A scheduled rank record lacks usable control fields, including on warmups."""


def validate_query(row, mode, trial, *, analyzed=False):
    def check(ok):
        if not ok:
            raise MalformedControl('invalid control query')

    check(isinstance(row, dict))
    if 'rejected' in row or ('incomplete' in row and not analyzed):
        raise MalformedControl('worker record contains analyzer-owned field')
    try:
        before, after = interval(row['span_ns'], mode + ' wall span')
    except ValueError as exc:
        raise MalformedControl(str(exc)) from exc
    entry, returned, eligible, gather, start, sync, end = (row[k] for k in (
        'batch_entry_ns', 'batch_return_ns', 'eligible', 'gather_enqueued_ns', 'probe_start_ns',
        'sync_entry_ns', 'sync_return_ns'))
    check(all(type(t) is int for t in (entry, returned, eligible, gather, start, sync, end)))
    check(before < entry < returned <= min(eligible, gather) <= max(eligible, gather) <= start <= sync <= end == after)
    path = row['eligibility_path']
    if mode == 'minimal' and path == 'query_true':
        check(eligible <= gather)
    else:
        check(path == ('profile_synchronize' if mode == 'profile' else 'query_false_synchronize') and gather <= eligible)

    polls, limit = row['polls'], probe_limit(mode, trial)
    check(isinstance(polls, list) and type(row['poll_count']) is int and row['poll_count'] == len(polls) <= limit)
    previous = selected = terminal = None
    for sample in polls:
        check(isinstance(sample, list) and len(sample) == 2)
        q, done = sample
        check(type(q) is int and type(done) is bool and start <= q < start + PROBE_TIME_NS and q <= sync)
        check(terminal is not True and (previous is None or q >= previous + PROBE_SPACING_NS))
        if not done:
            selected = q
        previous, terminal = q, done
    check(type(row['query']) is type(selected) and row['query'] == selected and row['completed'] is terminal)
    reason = 'completed' if terminal else 'budget_exhausted' if limit else 'no_poll_control'
    check(row['stop_reason'] == reason and (terminal or len(polls) == limit or sync >= start + PROBE_TIME_NS))


def worker_record_errors(row, mode, wave, rank):
    # Check both independently; report trace diagnostics between control and token failures.
    query_errors, token_errors = [], []
    try:
        validate_query(row, mode, wave['trial'])
    except KeyError as exc:
        query_errors.append(f'missing {mode} field: {exc}')
    except (TypeError, ValueError) as exc:
        query_errors.append(str(exc))
    try:
        reads = wave['stratum'] in (C, D) or rank % 2 != wave['orientation']
        verify_tokens(row['token'], wave['wave_id'], (rank ^ 1) if reads else rank)
    except KeyError as exc:
        token_errors.append(f'missing {mode} field: {exc}')
    except (TypeError, ValueError) as exc:
        token_errors.append(str(exc))
    return query_errors, token_errors


def common_deadline(records):
    require(records.keys() == set(range(8)), 'missing rank at rendezvous')
    deadline = records[0]['deadline_ns']
    require(all(type(r['deadline_ns']) is int and r['deadline_ns'] == deadline for r in records.values()),
            'ranks did not share a common RAW deadline')
    return deadline


def profile_clocks(row):
    clocks = row.get('clock_bounds_ns')
    require(isinstance(clocks, (list, tuple)) and len(clocks) == 4 and all(type(t) is int for t in clocks),
            'missing or invalid profile clock bounds')
    return clocks


def validate_rendezvous(records, active_rows, *, require_clock_bounds=False):
    deadline = common_deadline(records)
    creation = deadline - DEADLINE_LEAD_NS
    exits, arrivals = [], []
    for rank, r in records.items():
        barrier = r['measure_barrier_exit_ns']
        require(type(barrier) is int, f'invalid post-measure barrier exit on r{rank}')
        exits.append(barrier)
        receipt, exit_, slack, late = (r[k] for k in ('receipt_ns', 'spin_exit_ns', 'receipt_slack_ns', 'spin_late_ns'))
        require(all(type(t) is int for t in (receipt, exit_, slack, late)) and
                creation <= receipt <= exit_ and deadline <= exit_ and
                slack == deadline - receipt and late == exit_ - deadline and
                r['deadline_missed'] is (slack <= 0), f'invalid rendezvous timing on r{rank}')
        require(slack > 0, f'r{rank} received an expired deadline')
        arrivals.append(exit_)
        if rank in active_rows:
            row = active_rows[rank]
            before, after = interval(row.get('span_ns'), 'issuer wall span')
            require(row['sync_return_ns'] == after, f'r{rank} span differs from sync return')
            arrivals.append(after)
            if require_clock_bounds or 'clock_bounds_ns' in row:
                c0, c1, c2, c3 = profile_clocks(row)
                require(c0 <= c1 <= creation <= receipt <= exit_ <= before <= after <= c2 <= c3 and barrier <= c2,
                        f'r{rank} rendezvous or span outside profile clock bounds')
            else:
                require(exit_ <= before, f'r{rank} issued before spin exit')

    require(max(arrivals) <= min(exits), 'post-measure barrier exited before all ranks finished measuring')


def rank_records(rows):
    """Normalize rank keys from either a live report or its JSON export."""
    require(isinstance(rows, dict), 'missing rank records')
    require(all(type(k) is int or (isinstance(k, str) and len(k) == 1 and k in '01234567') for k in rows),
            'invalid rank key')
    records = {int(k): v for k, v in rows.items()}
    require(len(records) == len(rows), 'duplicate rank key')
    return records


def validate_mode_chronology(outcomes, mode):
    """Return failed transitions without mutating the report (including in the direct reader)."""
    violations = []
    if mode == 'profile':
        for i, wave in enumerate(outcomes):
            try:
                for r, ep in rank_records(wave['endpoints']).items():
                    if 'rejected' not in ep or 'calibration' in ep:
                        c0, c1, _, _ = profile_clocks(ep['host_timing'])
                        lo, hi = interval(ep['calibration']['cal0']['raw_ns'], 'cal0 RAW bracket')
                        require(c0 <= lo <= hi <= c1, f'r{r} cal0 outside profile clock bounds')
            except (KeyError, TypeError, ValueError) as exc:
                violations.append(((i,), f"profile chronology {wave['wave_id']}: {exc}"))
    for i, (prev, curr) in enumerate(zip(outcomes, outcomes[1:])):
        try:
            left, right = (rank_records(w['rendezvous'][mode]) for w in (prev, curr))
            left_deadline, right_deadline = common_deadline(left), common_deadline(right)
            require(left_deadline < right_deadline, 'deadline did not advance')
            next_creation = right_deadline - DEADLINE_LEAD_NS
            for r in left:
                require(left[r]['spin_exit_ns'] <= next_creation, f'r{r} spin overlaps next deadline creation')
            final_clocks = {}
            if mode == 'profile':
                active = rank_records(curr['endpoints'])
                next_starts = {}
                for group in curr['groups']:
                    for r in group:
                        c0, c1, _, _ = profile_clocks(active[r]['host_timing'])
                        require(c0 <= c1 <= next_creation, f'r{r} calibration overlaps deadline creation')
                        next_starts[r] = c0
                # clock0 precedes cal0; preparation before clock0 has no separate RAW sample.
                next_rank = min(next_starts, key=next_starts.get)
                first_setup = next_starts[next_rank]
                for r, record in left.items():
                    require(record['spin_exit_ns'] <= first_setup,
                            f'r{r} previous spin overlaps next clock0 on r{next_rank}')
            active = rank_records(prev['minimal' if mode == 'minimal' else 'endpoints'])
            for group in prev['groups']:
                for r in group:
                    ht = active[r] if mode == 'minimal' else active[r]['host_timing']
                    _, end = interval(ht['span_ns'], 'issuer wall span')
                    if mode == 'profile':
                        _, _, c2, c3 = profile_clocks(ht)
                        require(end <= c2 <= c3, f'r{r} span exceeds final clock bounds')
                        final_clocks[r] = c3
                        end = c3
                    require(end <= next_creation, f'r{r} active endpoint overlaps next deadline creation')
            if final_clocks:
                last_rank = max(final_clocks, key=lambda r: (final_clocks[r], r == next_rank))
                require(final_clocks[last_rank] <= first_setup,
                        f'r{last_rank} clock3 overlaps next clock0 on r{next_rank}')
            for r, record in left.items():
                barrier = record.get('measure_barrier_exit_ns')
                if type(barrier) is not int:
                    continue  # A missing local stamp already invalidates its own rendezvous.
                require(barrier <= next_creation, f'r{r} barrier overlaps next deadline creation')
                if mode == 'profile':
                    require(barrier <= first_setup, f'r{r} barrier overlaps next clock0')
        except (KeyError, TypeError, ValueError) as exc:
            violations.append(((i, i + 1), f"{mode} chronology {prev['wave_id']} -> {curr['wave_id']}: {exc}"))
    return violations


def reject_incomplete(w, reason):
    w.update(incomplete=True, rejected='; '.join(filter(None, (w.get('rejected'), reason))))
    w.pop('rows', None)
    w.pop('common_device_ns', None)


def clean_comparison(controls):
    latest = max(v['eligible'] for v in controls.values())
    all_negative = all(v['query'] is not None for v in controls.values())
    first = min(v['query'] for v in controls.values()) if all_negative else None
    spread = latest - min(v['batch_entry_ns'] for v in controls.values())
    return dict(all_negative=all_negative, max_eligible_ns=latest, min_negative_ns=first,
                strict_overlap=all_negative and latest < first, post_spread_ns=spread,
                within_spread=spread <= SPREAD_NS)


def validate_peer_timing(sender, receiver, mode):
    # A rejected profile can still retain one or both common-RAW witnesses.
    if not (isinstance(sender, dict) and isinstance(receiver, dict) and 'batch_entry_ns' in sender):
        return
    entry = sender['batch_entry_ns']
    if 'sync_return_ns' in receiver:
        require(entry <= receiver['sync_return_ns'], f'{mode} receive sync returned before sender batch entry')
    if receiver.get('completed') is True and 'sync_entry_ns' in receiver:
        require(entry <= receiver['sync_entry_ns'], f'{mode} positive poll completed before sender batch entry')


def warm_rejection(reason):
    return isinstance(reason, str) and all(clause in WARM_EXCUSABLE_REJECTIONS for clause in reason.split('; '))


def _pair_rows(wave, endpoints, controls):
    """Validate each available witness even if another rank cannot contribute a row."""
    rows = []
    direction = wave['orientation']
    regime = wave['stratum']
    grouped = regime in (C, D)
    ranks = {rank for members in wave['groups'] for rank in members}
    require(controls.keys() == endpoints.keys() == ranks and (regime not in (B, D) or ranks == set(range(8))),
            'missing or foreign wave rank')
    for r, control in controls.items():
        if 'rejected' not in control:
            validate_query(control, 'minimal', wave['trial'], analyzed=True)
            reads = grouped or r % 2 != direction
            verify_tokens(control['token'], wave['wave_id'], (r ^ 1) if reads else r)
    # A negative may survive a later True. Only the profile can prove device overlap.
    comparison_ok = True
    if regime in (B, D) and all('rejected' not in c for c in controls.values()):
        comparison = clean_comparison(controls)
        comparison_ok = comparison['strict_overlap'] and comparison['within_spread']
    for members in wave['groups']:
        for src in members if grouped else [members[direction]]:
            (dst,) = set(members) - {src}
            sender, receiver = endpoints[src], endpoints[dst]
            validate_peer_timing(sender.get('host_timing'), receiver.get('host_timing'), 'profile')
            have_profile = 'rejected' not in sender and 'rejected' not in receiver
            if have_profile:
                posts = [endpoints[r]['post'] for r in members]
                service = service_interval(posts, receiver['release'])
            if any('rejected' in controls[r] for r in members):
                continue
            clean = controls[dst]
            validate_peer_timing(controls[src], clean, 'minimal')
            later_lo = max(controls[r]['span_ns'][0] for r in members)
            later_hi = max(controls[r]['eligible'] for r in members)
            clean_lo = max(0, clean['query'] - later_hi) if clean['query'] is not None else 0
            clean_hi = clean['span_ns'][1] - later_lo
            interval([clean_lo, clean_hi], 'minimal service envelope')
            if not have_profile:
                continue
            rows.append(
                dict(
                    wave_id=wave['wave_id'],
                    stratum=regime,
                    group=members,
                    src=src,
                    dst=dst,
                    bytes=SIZE,
                    primitive='batch_isend_irecv',
                    grouped_completion=grouped,
                    start='effective_posts',
                    end='usable_release',
                    clock='common_aligned_ns',
                    post_bounds_ns=posts,
                    release_bounds_ns=receiver['release'],
                    device_intervals_ns=[endpoints[r]['device'] for r in members],
                    **service,
                    minimal_comparison_resolved=comparison_ok,
                    minimal_service_ns=[clean_lo, clean_hi],
                    clean_minus_traced_ns=[clean_lo - service['upper_ns'], clean_hi - service['lower_ns']],
                )
            )
    return rows


def assemble(wave, endpoints, controls):
    rows = _pair_rows(wave, endpoints, controls)
    require(all('rejected' not in row for row in (*endpoints.values(), *controls.values())),
            'cannot assemble rows for a rejected wave')
    return rows


def wave_outcome(wave, endpoints, controls):
    """Refuse the entire attempted wave, retaining its original stratum and evidence."""
    outcome = dict(**wave, endpoints=endpoints, minimal=controls)
    try:
        reasons = [
            f'r{r}: {row["rejected"]}'
            for records in (endpoints, controls)
            for r, row in records.items()
            if 'rejected' in row
        ]
        rows = _pair_rows(wave, endpoints, controls)
        if reasons:
            outcome['rejected'] = '; '.join(reasons)
            return outcome
        if wave['stratum'] in (B, D):
            outcome['minimal_comparison'] = clean_comparison(controls)
            outcome['common_device_ns'] = simultaneous(rows, wave['stratum'])
        outcome['rows'] = rows
    except (ValueError, KeyError, TypeError) as exc:
        outcome['rejected'] = str(exc)
        if not (wave['stratum'] in (B, D) and str(exc) in SIMULTANEITY_REJECTIONS):
            outcome['incomplete'] = True
    return outcome


def wave_incomplete(w):
    """An exported wave needs an explicit False from the wave and each trace/control slot."""
    if not isinstance(w, dict) or w.get('incomplete') is not False:
        return True
    for field in ('endpoints', 'minimal'):
        records = w.get(field)
        if not isinstance(records, dict) or any(not isinstance(row, dict) or row.get('incomplete') is not False
                                                for row in records.values()):
            return True
    return False



def completeness(waves, floor):
    """Count retained B/D waves once each, within their registered cells."""
    complete = True
    cells = {}
    for w in waves:
        if wave_incomplete(w):
            complete = False  # includes warmups
        elif w['trial'] < 0:
            reasons = [f'r{r}: {ep["rejected"]}' for r, ep in w['endpoints'].items() if 'rejected' in ep]
            complete &= (all('rejected' not in c for c in w['minimal'].values()) and
                         all(warm_rejection(ep['rejected']) for ep in w['endpoints'].values() if 'rejected' in ep) and
                         ((w.get('rejected') == '; '.join(reasons) and 'rows' not in w) if reasons else
                          'rejected' not in w or w['stratum'] in (B, D) and w['rejected'] in SIMULTANEITY_REJECTIONS))
        if w['trial'] < 0:
            continue
        admitted = 'rows' in w
        if w['stratum'] in (A, C):
            complete &= admitted
            continue
        key = w['stratum'], w['repetition'], w['orientation']
        counts = cells.setdefault(key, dict(stratum=key[0], repetition=key[1], orientation=key[2],
                                            admitted=0, rejected=0))
        counts['admitted' if admitted else 'rejected'] += 1
        complete = complete and all('rejected' not in v for v in (*w['endpoints'].values(), *w['minimal'].values()))
        complete &= admitted or w.get('rejected') in SIMULTANEITY_REJECTIONS
    return complete and all(c['admitted'] >= floor for c in cells.values()), list(cells.values())


def probe_qualification(waves):
    """Use matched warmups only. A missing, malformed or misassigned arm cannot qualify a cell."""
    def exposure(w, c):
        return dict(wave_id=w['wave_id'], trial=w['trial'], eligibility_path=c['eligibility_path'],
                    poll_count=c['poll_count'], negative_count=sum(not done for _, done in c['polls']),
                    stop_reason=c['stop_reason'])

    def covers(pair, ret):
        return (pair['eligibility_path'] == ret['eligibility_path'] and pair['probe_poll_count'] >= ret['poll_count']
                and pair['probe_negative_count'] >= ret['negative_count'] and
                (ret['stop_reason'] != 'budget_exhausted' or pair['probe_stop_reason'] == 'budget_exhausted'))

    cells = {}
    warm_trials = {trial for pair in WARM_PAIRS for trial in pair}
    for w in waves:
        partners = {r: peer for a, b in w['groups'] for r, peer in ((a, b), (b, a))}
        ranks = partners.keys()
        keys = {r: (w['stratum'], w['orientation'], r) for r in sorted(ranks)}
        for key in keys.values():
            cells.setdefault(key, ({}, []))
        if wave_incomplete(w) or (w['trial'] < 0 and w['trial'] not in warm_trials):
            continue
        arm = rank_records(w['minimal'])
        valid = {}
        for r, c in arm.items():
            if r not in ranks or not isinstance(c, dict) or 'rejected' in c:
                continue
            try:
                validate_query(c, 'minimal', w['trial'], analyzed=True)
            except (KeyError, ValueError, TypeError):
                continue
            valid[r] = exposure(w, c)
            if w['trial'] >= 0:
                cells[keys[r]][1].append(valid[r])
        if w['trial'] >= 0 or arm.keys() != ranks or valid.keys() != ranks:
            continue
        comparison = clean_comparison(arm)
        if (probe_limit('minimal', w['trial']) and any(not c['poll_count'] for c in arm.values())
                or w['stratum'] in (B, D) and not comparison['within_spread']):
            continue
        for r, c in arm.items():
            cells[keys[r]][0][w['repetition'], w['trial']] = dict(
                valid[r], elapsed_ns=c['sync_return_ns'] - c['batch_entry_ns'],
                wave_spread_ns=comparison['post_spread_ns'],
                arrival_lag_ns=arm[partners[r]]['eligible'] - c['batch_entry_ns'])
    results = []
    for (regime, orientation, rank), (samples, retained) in cells.items():
        pairs = []
        for rep in range(3):
            for probe, sham in WARM_PAIRS:
                a, b = samples.get((rep, probe)), samples.get((rep, sham))
                if not a or not b or a['eligibility_path'] != b['eligibility_path']:
                    continue
                spread_diff = abs(a['wave_spread_ns'] - b['wave_spread_ns'])
                lag_diff = abs(a['arrival_lag_ns'] - b['arrival_lag_ns'])
                if max(spread_diff, lag_diff) <= WARM_PAIR_SPREAD_DIFF_NS:
                    pairs.append(dict(repetition=rep, probe=a, no_poll=b, delta_ns=a['elapsed_ns'] - b['elapsed_ns'],
                                      eligibility_path=a['eligibility_path'], probe_spread_ns=a['wave_spread_ns'],
                                      no_poll_spread_ns=b['wave_spread_ns'], spread_diff_ns=spread_diff,
                                      arrival_lag_diff_ns=lag_diff, probe_poll_count=a['poll_count'],
                                      probe_negative_count=a['negative_count'], probe_stop_reason=a['stop_reason']))
        delta = median(abs(pair['delta_ns']) for pair in pairs) if len(pairs) == 3 * len(WARM_PAIRS) else None
        uncovered = []
        for ret in retained:
            covering = [abs(pair['delta_ns']) for pair in pairs if covers(pair, ret)]
            cov_delta = median(covering) if covering else None
            if cov_delta is None or cov_delta > PROBE_DELTA_NS:
                uncovered.append(dict(ret, covering_pair_count=len(covering), covering_median_abs_delta_ns=cov_delta))
        results.append(dict(stratum=regime, orientation=orientation, rank=rank, pairs=pairs,
                            median_abs_delta_ns=delta, retained_count=len(retained), uncovered_retained=uncovered,
                            qualified_retained_count=len(retained) - len(uncovered),
                            passed=delta is not None and delta <= PROBE_DELTA_NS and not uncovered))
    return dict(max_overhead_ns=PROBE_DELTA_NS, cells=results, passed=bool(results) and all(r['passed'] for r in results))


def validate_trace_schedule(outcomes, profiles, scheduled, baseline_errors):
    """Keep identity on each SQLite trace; only RAW intervals can cross rank boundaries."""
    waves = {w['wave_id']: w for w in outcomes}
    invalid = set()
    for r, error in baseline_errors.items():
        invalid.add((r, 'baseline'))
        reject_incomplete(outcomes[0], f'r{r} baseline: {error}')

    first_wave = outcomes[0]
    starts = [ep['host_timing']['clock_bounds_ns'][0] for ep in first_wave['endpoints'].values()
              if 'clock_bounds_ns' in ep.get('host_timing', {})]
    for r, profile in profiles.items():
        baseline = profile.blocks.get('baseline')
        if starts and baseline and baseline.anchors[-1][2] > min(starts):
            reject_incomplete(first_wave, f'r{r} baseline clock3 overlaps first clock0')
        owners = {}
        prev = None
        faults = defaultdict(set)
        for slot in ['baseline', *scheduled[r]]:
            block = profile.blocks.get(slot)
            if block is None:
                continue
            if prev is not None:
                left = profile.blocks[prev]
                try:
                    require(left.anchors[-1][1] <= block.anchors[0][0], 'overlapping trace clock windows')
                    ClockMap(left.anchors + block.anchors, profile.settings['resolution_ns'])
                except ValueError as exc:
                    for owner in (prev, slot):
                        faults[owner].add(f'trace chronology {prev} -> {slot}: {exc}')
            prev = slot
            for kind, keys in (('activity', block.activities), ('CUDA call', block.calls)):
                for key in keys:
                    first = owners.setdefault(key, slot)
                    if first != slot:
                        for owner in (first, slot):
                            faults[owner].add(f'{kind} owned by blocks {first} and {slot}')
        for slot, reasons in faults.items():
            invalid.add((r, slot))
            if slot != 'baseline':
                reject_incomplete(waves[slot], f'r{r}: ' + '; '.join(sorted(reasons)))

    for slot, w in waves.items():
        if w['stratum'] not in (A, C) or w['incomplete']:
            continue
        windows = [profiles[r].blocks[slot].measured_window for r in w['endpoints']]
        active = min(lo for lo, _ in windows), max(hi for _, hi in windows)
        measured = w['endpoints'].keys()
        for r in measured:
            profile = profiles[r]
            try:
                require(not profile.active_pair_overlap(profile.blocks[slot], measured, active,
                                                        check_local='rejected' not in w['endpoints'][r]),
                        f'activity from r{r} on a measured GPU overlaps isolated wave')
            except ValueError as exc:
                reject_incomplete(w, f'pair isolation: {exc}')
        for r in sorted(set(scheduled) - measured):
            slots = scheduled[r]
            i = bisect_left(slots, slot)
            left = slots[i - 1] if i else 'baseline'
            right = slots[i] if i < len(slots) else None
            try:
                require(r in profiles and all(k in profiles[r].blocks and (r, k) not in invalid for k in (left, right)),
                        f'idle r{r} lacks bracketing GPU calibration')
                profile = profiles[r]
                require(not profile.idle_overlap(r, profile.blocks[left], profile.blocks[right], active, measured),
                        'activity overlaps isolated wave')
                require(all(k == 'baseline' or not waves[k]['endpoints'][r]['incomplete'] for k in (left, right)),
                        f'idle r{r} lacks bracketing GPU calibration')
            except (ValueError, TypeError) as exc:
                reject_incomplete(w, f'idle isolation: activity on idle r{r}: {exc}')


def analyze(directory, plan_hash):
    from submit_cp_p2p_benchmark import plan

    def read(name):
        return json.loads((directory / name).read_bytes())

    inv = read('inventory.json')
    p = read('plan.json')
    require(
        sha256(directory / 'plan.json') == inv['plan_sha256'] == plan_hash and p == plan(p['marker']),
        'foreign registration or instrument source',
    )
    hashes = inv['files']
    require(
        all(Path(name).name == name and sha256(directory / name) == v for name, v in hashes.items()),
        'profile inventory changed',
    )
    require(inv['topology'] and inv['node'], 'missing node topology')
    card_indices = nvml_by_uuid(inv['cards'])
    require(p.get('transport_policy') == TARGET_TRANSPORT, 'unregistered target transport policy')
    require(p.get('capture_policy') == capture_policy(), 'unregistered capture policy')
    placement_keys = ('policy', 'topology', 'requested', 'helpers', 'applied', 'helpers_applied')
    waves = {w['wave_id']: w for w in p['waves']}
    endpoints = {}
    minimal = {}
    identities = set()
    uuids = set()
    builds = set()
    receipt = {}
    nvml_by_rank = {}
    log_names = {}
    profile_records = {}
    profiles = {}
    baseline_errors = {}
    rendezvous = {mode: {slot: {} for slot in waves} for mode in p['modes']}
    for rank in range(8):
        slots = {w['wave_id'] for w in p['waves'] if list(PAIRS[rank // 2]) in w['groups']}
        settings = {}
        for mode in p['modes']:
            name = f'{mode}-{rank}.json'
            require(name in hashes, 'unbound rank record')
            rec = read(name)
            s = settings[mode] = rec['settings']
            for slot, timing in rec['rendezvous'].items():
                require(str(int(slot)) == slot and int(slot) in waves, 'foreign rendezvous wave')
                rendezvous[mode][int(slot)][rank] = timing
            aff = s['affinity']
            expected = affinity_request(aff['topology'], rank)
            require(aff.keys() == {*placement_keys, 'threads_before', 'threads_after'} and
                    {k: aff[k] for k in placement_keys} ==
                    dict(expected, applied=expected['requested'], helpers_applied=expected['helpers']),
                    f'unregistered issuer/helper affinity on r{rank}')
            validate_thread_affinities(aff, s['tid'])
            pid = s['pid']
            cap = s.get('capability')
            require(
                rec['mode'] == mode
                and rec['registration'] == plan_hash
                and s['rank'] == rank
                and s['group'] == list(PAIRS[rank // 2])
                and s['nondeterministic'] == '0'
                and s['environment']
                == {
                    'CUDA_DEVICE_MAX_CONNECTIONS': '1',
                    'TORCH_NCCL_BLOCKING_WAIT': None,
                    'NCCL_BLOCKING_WAIT': None,
                    'TORCH_NCCL_USE_COMM_NONBLOCKING': '0',
                }
                and type(s.get('nccl_options_blocking')) is int and s['nccl_options_blocking'] != 0
                and not s['high_priority']
                and not s['blocking_wait']
                and 'H800' in s['device']
                and isinstance(cap, list) and len(cap) == 2 and all(type(x) is int for x in cap) and cap == [9, 0]
                and s['te'] == '2.20.2'
                and set(rec['waves']) <= {str(slot) for slot in slots},
                'foreign rank, trial inventory or runtime',
            )
            logs = [n for n in hashes if n.startswith(mode + '.nccl.') and n.endswith(f'.{pid}.log')]
            require(len(logs) == 1, 'missing or ambiguous NCCL transport log')
            require(
                s.get('transport') == TARGET_TRANSPORT['environment']
                and s.get('transport_policy') == TARGET_TRANSPORT['name']
                and Path(s.get('nccl_debug_file', '')).name == f'{mode}.nccl.%h.%p.log',
                'conflicting NCCL transport settings',
            )
            log_names[rank, mode] = logs[0]
            require(
                s['nccl_library'] == p['nccl_library']
                and s['nccl_sha256'] == p['source_sha256'][p['nccl_library']],
                'loaded NCCL library differs from registration',
            )
            builds.add(
                (
                    s['torch'],
                    s['torch_commit'],
                    s['cuda'],
                    s['te'],
                    s['nccl_sha256'],
                    tuple(s['nccl_build']),
                    tuple(s['nccl_runtime']),
                )
            )
            identities.add((s['host'], s['boot_id'], s['time_namespace']))
            uuid = normalize_uuid(s['uuid']) if isinstance(s.get('uuid'), str) else None
            require(uuid in card_indices, 'unmatched minimal/profile device or placement')
            s['nvml_index'] = card_indices[uuid]
            uuids.add(uuid)
            if mode == 'minimal':
                minimal.update({(int(k), rank): v for k, v in rec['waves'].items()})
            else:
                profile_records[rank] = sorted(slots), rec['waves'], rec.get('baseline_calibration')
        receipt[rank] = settings
        require(
            all(
                settings['profile'][k] == settings['minimal'][k]
                for k in ('uuid', 'transport', 'environment', 'nccl_options_blocking')
            ) and all(settings['profile']['affinity'][k] == settings['minimal']['affinity'][k] for k in placement_keys),
            'unmatched minimal/profile device or placement',
        )
        nvml_by_rank[rank] = settings['profile']['nvml_index']

    require(
        len(identities) == len(builds) == 1
        and len(uuids) == 8
        and set(nvml_by_rank.values()) == set(range(8)),
        'mixed node, time namespace, runtime or GPU placement',
    )
    require(all(receipt[r]['minimal']['affinity']['topology'] == receipt[0]['minimal']['affinity']['topology']
                for r in range(8)), 'rank CPU topology differs; cannot prove disjoint physical issuers')
    verify_transport(directory, inv['topology'], receipt, log_names)
    device_uuids = {r: normalize_uuid(v['profile']['uuid']) for r, v in receipt.items()}
    for rank in range(8):
        s = receipt[rank]['profile']
        slots, profiled, baseline = profile_records[rank]
        require(
            {f'rank{rank}.sqlite', f'rank{rank}.nsys-rep'} <= hashes.keys(), 'missing bound Nsight export'
        )
        with closing(
            sqlite3.connect(
                (directory / f'rank{rank}.sqlite').resolve().as_uri() + '?immutable=1&mode=ro', uri=True
            )
        ) as db:
            verify_profile_bus(db, s)
            try:
                profile = profiles[rank] = Profile(db, s, device_uuids)
            except ProfileIdentityError:
                raise
            except (Missing, ValueError, sqlite3.Error) as exc:
                baseline_errors[rank] = str(exc)
                for slot in slots:
                    endpoints[slot, rank] = dict(rejected=str(exc), incomplete=True)
                continue
            if not profile.scopes.keys() <= set(slots):
                raise ProfileIdentityError('foreign SQLite wave ID')
            try:
                block = profile.baseline_block(baseline)
                deadline = rendezvous['profile'][p['waves'][0]['wave_id']][rank]['deadline_ns']
                require(block.anchors[-1][2] <= deadline - DEADLINE_LEAD_NS,
                        'baseline clock3 overlaps first deadline creation')
            except (Missing, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
                baseline_errors[rank] = str(exc)
            for slot in slots:
                if str(slot) not in profiled:
                    endpoints[slot, rank] = dict(rejected='missing profile rank record', incomplete=True)
                    continue
                row, w = profiled[str(slot)], waves[slot]
                errors, token_errors = worker_record_errors(row, 'profile', w, rank)
                incomplete = bool(errors or token_errors)
                try:
                    if slot not in profile.scopes:
                        raise ValueError('missing SQLite scope slot')
                    barrier = rendezvous['profile'][slot][rank]['measure_barrier_exit_ns']
                    ep = profile.endpoint(slot, row, w['stratum'], w['orientation'], measure_barrier_exit_ns=barrier)
                except WarmContaminationError as exc:
                    errors.append(str(exc))
                    incomplete |= w['trial'] >= 0
                except (Missing, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
                    errors.append(str(exc))
                    incomplete = True
                errors.extend(token_errors)
                endpoints[slot, rank] = dict(rejected='; '.join(errors), incomplete=incomplete) if errors else ep
    directed = dict(basis=BASIS, accounting=DIRECTED, trials=[])
    grouped = []
    outcomes = []
    for wave in p['waves']:
        slot = wave['wave_id']
        ranks = [r for group in wave['groups'] for r in group]
        eps = {r: endpoints[slot, r] for r in ranks}
        for r, ep in eps.items():
            # Retain host diagnostics even when trace reconstruction rejects this endpoint.
            raw = profile_records[r][1].get(str(slot))
            if isinstance(raw, dict):
                ep['host_timing'] = {k: v for k, v in raw.items() if k not in ('anchors', 'probes', 'token')}
                anchors = raw.get('anchors')
                names = ('clock0', 'clock1', 'clock2', 'clock3')
                if isinstance(anchors, dict) and all(type(anchors.get(k)) is int for k in names):
                    ep['host_timing']['clock_bounds_ns'] = [anchors[k] for k in names]
        clean = {
            r: minimal.get((slot, r), dict(rejected='missing minimal rank record', incomplete=True))
            for r in ranks
        }
        for r, control in clean.items():
            if (slot, r) not in minimal:
                continue
            query_errors, token_errors = worker_record_errors(control, 'minimal', wave, r)
            errors = query_errors + token_errors
            if errors:
                clean[r] = dict(control if isinstance(control, dict) else {}, rejected='; '.join(errors), incomplete=True)
        # Raw records carry timing evidence; the analyzer supplies the per-slot verdict.
        for row in (*eps.values(), *clean.values()):
            row.setdefault('incomplete', False)
        outcome = wave_outcome(wave, eps, clean)
        outcome['incomplete'] = outcome.get('incomplete', False) or any(row['incomplete'] for row in (*eps.values(), *clean.values()))
        outcome['rendezvous'] = {mode: rdv[slot] for mode, rdv in rendezvous.items()}
        try:
            validate_rendezvous(rendezvous['minimal'][slot], clean)
            validate_rendezvous(rendezvous['profile'][slot], {r: ep.get('host_timing', {}) for r, ep in eps.items()},
                                require_clock_bounds=True)
        except (KeyError, TypeError, ValueError) as exc:
            reject_incomplete(outcome, f'rendezvous: {exc}')
        outcomes.append(outcome)
    validate_trace_schedule(outcomes, profiles, {r: data[0] for r, data in profile_records.items()}, baseline_errors)
    for mode in ('minimal', 'profile'):
        for indices, reason in validate_mode_chronology(outcomes, mode):
            for i in indices:
                reject_incomplete(outcomes[i], reason)
    for w in outcomes:
        if w['trial'] >= 0 and 'rows' in w:
            (directed['trials'] if w['stratum'] in (A, B) else grouped).extend(w['rows'])
    floor = p['min_simultaneous_per_cell']
    complete, cells = completeness(outcomes, floor)
    qualification = probe_qualification(outcomes)
    return dict(
        format='t05-p2p-analysis-v1',
        case=CASE,
        domain='H800_SXM',
        inventory_sha256=sha256(directory / 'inventory.json'),
        registration=plan_hash,
        ranks=receipt,
        capture_policy=p['capture_policy'],
        waves=outcomes,
        directed=directed,
        grouped=grouped,
        min_simultaneous_per_cell=floor,
        max_post_spread_ns=SPREAD_NS,
        **{key: p[key] for key in matched_skew_policy()},
        simultaneous_cells=cells,
        probe_qualification=qualification,
        complete=complete and qualification['passed'],
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    a = parser.parse_args()
    report = analyze(a.directory, a.plan_sha256)
    write_json(a.output, report, exclusive=True)
    raise SystemExit(0 if report['complete'] else 2)
