"""Reopen a frozen eight-rank acquisition. Every scheduled wave has an outcome, including refusals."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from cp_p2p_profile import Profile, ProfileIdentityError, ProfileSlotError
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
    SPREAD_NS,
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


def validate_query(row, mode):
    if not (isinstance(row, dict) and type(row['eligible']) is int and type(row['query']) is int
            and type(row['completed']) is bool):
        raise MalformedControl('invalid control query')
    a, b = interval(row['span_ns'], mode + ' wall span')
    require(a <= row['eligible'] <= row['query'] <= b, 'invalid control query')


def assemble(wave, endpoints, controls):
    rows = []
    direction = wave['orientation']
    regime = wave['stratum']
    grouped = regime in (C, D)
    for control in controls.values():
        validate_query(control, 'minimal')
    # Without a trace this is only a comparison/control, never device-overlap evidence.
    # A control whose host witnesses cannot resolve concurrency cannot settle overhead.
    comparison_ok = True
    if regime in (B, D):
        latest = max(v['eligible'] for v in controls.values())
        comparison_ok = (
            all(not v['completed'] for v in controls.values())
            and latest < min(v['query'] for v in controls.values())
            and latest - min(v['span_ns'][0] for v in controls.values()) <= SPREAD_NS
        )
    for members in wave['groups']:
        posts = [endpoints[r]['post'] for r in members]
        # Post array always follows group membership, also for reverse-direction trials.
        for src in members if grouped else [members[direction]]:
            (dst,) = set(members) - {src}
            receiver = endpoints[dst]
            for r in members:
                verify_tokens(controls[r]['token'], wave['wave_id'], (r ^ 1) if grouped or r == dst else r)
            service = service_interval(posts, receiver['release'])
            # Conservative clean comparison: bracket service, do not subtract Python spans as prices.
            clean = controls[dst]
            later_lo = max(controls[r]['span_ns'][0] for r in members)
            later_hi = max(controls[r]['eligible'] for r in members)
            clean_lo = max(0, clean['query'] - later_hi) if not clean['completed'] else 0
            clean_hi = clean['span_ns'][1] - later_lo
            interval([clean_lo, clean_hi], 'minimal service envelope')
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
        require(not reasons, '; '.join(reasons))
        rows = assemble(wave, endpoints, controls)
        if wave['stratum'] in (B, D):
            outcome['common_device_ns'] = simultaneous(rows, wave['stratum'])
        outcome['rows'] = rows
    except (ValueError, KeyError) as exc:
        outcome['rejected'] = str(exc)
    return outcome


def completeness(waves, floor):
    """Count retained B/D waves once each, within their registered cells."""
    complete = True
    cells = {}
    for w in waves:
        if w['incomplete']:
            complete = False  # includes warmups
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
        complete &= all('rejected' not in v for v in (*w['endpoints'].values(), *w['minimal'].values()))
        complete &= admitted or w.get('rejected') in SIMULTANEITY_REJECTIONS
    return complete and all(c['admitted'] >= floor for c in cells.values()), list(cells.values())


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
    for rank in range(8):
        slots = {w['wave_id'] for w in p['waves'] if list(PAIRS[rank // 2]) in w['groups']}
        settings = {}
        for mode in p['modes']:
            name = f'{mode}-{rank}.json'
            require(name in hashes, 'unbound rank record')
            rec = read(name)
            s = settings[mode] = rec['settings']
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
                }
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
                profile_records[rank] = slots, rec['waves']
        receipt[rank] = settings
        require(
            all(
                settings['profile'][k] == settings['minimal'][k]
                for k in ('uuid', 'affinity', 'transport', 'environment')
            ),
            'unmatched minimal/profile device or placement',
        )
        nvml_by_rank[rank] = settings['profile']['nvml_index']

    require(
        len(identities) == len(builds) == 1
        and len(uuids) == 8
        and set(nvml_by_rank.values()) == set(range(8)),
        'mixed node, time namespace, runtime or GPU placement',
    )
    verify_transport(directory, inv['topology'], receipt, log_names)
    for rank in range(8):
        s = receipt[rank]['profile']
        slots, profiled = profile_records[rank]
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
                profile = Profile(db, s)
            except ProfileIdentityError:
                raise
            except (Missing, ValueError, sqlite3.Error) as exc:
                for slot in slots:
                    endpoints[slot, rank] = dict(rejected=str(exc), incomplete=True)
                continue
            if not profile.scopes.keys() <= slots:
                raise ProfileIdentityError('foreign SQLite wave ID')
            for slot in slots:
                try:
                    if str(slot) not in profiled or slot not in profile.scopes:
                        reason = (
                            'missing profile rank record'
                            if str(slot) not in profiled
                            else 'missing SQLite scope slot'
                        )
                        endpoints[slot, rank] = dict(rejected=reason, incomplete=True)
                        continue
                    row = profiled[str(slot)]
                    w = waves[slot]
                    # A failed control must not mask a missing trace role on a warmup.
                    profile.validate_roles(slot, w['stratum'], w['orientation'])
                    validate_query(row, 'profile')
                    reads = w['stratum'] in (C, D) or rank % 2 != w['orientation']
                    verify_tokens(row['token'], slot, (rank ^ 1) if reads else rank)
                    endpoints[slot, rank] = profile.endpoint(slot, row, w['stratum'], w['orientation'])
                except (ProfileSlotError, MalformedControl) as exc:
                    endpoints[slot, rank] = dict(rejected=str(exc), incomplete=True)
                except KeyError as exc:
                    endpoints[slot, rank] = dict(
                        rejected=f'missing profile field or SQLite scope: {exc}', incomplete=True
                    )
                except (Missing, ValueError, sqlite3.Error) as exc:
                    endpoints[slot, rank] = dict(rejected=str(exc))
    directed = dict(basis=BASIS, accounting=DIRECTED, trials=[])
    grouped = []
    outcomes = []
    for wave in p['waves']:
        slot = wave['wave_id']
        ranks = [r for group in wave['groups'] for r in group]
        eps = {r: endpoints[slot, r] for r in ranks}
        clean = {
            r: minimal.get((slot, r), dict(rejected='missing minimal rank record', incomplete=True))
            for r in ranks
        }
        for r, control in clean.items():
            if isinstance(control, dict) and 'rejected' in control:
                continue
            try:
                validate_query(control, 'minimal')
                reads = wave['stratum'] in (C, D) or r % 2 != wave['orientation']
                verify_tokens(control['token'], slot, (r ^ 1) if reads else r)
            except KeyError as exc:
                clean[r] = dict(control, rejected=f'missing minimal field: {exc}', incomplete=True)
            except MalformedControl as exc:
                clean[r] = dict(control if isinstance(control, dict) else {}, rejected=str(exc), incomplete=True)
            except ValueError as exc:
                clean[r] = dict(control, rejected=str(exc))
        outcome = wave_outcome(wave, eps, clean)
        outcome['incomplete'] = any(v.get('incomplete', False) for v in (*eps.values(), *clean.values()))
        outcomes.append(outcome)
        if wave['trial'] >= 0 and 'rows' in outcome:
            (directed['trials'] if wave['stratum'] in (A, B) else grouped).extend(outcome['rows'])
    floor = p['min_simultaneous_per_cell']
    complete, cells = completeness(outcomes, floor)
    return dict(
        format='t05-p2p-analysis-v1',
        case=CASE,
        domain='H800_SXM',
        inventory_sha256=sha256(directory / 'inventory.json'),
        registration=plan_hash,
        ranks=receipt,
        waves=outcomes,
        directed=directed,
        grouped=grouped,
        min_simultaneous_per_cell=floor,
        max_post_spread_ns=SPREAD_NS,
        **{key: p[key] for key in matched_skew_policy()},
        simultaneous_cells=cells,
        complete=complete,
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
