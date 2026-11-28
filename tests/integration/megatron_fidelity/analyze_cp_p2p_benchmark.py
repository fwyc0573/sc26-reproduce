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


def routes(text, rank):
    # The pinned P2P connector logs communicator-local ranks and CUDA device
    # ordinals (in brackets). Each process owns only one two-rank NCCL group.
    bodies = {
        line.split(' NCCL INFO ', 1)[1].strip()
        for line in text.splitlines()
        if ' NCCL INFO ' in line and 'Channel ' in line and '->' in line and ' via ' in line
    }
    require(bodies, 'no channel transport selection in NCCL log')
    for body in bodies:
        route = re.fullmatch(
            r'Channel \d+(?:/\d+)?\s*:\s*(\d+)\[(\d+)\] -> (\d+)\[(\d+)\] via P2P/(CUMEM|IPC|direct pointer)(?:/read)?',
            body,
        )
        require(route is not None, 'channel route is not target P2P: ' + body)
        require(
            tuple(map(int, route.groups()[:4])) == (rank % 2, rank, (rank ^ 1) % 2, rank ^ 1),
            f'channel route does not belong to rank {rank} and its CP peer: {body}',
        )
    return sorted(bodies)


def nvlink_pair(topology, rank):
    matrix = re.sub(r'\x1b\[[0-9;]*m', '', topology)
    rows = [line.split() for line in matrix.splitlines() if line.strip()]
    header = next((r for r in rows if r[:2] == ['GPU0', 'GPU1']), [])
    row = next((r[1:] for r in rows if r[0] == f'GPU{rank}' and r != header), [])
    peer = f'GPU{rank ^ 1}'
    return (
        peer in header
        and len(row) > header.index(peer)
        and re.fullmatch(r'NV[1-9]\d*', row[header.index(peer)])
    )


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
    require(len(inv['cards']) == 8 and inv['topology'] and inv['node'], 'missing node topology')
    require(p.get('transport_policy') == TARGET_TRANSPORT, 'unregistered target transport policy')
    waves = {w['wave_id']: w for w in p['waves']}
    endpoints = {}
    minimal = {}
    identities = set()
    uuids = set()
    builds = set()
    receipt = {}
    for rank in range(8):
        slots = {w['wave_id'] for w in p['waves'] if list(PAIRS[rank // 2]) in w['groups']}
        settings = {}
        for mode in p['modes']:
            name = f'{mode}-{rank}.json'
            require(name in hashes, 'unbound rank record')
            rec = read(name)
            s = settings[mode] = rec['settings']
            pid = s['pid']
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
            require(nvlink_pair(inv['topology'], rank), f'no registered NVLink peer for GPU{rank}')
            s['routes'] = routes((directory / logs[0]).read_text(), rank)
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
            if mode == 'minimal':
                minimal.update({(int(k), rank): v for k, v in rec['waves'].items()})
            else:
                profiled = rec['waves']
        receipt[rank] = settings
        s = settings['profile']
        uuids.add(s['uuid'])
        cards = [v.split(',') for v in inv['cards']]
        require(
            all(
                s[k] == settings['minimal'][k]
                for k in ('uuid', 'affinity', 'routes', 'transport', 'environment')
            )
            and any(
                len(c) == 5
                and c[0].strip() == str(rank)
                and 'H800' in c[1]
                and c[3].strip().lower() == '0x232410de'
                and c[2].strip().lower().removeprefix('gpu-') == s['uuid'].lower().removeprefix('gpu-')
                for c in cards
            ),
            'unmatched minimal/profile device or placement',
        )
        require(
            {f'rank{rank}.sqlite', f'rank{rank}.nsys-rep'} <= hashes.keys(), 'missing bound Nsight export'
        )
        with closing(
            sqlite3.connect(
                (directory / f'rank{rank}.sqlite').resolve().as_uri() + '?immutable=1&mode=ro', uri=True
            )
        ) as db:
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
    require(
        len(identities) == len(builds) == 1 and len(uuids) == 8,
        'mixed node, time namespace, runtime or GPU placement',
    )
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
