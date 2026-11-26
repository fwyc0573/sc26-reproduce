"""Decide the predeclared instrument pilot. Neither native time nor a correction factor is an input."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median, pstdev

from attention_elapsed_plan import PROTOCOL, read_plan, require, rules, sparse_boundary
from context_attention_landmarks import AttentionLandmarks, source_policies
from context_budget_protocol import measured_window
from context_operands import protocol, require_release, seal
from target_timing_cases import get_case


def read_business(path, plan, digest, slot):
    b = json.loads(path.read_bytes())
    ident = b['attention_replay']
    purpose = slot['purpose']
    require(
        b.get('passed') is True
        and b.get('execution_completed') is True
        and b['timing_mode'] == 'on'
        and not b.get('synthetic_fixture')
        and 'budget_diagnostic' not in b,
        'incomplete or profiled replay',
    )
    require(
        ident['protocol'] == PROTOCOL and ident['report_only'] is True and ident['plan_sha256'] == digest,
        'wrong protocol or changed plan after launch',
    )
    require(
        all(ident[k] == v for k, v in slot.items()) and ident['run'] == slot['slot'],
        'foreign run identity or slot',
    )
    for k in ('case', 'pilot_steps', 'qualification_sha256'):
        require(ident[k] == b[k] == plan[k], f'foreign {k}')
    rank = slot['rank']
    case = get_case(plan['case']).operand_window(plan['pilot_steps'])
    files = case.evidence()
    require(
        (ident['stage'], ident['cp_position']) == divmod(rank, case.cp), 'wrong pipeline stage or context position'
    )
    require(
        b['rank'] == rank and ident['manifest'] == plan['manifest'] and b['arguments'] == plan['arguments'],
        'wrong rank, operands or configuration',
    )
    require((purpose != 'marker-free') == ('landmarks_sha256' in b), 'wrong instrument for replay purpose')
    require(
        b['recorded_steps'] == case.steps == len(b['samples'])
        and b['warmup_steps'] == plan['measured'][0]
        and [s['ordinal'] for s in b['samples']] == list(range(case.steps))
        and [s['ordinal'] for s in b['samples'] if s['measured']] == plan['measured'],
        'incomplete measured window',
    )
    raw = files['qualification'].read_bytes()
    cert = json.loads(raw)
    manifest = cert['context_manifest']
    require(
        sha256(raw).hexdigest() == plan['qualification_sha256']
        and seal(manifest) == plan['manifest']
        and cert['passed']
        and cert['execution_completed']
        and cert['case'] == case.name
        and cert['pilot_steps'] == case.pilot_steps,
        'wrong qualified operands',
    )
    require_release(
        case, json.loads(files['qualification_submission'].read_bytes()), plan['qualification_sha256'], rank
    )
    from target_dense_timing_matrix import PYTHON, TARGET

    sources = ident['sources']
    paths = source_policies(case, TARGET, Path(PYTHON).parents[1] / 'lib/python3.12/site-packages')
    for p, policy in paths.items():
        rec = sources[str(p)]
        require(rec['policy'] == policy and re.fullmatch('[0-9a-f]{64}', rec['sha256']), f'invalid source {p}')
        if policy in ('gating', 'instrument'):
            require(rec['sha256'] == sha256(p.read_bytes()).hexdigest(), f'changed {policy} source {p}')
        if policy == 'gating':
            require(rec['sha256'] == manifest['sources'][str(p)], f'different qualified source {p}')
    gate = plan['gate']
    hw = ident['hardware']
    rt = ident['runtime']
    require(
        hw['uuid']
        and hw['capability']
        and hw['name'] == gate['hardware']
        and rt['transformer_engine'] == gate['transformer_engine']
        and all(rt[k] for k in ('driver', 'cuda', 'torch', 'python'))
        and ident['CUDA_DEVICE_MAX_CONNECTIONS'] == gate['connections'],
        'wrong hardware or runtime configuration',
    )
    from probe_target_model_constructors import expected_control

    spec = protocol(case)
    require(
        b['resolved_configuration'] == expected_control(case)
        and b['context_attention']
        == dict(cp_comm_type=gate['cp_comm_type'], num_query_groups=spec.heads, kv_channels=spec.channels),
        'different resolved attention configuration',
    )
    config = {
        k: b[k]
        for k in (
            'arguments',
            'resolved_configuration',
            'context_attention',
            'native_nan_check',
            'restored_nan_check',
        )
    }
    require(all(ident['placement'][k] for k in ('host', 'boot', 'affinity')), 'missing worker placement')
    require(
        ident['placement']['omp'] == ident['placement']['mkl'] == gate['cpu_threads'],
        'wrong worker thread allocation',
    )
    cells = {}
    for s in b['samples'][b['warmup_steps'] :]:
        require('capture_error' not in s, 'CMD capture failed')
        counts = Counter()
        for cmd in s['commands']:
            phase = cmd['name'].removesuffix('_step')
            if phase not in plan['phases']:
                continue
            ms = cmd['duration_ms']
            require(math.isfinite(ms) and ms > 0, 'invalid CMD duration')
            prefix = f"rank:{rank}:{phase}_step(stage_id={ident['stage']},batch_id={counts[phase]},"
            require(
                cmd['trace'].startswith(prefix) and cmd['timing_basis'] == 'inclusive_of_exchanges_and_waits',
                'CMD rank, stage, microbatch or timing basis differs',
            )
            cells[s['ordinal'], phase, counts[phase]] = ms
            counts[phase] += 1
        require(counts == dict.fromkeys(plan['phases'], plan['microbatches']), 'missing command envelope')
    require(
        type(b['launch_start_ns']) is int and b['launch_start_ns'] < b['launch_stop_ns'],
        'missing launch order evidence',
    )
    return ident, config, cells, b


def read_sidecar(path, business):
    raw = path.read_bytes()
    side = json.loads(raw)
    ident = business['attention_replay']
    for k in ('run', 'rank', 'case', 'manifest', 'qualification_sha256', 'purpose', 'protocol'):
        require(side['identity'].get(k) == ident[k], f'sidecar from another {k}')
    require(
        side['identity'] == ident and sha256(raw).hexdigest() == business['landmarks_sha256'],
        'sidecar identity or digest differs',
    )
    require(side['columns'] == list(AttentionLandmarks.columns), 'unknown sidecar columns')
    require(
        (side['host_clock'], side['device_clock'])
        == (AttentionLandmarks.host_clock, AttentionLandmarks.device_clock),
        'unknown observation clock',
    )
    return side


def read_ledger(plan, rank):
    path, expected = plan['ledgers'][str(rank)]
    raw = Path(path).read_bytes()
    require(sha256(raw).hexdigest() == expected, 'diagnostic ledger changed')
    if plan['pilot_steps'] is not None:
        require(expected == rules()['pilot_ledgers'][str(rank)][1], 'foreign pilot ledger')
    from context_budget_analysis import forward_overlap

    case = get_case(plan['case']).operand_window(plan['pilot_steps'])
    pos = rank % case.cp
    registration = plan['gate']['activities'][str(pos)]
    groups = defaultdict(list)
    invocations = defaultdict(dict)
    for line in (gzip.decompress(raw) if path.endswith('.gz') else raw).splitlines():
        row = json.loads(line)
        o = row['budget_owner']
        require(o['rank'] == rank, 'foreign rank in launch ledger')
        role = o['role']
        if role in ('replay_io', 'outside_parent', 'step_bookkeeping'):
            continue
        phase = o['phase']
        key = o['step'], phase, o['mb'], o['invocation']
        require(
            role in registration[phase] or role in ('before', 'between', 'after'),
            'unregistered device role: ' + role,
        )
        groups[*key, role].append(row)
        invocations[key][role] = groups[*key, role]
    for (_, phase, _, i), roles in invocations.items():
        for name, signature in registration[phase].items():
            group = roles.get(name, [])
            group.sort(key=lambda r: r['launch_ns'])
            require(
                [r['activity'] for r in group] == signature and len({r['stream'] for r in group}) == 1,
                'wrong registered device dispatch inventory: ' + name,
            )
        base = roles['setup'][0]['stream']
        for name in ('before', 'between', 'after'):
            gap = roles.get(name, [])
            gap.sort(key=lambda r: r['launch_ns'])
            require(all(r['stream'] == base for r in gap), 'unregistered stream crosses ' + name)
        if phase == 'forward':
            check = forward_overlap(roles, i, [], True)
            require(
                check['verdict'] == 'serial-in-issue-order', 'diagnostic does not establish serial forward roles'
            )
        else:
            require(
                all(r['stream'] == base for group in roles.values() for r in group), 'unexpected backward stream'
            )
    return groups


def partition(ends, exclusions):
    """Adjacent causal increments. Only the union exposed on this increment's stream is removed."""
    start = 0.0
    roles = Counter()
    omitted = Counter()
    for inv, role, stop, stream in ends:
        require(start <= stop, f'nonserial {role} frontier {stop} after {start}')
        active = [
            (k, max(start, a), min(b, stop))
            for k, s, a, b in exclusions
            if s == stream and max(a, start) < min(b, stop)
        ]
        cuts = sorted({start, stop, *(v for _, a, b in active for v in (a, b))})
        roles[inv, role] += 0.0
        for a, b in zip(cuts, cuts[1:]):
            kinds = [k for k, x, y in active if x <= a and b <= y]
            if kinds:
                omitted[min(kinds)] += b - a  # wait, CMD I/O, validation/restoration in priority order
            else:
                roles[inv, role] += b - a
        start = stop
    return roles, omitted


def decoded(parent):
    rows = [dict(zip(AttentionLandmarks.columns, r, strict=True)) for r in parent['rows']]
    host = -1
    streams = {}
    for r in rows:
        ms = r['offset_ms']
        s = r['stream']
        h = r['host_ns']
        require(
            type(r['tid']) is int and type(s) is int and type(h) is int and h >= host, 'out-of-order host boundary'
        )
        if ms is not None:
            require(math.isfinite(ms) and ms >= streams.get(s, 0), 'out-of-order stream boundary')
            streams[s] = ms
        host = h
    require(
        rows
        and rows[0]['boundary'] == 'parent.entry'
        and rows[-1]['boundary'] == 'parent.exit'
        and rows[0]['offset_ms'] == 0
        and rows[0]['stream'] == rows[-1]['stream'],
        'missing parent CMD clocks',
    )
    return rows


def conserve(parent, spec, rank, step, cmd_ms, ledger, gate):
    tick = gate['event_resolution_ms']
    rows = decoded(parent)
    phase = parent['phase']
    mb = parent['microbatch']
    env = rows[-1]['offset_ms']
    io = parent['command_io']
    require(
        all(0 <= a <= b <= env for a, b in io)
        and abs(env - math.fsum(b - a for a, b in io) - cmd_ms) <= 0.005 + tick * (len(io) + 1),
        'independent CMD envelope differs',
    )
    eps = [e for e in spec.expected(rank, step, phase, mb) if e['comm_func'] == 'irecv']
    require(
        parent['exchanges'] == [[ep['invocation'], ep['round'], ep, 1] for ep in eps],
        'invocation differs from qualified exchange or native Work count',
    )
    groups = defaultdict(list)
    exclusions = []
    cmd_io = []
    opened = None
    last = -1
    for r in rows:
        n = r['boundary']
        i = r['invocation']
        off = r['offset_ms']
        if i is not None:
            require(type(i) is int and i >= last, 'out-of-order invocation')
            last = i
            groups[i].append(r)
        else:
            require(n in ('parent.entry', 'parent.exit', 'io.entry', 'io.exit'), 'unowned boundary')
        if n == 'io.entry':
            require(opened is None, 'nested replay I/O')
            opened = r
        elif n == 'io.exit':
            require(
                opened and opened['stream'] == r['stream'] and opened['site'] == r['site'], 'unmatched replay I/O'
            )
            pair = [opened['offset_ms'], off]
            exclusions.append(('io', r['stream'], *pair))
            if r['site']:
                cmd_io.append(pair)
            opened = None
    require(opened is None and io == cmd_io, 'missing CMD I/O pair')
    require(list(groups) == list(range(spec.invocations)), 'missing invocation')
    ends = []
    dispatches = []
    waits = []
    joins = []
    post_to_issue = []
    reasons = []
    gaps = []
    frontier = rows[0]

    def end(i, role, r):
        ends.append((i, role, r['offset_ms'], r['stream']))

    def gap(i, role, entry, exit):
        # All diagnostic activity in these gaps must be on the joined primary stream.
        # No dispatch witness was inserted into unrelated model operators: disclose
        # the enclosing frontier bounds instead of claiming the first kernel starts at entry.
        work = ledger.get((step, phase, mb, i, role), [])
        if not work:
            return
        a, b = entry['offset_ms'], exit['offset_ms']
        width = b - a
        gaps.append(
            dict(
                invocation=i,
                role=role,
                first_start_ms=[a, b],
                last_completion_ms=[a, b],
                width_ms=width,
                diagnostic_first=work[0]['correlation_id'],
                diagnostic_last=work[-1]['correlation_id'],
            )
        )
        # This whole increment is paid on the joined stream. No policy splits a gap
        # at an internal dispatch: the preceding invocation has drained every release
        # and the next invocation hasn't posted. Refuse an actual crossing.
        if any(a < w['release_ms'] < b for w in waits):
            reasons.append(f'{role}: outstanding release in model gap')

    for i, events in groups.items():
        cursor = 0
        base = events[0]['stream']
        lanes = {0: base}
        tid = events[0]['tid']
        require(
            base == rows[0]['stream'] and all(r['tid'] == tid for r in events),
            'foreign invocation issuer or CMD stream',
        )

        def take(name, block=None, stream=None, device=True):
            nonlocal cursor
            require(cursor < len(events), 'missing boundary ' + name)
            r = events[cursor]
            cursor += 1
            require(
                (r['boundary'], r['block']) == (name, block),
                f'missing, duplicate or out-of-order boundary: expected {name}[{block}], got {r["boundary"]}[{r["block"]}]',
            )
            require(stream is None or stream == r['stream'], 'wrong lane at ' + name)
            require((r['offset_ms'] is not None) == device, 'wrong clock at ' + name)
            return r

        previous = None
        releases = {}
        restore_host = {}

        def role(name, block, consumer=None):
            nonlocal previous
            label = name if block is None else f'{name}.{block}'
            lane = lanes.get(block, base)
            if block is not None:
                take(name + '.prepare', block, lane, False)
            calls = []
            while cursor < len(events) and events[cursor]['boundary'].startswith(name + '.'):
                parts = events[cursor]['boundary'].split('.')
                if len(parts) != 3 or parts[1] not in ('first', 'inside', 'last', 'only'):
                    break
                part = parts[1]
                a = take(name + '.' + part + '.issue', block, lane, part != 'inside')
                b = take(name + '.' + part + '.return', block, lane, part != 'inside')
                require(a['site'] == b['site'], 'dispatch site differs')
                calls.append((part, a, b))
            shape = [p for p, _, _ in calls]
            require(
                shape == ['only']
                or (len(shape) >= 2 and shape == ['first'] + ['inside'] * (len(shape) - 2) + ['last']),
                f'incomplete dispatch bounds for {label}',
            )
            evidence = ledger.get((step, phase, mb, i, label), [])
            require(
                evidence and len({r['stream'] for r in evidence}) == 1,
                'missing or mixed launch ownership: ' + label,
            )
            _, a, b = calls[0]
            _, c, d = calls[-1]
            lo = a['offset_ms']
            hi = b['offset_ms']
            finish = d['offset_ms']
            if previous is not None and lo < previous:
                reasons.append(f'{label}: possible overlapping roles')
            previous = finish
            widths = (hi - lo, finish - c['offset_ms'])
            release = consumer
            if max(widths) > gate['maximum_dispatch_bracket_ms']:
                reasons.append(f'{label}: dispatch bracket too wide {max(widths):.6f} ms')
            if release is not None and lo < release < hi:
                reasons.append(f'{label}: release straddled by device start bounds')
            if phase == 'forward' and label == 'correction.0' and c['offset_ms'] < release < finish:
                reasons.append(f'{label}: source completion bounds straddle copy release')
            if release is not None and len(calls) > 1 and hi < release < c['offset_ms']:
                reasons.append(f'{label}: release inside unobserved interval between dispatches')
            dispatches.append(
                dict(
                    invocation=i,
                    role=label,
                    stream=lane,
                    first_issue_ns=a['host_ns'],
                    last_return_ns=d['host_ns'],
                    first_start_ms=[lo, hi],
                    last_completion_ms=[c['offset_ms'], finish],
                    width_ms=widths,
                    execution_span_ms=[max(0, c['offset_ms'] - hi), finish - lo],
                    submissions_ns=[[x['host_ns'], y['host_ns']] for _, x, y in calls],
                    diagnostic_first=evidence[0]['correlation_id'],
                    diagnostic_last=evidence[-1]['correlation_id'],
                    first_use_ms=[lo, hi]
                    if (name == 'partial' and block == 1 or name == 'correction' and phase == 'backward')
                    else None,
                )
            )
            return a, d

        entry = take('invocation.entry', stream=base)
        label = 'between' if i else 'before'
        end(i, label, entry)
        gap(i, label, frontier, entry)
        role('setup', None)

        def post(block):
            for kind in ('validation',):
                a = take(kind + '.entry', block, base)
                b = take(kind + '.exit', block, base)
                exclusions.append(('validation', base, a['offset_ms'], b['offset_ms']))
            a = take('post.issue', block, base)
            b = take('post.return', block, base)
            s, t = b['site']
            require(a['host_ns'] <= s <= t <= b['host_ns'], 'invalid actual host post')
            end(i, 'setup' if block == 0 else f'correction.{block - 1}', a)
            end(i, 'transport', b)
            x = take('restore.entry', block, base)
            io0 = take('io.entry', block)
            producer = io0['stream']
            local = take('preload.issue', block, producer)
            resumed = take('preload.return', block, producer)
            release = parent['preload_ms']
            require(
                math.isfinite(release) and release <= resumed['offset_ms'] + tick, 'preload resumed before release'
            )
            exclusions.append(('dependency', producer, local['offset_ms'], min(release, resumed['offset_ms'])))
            releases[block] = take('copy.ready', block, producer)['offset_ms']
            take('io.exit', block, producer)
            y = take('restore.exit', block, base)
            exclusions.append(('validation', base, x['offset_ms'], y['offset_ms']))
            restore_host[block] = [x['host_ns'], y['host_ns']]
            return t

        def drain(block, occurrence):
            a = take('drain.entry', block)
            lane = a['stream']
            if phase == 'forward':
                require(lane != base, 'missing second forward lane')
                lanes[1] = lane
            else:
                require(lane == base, 'wrong backward drain stream')
            work = take('work.issue', block, lane, False)
            underlying = take('work.return', block, lane, False)
            loc = take('peer.issue', block, lane)
            resumed = take('peer.return', block, lane)
            b = take('drain.exit', block, lane, False)
            release = releases[block]
            local = loc['offset_ms']
            after = resumed['offset_ms']
            require(release <= after + tick, 'consumer before copy release')
            if a['offset_ms'] < release <= local:
                reasons.append('copy release inside underlying Work before consumer wait; exposed cause ambiguous')
            exclusions.append(('dependency', lane, local, min(release, after)))
            waits.append(
                dict(
                    invocation=i,
                    block=block,
                    occurrence=occurrence,
                    entry_ready_ms=a['offset_ms'],
                    local_ms=local,
                    release_ms=release,
                    resumed_ms=after,
                    tid=a['tid'],
                    entry_ns=a['host_ns'],
                    underlying_issue_ns=work['host_ns'],
                    underlying_return_ns=underlying['host_ns'],
                    return_ns=b['host_ns'],
                )
            )

        t = post(0)
        a, d = role('partial', 0, releases[0])
        post_to_issue.append(a['host_ns'] - t)
        end(i, 'partial.0', d)
        dispatches[-1]['post_return_to_issue_ns'] = post_to_issue[-1]
        dispatches[-1]['restore_interval_ns'] = restore_host[0]
        dispatches[-1]['post_to_issue_without_restoration_ns'] = post_to_issue[-1] - (
            restore_host[0][1] - restore_host[0][0]
        )
        drain(0, 0)
        if phase == 'forward':
            a, d = role('partial', 1, releases[0])
            end(i, 'partial.1', d)
            a, d = role('correction', 0, releases[0])
            end(i, 'correction.0', d)
            lo = take('correction.signal.issue', stream=base)
            hi = take('correction.signal.return', stream=base)
            local = take('correction.wait.issue', stream=lanes[1])
            resumed = take('correction.wait.return', stream=lanes[1])
            require(resumed['offset_ms'] + tick >= lo['offset_ms'], 'correction resumed before release')
            if hi['offset_ms'] - lo['offset_ms'] > gate['maximum_dispatch_bracket_ms']:
                reasons.append('correction release bracket too wide')
            a, d = role('correction', 1, lo['offset_ms'])
            end(i, 'correction.1', d)
            if hi['offset_ms'] > a['offset_ms'] and lo['offset_ms'] < dispatches[-1]['first_start_ms'][1]:
                reasons.append('correction start and source release bounds overlap')
            dest = take('join.issue', stream=base)
            src = take('join.release', stream=lanes[1])
            joined = take('join.return', stream=base)
            require(joined['offset_ms'] + tick >= src['offset_ms'], 'join before source release')
            joins.append(
                dict(
                    invocation=i,
                    correction_release_ms=[lo['offset_ms'], hi['offset_ms']],
                    correction_local_ms=local['offset_ms'],
                    correction_resumed_ms=resumed['offset_ms'],
                    source_ms=src['offset_ms'],
                    destination_ms=dest['offset_ms'],
                    joined_ms=joined['offset_ms'],
                )
            )
            end(i, 'finish', joined)
        else:
            a, d = role('correction', 0, releases[0])
            end(i, 'correction.0', d)
            drain(0, 1)
            post(1)
            a, d = role('partial', 1, releases[0])
            end(i, 'partial.1', d)
            drain(1, 0)
            a, d = role('correction', 1, releases[1])
            end(i, 'correction.1', d)
        frontier = take('invocation.exit', stream=base)
        end(i, 'finish' if phase == 'forward' else 'correction.1', frontier)
        require(cursor == len(events), 'duplicate invocation suffix')
    gap(spec.invocations - 1, 'after', frontier, rows[-1])
    end(spec.invocations - 1, 'after', rows[-1])
    roles, omitted = partition(ends, exclusions)
    increments = [dict(invocation=i, role=k, elapsed_ms=v) for (i, k), v in roles.items() if k != 'transport']
    transport = sum(v for (_, k), v in roles.items() if k == 'transport')
    remainder = env - math.fsum([*roles.values(), *omitted.values()])
    require(abs(remainder) <= tick, 'conservation does not close')
    return dict(
        step=step,
        phase=phase,
        microbatch=mb,
        parent_ms=env,
        transport_ms=transport,
        replay_io_ms=omitted['io'],
        replay_validation_ms=omitted['validation'],
        exposed_wait_ms=omitted['dependency'],
        remainder_ms=remainder,
        local_elapsed_ms=math.fsum(r['elapsed_ms'] for r in increments),
        roles=increments if not reasons else None,
        dispatches=dispatches,
        post_to_partial_issue_ns=post_to_issue,
        waits=waits,
        joins=joins,
        gap_bounds=gaps,
        refusals=reasons,
    )


def positions(rows, position, phase):
    out = {}
    counts = Counter()
    origin = rows[0]['host_ns']
    for r in rows:
        name = r['boundary']
        block = r['block']
        if name in ('parent.entry', 'parent.exit') or not sparse_boundary(
            position, phase, r['invocation'], block, name
        ):
            continue
        key = (r['invocation'], block, name)
        occurrence = counts[key]
        counts[key] += 1
        out[(*key, occurrence, 'host')] = (r['host_ns'] - origin) / 1e6
        if r['offset_ms'] is not None:
            out[(*key, occurrence, 'device')] = r['offset_ms']
        if name == 'post.return':
            for k, t in zip(('call_entry', 'call_return'), r['site'], strict=True):
                out[(*key, occurrence, k)] = (t - origin) / 1e6
    return out


def evidence(plan, ident, cells, b, path, ledger):
    purpose = ident['purpose']
    side = read_sidecar(path, b)
    high = side['pool_high_water']
    case = get_case(plan['case']).operand_window(plan['pilot_steps'])
    require(
        len(high) == case.steps
        and all(type(n) is int and n >= 0 for n in high)
        and max(high) <= max(high[: b['warmup_steps']]),
        'invalid event pool high-water marks',
    )
    require([s['step'] for s in side['steps']] == plan['measured'], 'missing sidecar step')
    by_parent = {}
    totals = []
    points = {}
    errors = []
    for step in side['steps']:
        if purpose in ('host', 'selective'):
            tid, stream, stamp = step['preload_source']
            begin, stop = step['preload_ns']
            require(
                type(tid) is int and type(stream) is int and begin <= stamp <= stop,
                'invalid preload issuer or host boundary',
            )
        require(
            all(
                type(tid) is int and type(stream) is int and start <= stop and (ms is None or ms >= 0)
                for tid, stream, start, stop, ms in step['outside_io']
            ),
            'invalid outside-parent replay I/O',
        )
        for parent in step['parents']:
            key = step['step'], parent['phase'], parent['microbatch']
            require(key in cells and key not in by_parent, 'foreign or duplicate parent')
            by_parent[key] = True
            rows = decoded(parent)
            if purpose == 'selective':
                try:
                    t = conserve(parent, protocol(case), ident['rank'], key[0], cells[key], ledger, plan['gate'])
                    totals.append(t)
                    errors.extend(f'{key}: {msg}' for msg in t['refusals'])
                except ValueError as e:
                    errors.append(f'{key}: {e}')
            if purpose in ('selective', 'placement'):
                for pos in plan['gate']['placements'] if purpose == 'selective' else [ident['position']]:
                    points[key, pos] = positions(rows, pos, key[1])
                if purpose == 'placement':
                    require(
                        all(
                            sparse_boundary(ident['position'], key[1], r['invocation'], r['block'], r['boundary'])
                            for r in rows
                        ),
                        'placement recorded other boundaries',
                    )
            elif purpose == 'host':
                require(
                    all(
                        r['offset_ms'] is None
                        for r in rows
                        if r['boundary'] not in ('parent.entry', 'parent.exit', 'io.entry', 'io.exit')
                    )
                    and any(r['boundary'] == 'partial.prepare' for r in rows),
                    'host-only probe inventory differs',
                )
    if purpose == 'installed':
        require(not by_parent and not any(high), 'installed hooks recorded observations')
    else:
        require(by_parent.keys() == cells.keys(), 'sidecar missing CMD parent')
    if purpose == 'host':
        require(not any(high), 'host-only hooks recorded device events')
    return dict(pool_high_water=high, parents=totals, refusals=errors), points


def paired_cells(plan, rank, pair, variant, marked, control):
    require(marked.keys() == control.keys(), 'different paired CMD inventory')
    rows = []
    strata = []
    for phase in plan['phases']:
        part = []
        for step in plan['measured']:
            for mb in range(plan['microbatches']):
                key = step, phase, mb
                a, b = marked[key], control[key]
                d = a - b
                part.append(
                    dict(
                        step=step,
                        phase=phase,
                        microbatch=mb,
                        observed_ms=a,
                        control_ms=b,
                        difference_ms=d,
                        absolute_difference_ms=abs(d),
                        relative=d / b,
                        signed_percent=100 * d / b,
                    )
                )
        abs_d = [abs(c['relative']) for c in part]
        med = median(abs_d)
        peak = max(abs_d)
        signed = [c['difference_ms'] for c in part]
        strata.append(
            dict(
                phase=phase,
                median_absolute_relative=med,
                maximum_absolute_relative=peak,
                minimum_ms=min(signed),
                maximum_ms=max(signed),
                spread_ms=pstdev(signed),
                passed=med <= plan['gate']['median_absolute_relative']
                and peak <= plan['gate']['maximum_absolute_relative'],
            )
        )
        rows.extend(part)
    return dict(rank=rank, pair=pair, purpose=variant, cells=rows, strata=strata)


def decide(plan, digest, directory):
    result = dict(
        protocol=PROTOCOL,
        plan_sha256=digest,
        report_only=True,
        freeze=False,
        price_freeze=dict(
            verdict='refused',
            reason='held-out release-policy sensitivity not established',
            maximum_step_sensitivity=plan['gate']['maximum_step_sensitivity'],
        ),
        verdict='refused',
        pairs=[],
        runs=[],
        placement=[],
        reasons=[],
    )
    noisy = intrusive = False
    runs = set()
    sources = None
    manifest = None
    software = None
    for rank in plan['ranks']:
        ledger = read_ledger(plan, rank)
        previous = None
        reference = None
        pending = None
        selective = []
        independent = []
        for slot in (s for s in plan['launches'] if s['rank'] == rank):
            root = directory / f'rank{rank}' / slot['slot']
            ident, config, cells, b = read_business(root / 'business.json', plan, digest, slot)
            same = {k: v for k, v in ident.items() if k not in ('purpose', 'slot', 'position', 'pair', 'run')}
            same['configuration'] = config
            require(
                reference is None or reference == same,
                f'rank {rank}: replay differs in operands, placement or configuration',
            )
            reference = same
            require(
                sources in (None, ident['sources']) and manifest in (None, ident['manifest']),
                'different source or manifest across ranks',
            )
            require(software in (None, ident['runtime']), 'different runtime across ranks')
            sources, manifest, software = ident['sources'], ident['manifest'], ident['runtime']
            require(ident['run'] not in runs, 'duplicate run identity')
            runs.add(ident['run'])
            require(
                previous is None or previous <= b['launch_start_ns'],
                f'rank {rank}: actual run order differs from counterbalanced plan',
            )
            previous = b['launch_stop_ns']
            purpose = slot['purpose']
            run = dict(**slot, run=ident['run'])
            result['runs'].append(run)
            if purpose == 'marker-free':
                require(not (root / 'attention-landmarks.json').exists(), 'marker-free control has observations')
            if purpose != 'marker-free':
                report, points = evidence(plan, ident, cells, b, root / 'attention-landmarks.json', ledger)
                run.update(report)
                result['reasons'].extend(f'{slot["slot"]}: {e}' for e in report['refusals'])
                if purpose == 'selective':
                    selective.append((slot['slot'], points))
                if purpose == 'placement':
                    independent.append((slot, points))
                    continue
            if pending is None:
                pending = slot, cells
                continue
            first, left = pending
            pending = None
            require(
                first['pair'] == slot['pair'] and 'marker-free' in (first['purpose'], purpose),
                'missing matched control',
            )
            if purpose == 'marker-free':
                variant = first['purpose']
                a, c = left, cells
            else:
                variant = purpose
                a, c = cells, left
            pair = paired_cells(plan, rank, slot['pair'], variant, a, c)
            result['pairs'].append(pair)
            if not all(s['passed'] for s in pair['strata']):
                if variant == 'marker-free':
                    noisy = True
                if variant == 'selective':
                    intrusive = True
        for slot, points in independent:
            pos = slot['position']
            require(selective, 'placement without selective reference')
            for ref, all_points in selective:
                for (key, _), sparse in points.items():
                    shared = all_points[key, pos]
                    require(shared.keys() == sparse.keys(), 'missing or duplicate independently timed boundary')
                    require(sparse or (key[1] == 'backward' and pos == 'join'), 'empty placement repeat')
                    for coord, t in sparse.items():
                        delta = t - shared[coord]
                        result['placement'].append(
                            [rank, slot['slot'], ref, *key, *coord, t, shared[coord], delta]
                        )
                        if abs(delta) > plan['gate']['maximum_placement_difference_ms']:
                            intrusive = True
        require(pending is None, 'incomplete pair')
    result['placement_columns'] = [
        'rank',
        'sparse_slot',
        'selective_slot',
        'step',
        'phase',
        'microbatch',
        'invocation',
        'block',
        'boundary',
        'occurrence',
        'clock',
        'sparse_ms',
        'selective_ms',
        'signed_ms',
    ]
    invalid = bool(result['reasons'])
    if intrusive:
        result['reasons'].append('selective CMD or independent placement exceeds its declared gate')
    if noisy:
        result['reasons'].append('control/control noise exceeds budget')
    result['verdict'] = (
        'refused' if invalid else 'inconclusive' if noisy else 'refused' if result['reasons'] else 'admitted'
    )
    if result['verdict'] != 'admitted':
        for run in result['runs']:
            for parent in run.get('parents', []):
                parent['roles'] = None
    return result


def verdict(path, directory):
    try:
        plan, digest = read_plan(path)
        return decide(plan, digest, directory)
    except (ValueError, KeyError, IndexError, TypeError, OSError, ArithmeticError) as e:
        return dict(protocol=PROTOCOL, report_only=True, freeze=False, verdict='refused', reasons=[str(e)])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--directory', type=Path, required=True)
    args = p.parse_args(argv)
    result = verdict(args.plan, args.directory)
    print(json.dumps(result, allow_nan=False))
    return 0 if result['verdict'] == 'admitted' else 1


if __name__ == '__main__':
    raise SystemExit(main())
