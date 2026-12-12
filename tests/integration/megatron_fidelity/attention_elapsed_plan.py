"""Predeclare matched launches, their order, and the veto before starting a replay."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
import re
from pathlib import Path
from uuid import uuid4

from context_operands import protocol, require_owner_release, seal
from target_timing_cases import TASK, get_case, training_arguments

PROTOCOL = 'cp-attention-elapsed-v2'
RULES = Path(__file__).with_name('attention_elapsed_rules.json')
SHORT_PILOT_TASK = Path('/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator/task_memory') / TASK.name
PURPOSES = ('marker-free', 'installed', 'host', 'selective', 'placement')


def require(ok, why):
    if not ok:
        raise ValueError('Attention replay: ' + why)


def rules():
    return json.loads(RULES.read_bytes())


def valid_uid(uid):
    return isinstance(uid, str) and re.fullmatch(r'cmd-[0-9a-f]{12}', uid) is not None


def check_bookkeeping(case, rank, window, rows):
    from target_dense_residuals import cp2_bookkeeping_positions

    if case.diagnostic_bookkeeping != 'cp2_pilot_bookkeeping' or rank not in (0, 3):
        require(not rows, f'{case.name} rank {rank}: missing measured diagnostic bookkeeping witness')
        return
    expected = cp2_bookkeeping_positions(rank)
    for step in window:
        gaps = defaultdict(list)
        for row in rows.get(step, []):
            owner = row['budget_owner']
            position = owner.get('position')
            require(isinstance(position, dict) and type(position.get('ordinal')) is int,
                    'Missing diagnostic bookkeeping position')
            gaps[position.get('after'), position.get('before')].append(row)
        require(gaps.keys() == expected.keys(), 'Missing diagnostic bookkeeping gap inventory')
        for gap, specs in expected.items():
            ordered = sorted(gaps[gap], key=lambda r: r['launch_ns'])
            require(len({r['launch_ns'] for r in ordered}) == len(ordered) == len(specs),
                    'Wrong diagnostic bookkeeping activity count or order')
            for index, (row, (group, activity, ancestry)) in enumerate(zip(ordered, specs)):
                owner = row['budget_owner']
                require(owner['position']['ordinal'] == index and owner.get('group') == group and
                        row['activity'] == activity and owner.get('ancestry') == list(ancestry),
                        'Wrong diagnostic bookkeeping provenance')


def launch_groups(raw, path, case, rank, manifest, qualification_sha256, gate, producer=None):
    from analyze_nsys_launches import breakdown
    from context_budget_analysis import forward_overlap, role_at
    from context_budget_protocol import measured_window

    spec = protocol(case)
    window = measured_window(case)
    wanted = {(s, phase, mb, inv) for s in window for phase in spec.rounds
              for mb in range(case.microbatches) for inv in range(spec.invocations)}
    registration = gate['activities'][str(rank % case.cp)]
    required_roles = {'setup', 'partial.0', 'partial.1', 'correction.0', 'correction.1'}
    require(set(registration) == set(spec.rounds) and all(required_roles <= roles.keys() and
            all(isinstance(sig, list) and sig for sig in roles.values()) for roles in registration.values()),
            'Missing registered device dispatch inventory')
    groups = defaultdict(list)
    invocations = defaultdict(dict)
    origins = set()
    activity_ids, launches = set(), set()
    host_launches, parent_streams = {}, {}
    physical_parents, logical_parents, operations = {}, {}, {}
    issuer_ops = set().union(*case.phases.values(), {'_communicate'})
    attention_issuers = set()
    bookkeeping = defaultdict(list)
    stamped = not case.pilot_steps or case.name != 'dense_te_cp2'
    if not case.pilot_steps:
        require(producer is not None and len(producer) == 4, 'Missing full diagnostic ledger producer')

    def bind_command(physical, step, op):
        require(valid_uid(physical[1]) and operations.setdefault(physical, (step, op)) == (step, op),
                'Invalid or conflicting diagnostic issuer command')

    for line in (gzip.decompress(raw) if Path(path).suffix == '.gz' else raw).splitlines():
        row = json.loads(line)
        require(isinstance(row, dict) and isinstance(row.get('budget_owner'), dict), 'Invalid diagnostic launch owner')
        owner = row['budget_owner']
        if stamped:
            origin = owner.get('producer')
            require(isinstance(origin, dict) and origin.get('case') == case.name and origin.get('manifest') == manifest and
                    origin.get('qualification_sha256') == qualification_sha256 and
                    re.fullmatch('[0-9a-f]{32}', origin.get('run', '')) and
                    re.fullmatch('[0-9a-f]{64}', origin.get('business_sha256', '')), 'Foreign diagnostic ledger producer')
            identity = origin['run'], origin['business_sha256']
            if not case.pilot_steps:
                identity += (origin.get('sqlite_sha256'), origin.get('samples_sha256'))
            require(producer is None or identity == producer, 'Foreign diagnostic ledger producer')
            origins.add(identity)
        require(all(type(row.get(k)) is int and row[k] >= 0 for k in
                    ('launch_ns', 'start_ns', 'end_ns', 'activity_id', 'launch_tid', 'correlation_id', 'stream')) and
                row['launch_ns'] <= row['start_ns'] < row['end_ns'] and row.get('activity') in ('kernel', 'memcpy', 'memset'),
                'Invalid diagnostic launch row')
        activity_id = row['activity'], row['activity_id']
        launch = tuple(row[k] for k in ('activity', 'launch_tid', 'correlation_id', 'launch_ns', 'stream', 'start_ns', 'end_ns'))
        require(activity_id not in activity_ids and launch not in launches, 'Duplicate physical diagnostic activity')
        activity_ids.add(activity_id)
        launches.add(launch)
        tid = row['launch_tid']
        pid = breakdown.derive_global_pid(tid)
        correlation = pid, row['correlation_id']
        issuer = tid, row['launch_ns']
        require(host_launches.setdefault(correlation, issuer) == issuer, 'Conflicting diagnostic host launch correlation')
        require(type(owner.get('rank')) is int and owner['rank'] == rank and
                type(owner.get('step')) is int and owner['step'] in window, 'Foreign ledger rank/window')
        role = owner.get('role')
        step, op, uid = owner['step'], owner.get('op'), owner.get('cmd_uid')
        physical = pid, uid
        if role in ('communication', 'outside_parent', 'step_bookkeeping'):
            require(not {'phase', 'mb', 'invocation', 'block'}.intersection(owner),
                    f'Unexpected attention coordinates in {role} provenance')
        if role == 'step_bookkeeping':
            require(not {'cmd_uid', 'op', 'provenance', 'issuer', 'collective'}.intersection(owner),
                    'Conflicting diagnostic bookkeeping provenance')
            bookkeeping[step].append(row)
            continue
        if role in ('communication', 'outside_parent', 'replay_io'):
            attention_op = op in ('forward_step', 'backward_step')
            if role == 'replay_io':
                require(owner.get('provenance') == 'replay_io', 'Missing diagnostic replay I/O provenance')
            else:
                require(isinstance(op, str) and op in issuer_ops and owner.get('provenance') == op and not (role == 'outside_parent' and attention_op),
                        f'Missing diagnostic {role} provenance')
            if uid is not None:
                require(isinstance(op, str) and op in issuer_ops, 'Invalid diagnostic issuer operation')
                bind_command(physical, step, op)
                if attention_op:
                    attention_issuers.add(physical)
            else:
                # A native finalize marker has no entered CMD. A standalone replay I/O marker
                # can likewise own an activity (including a phase-only all_reduce) without one.
                require(op == 'finalize_model_grads' or (role == 'replay_io' and op is None),
                        'Missing diagnostic issuer command')
            if 'collective' in owner or 'issuer' in owner:
                child = owner.get('collective')
                require(role in ('communication', 'replay_io') and
                        (uid is not None or role == 'replay_io') and 'issuer' in owner and
                        owner['issuer'] == (dict(op=op, cmd_uid=uid) if uid is not None else None) and
                        isinstance(child, dict) and child.get('op') in ('broadcast', 'all_reduce') and
                        valid_uid(child.get('cmd_uid')) and child['cmd_uid'] != uid,
                        'Invalid diagnostic communication issuer or collective')
                bind_command((pid, child['cmd_uid']), step, child['op'])
            continue
        key = tuple(owner.get(k) for k in ('step', 'phase', 'mb', 'invocation'))
        require(type(key[2]) is int and type(key[3]) is int and key in wanted, 'Foreign diagnostic ledger geometry')
        require(role in registration[key[1]] or role in ('before', 'between', 'after'), 'Unregistered device role')
        require(role_at(role, key[3], spec.invocations), 'Misplaced diagnostic gap: ' + role)
        bind_command(physical, step, key[1] + '_step')
        parent = key[:3]
        require(physical_parents.setdefault(parent, physical) == physical and
                logical_parents.setdefault(physical, parent) == parent, 'Conflicting diagnostic parent identity')
        group = groups[key + (role,)]
        group.append(row)
        invocations[key][role] = group
    if stamped:
        require(len(origins) == 1, 'Foreign diagnostic ledger producer')
    require(attention_issuers <= logical_parents.keys(), 'Unknown diagnostic communication parent')
    check_bookkeeping(case, rank, window, bookkeeping)
    require(invocations.keys() == wanted, 'Diagnostic ledger does not cover the registered case geometry')
    for (step, phase, mb, i), roles in invocations.items():
        for name, signature in registration[phase].items():
            group = roles.get(name, [])
            group.sort(key=lambda r: r['launch_ns'])
            require(
                [r['activity'] for r in group] == signature and len({r['stream'] for r in group}) == 1,
                'wrong registered device dispatch inventory: ' + name,
            )
        setup = roles['setup'][0]
        base, tid = setup['stream'], setup['launch_tid']
        require(all(r['launch_tid'] == tid for role in registration[phase] for r in roles[role]),
                'Foreign diagnostic invocation issuer')
        parent = physical_parents[step, phase, mb]
        require(parent_streams.setdefault(parent, base) == base, 'Changed diagnostic parent primary stream')
        for name in ('before', 'between', 'after'):
            gap = roles.get(name, [])
            gap.sort(key=lambda r: r['launch_ns'])
            require(all(r['stream'] == base for r in gap), 'unregistered stream crosses ' + name)
        if phase == 'forward':
            require(base == roles['partial.0'][0]['stream'] and all(r['stream'] == base for r in roles.get('finish', [])),
                    'unexpected forward setup or finish stream')
            check = forward_overlap(roles, i, [], True)
            require(
                check['verdict'] == 'serial-in-issue-order', 'diagnostic does not establish serial forward roles'
            )
        else:
            require(
                all(r['stream'] == base for group in roles.values() for r in group), 'unexpected backward stream'
            )
            order = ('setup', 'partial.0', 'correction.0', 'partial.1', 'correction.1')
            require(all(roles[a][-1]['launch_ns'] < roles[b][0]['launch_ns'] for a, b in zip(order, order[1:])),
                    'unexpected backward issue order')
        first = roles['setup'][0]['launch_ns']
        last = max(r['launch_ns'] for name in registration[phase] for r in roles[name])
        require(all(r['launch_ns'] < first for name in ('before', 'between') for r in roles.get(name, [])) and
                all(r['launch_ns'] > last for r in roles.get('after', [])), 'Misordered diagnostic gap')
        if i:
            previous = invocations[step, phase, mb, i-1]
            previous_launch = max(r['launch_ns'] for name in registration[phase] for r in previous[name])
            require(previous_launch < min((r['launch_ns'] for r in roles.get('between', [])), default=first),
                    'Misordered adjacent diagnostic invocations')
    return groups


def diagnostic_release(case, gate):
    from context_budget_diagnostic import PROTOCOL as DIAGNOSTIC
    from context_operands import admit
    from context_budget_protocol import measured_window
    from probe_target_model_constructors import check_qualified_attention
    base = get_case(case.name)
    window = base.operand_window(gate['pilot_steps'])
    require(window.steps == 2 and case in (base, window), 'Unregistered observer pilot window')
    ranks = gate['pilot_ranks']
    require(ranks and len(set(ranks)) == len(ranks) and all(type(r) is int and r in range(case.world) for r in ranks)
            and {r % case.cp for r in ranks} == set(range(case.cp))
            and set(gate['pilot_ledgers']) == set(map(str, ranks)), 'Invalid diagnostic rank coverage')
    path = TASK / f'{case.prefix}_attention_diagnostic_pilot2_release.json'
    require(path.is_file(), 'Missing independent diagnostic release')
    raw = path.read_bytes()
    release = json.loads(raw)
    require(sha256(raw).hexdigest() == gate.get('diagnostic_release_sha256') and
            release.get('freeze_released') is True and release.get('case') == case.name and
            release.get('world') == case.world and release.get('ranks') == ranks and
            release.get('pilot_steps') == window.steps and release.get('measured') == list(measured_window(window)) and
            release.get('ledgers') == gate['pilot_ledgers'] and release.get('attention_setting') == gate['attention_setting'] and
            release.get('layout') == gate['layout'] and gate['layout'].get('backend') and
            gate['layout'].get('format') in ('sbhd', 'bshd') and release.get('CUDA_DEVICE_MAX_CONNECTIONS') == gate['connections'] == '1',
            'Unbound diagnostic release, backend or layout')
    files = window.evidence(TASK)
    cert, business = (files[k].read_bytes() for k in ('qualification', 'native_business'))
    qualified, native = map(json.loads, (cert, business))
    checksum = sha256(cert).hexdigest()
    manifest, _ = admit(window, native, qualified, sha256(business).hexdigest(), 'all')
    require_owner_release(window, json.loads(files['qualification_submission'].read_bytes()), 'all',
                          native_business_sha=sha256(business).hexdigest())
    check_qualified_attention(window, native, qualified)
    require(checksum == release.get('qualification_sha256') and seal(manifest) == release.get('manifest'),
            'Diagnostic operands differ from released qualification')
    runs = set()
    for rank in ranks:
        require(qualified['attention_settings'][rank] == gate['attention_setting'], 'Wrong diagnostic attention readbacks')
        ledger, digest = gate['pilot_ledgers'][str(rank)]
        # The separate diagnostic child's runtime observations must agree with the gate.
        report, expected = release['business'][str(rank)]
        data = (TASK / report).read_bytes()
        b = json.loads(data)
        d = b.get('budget_diagnostic', {})
        require(sha256(data).hexdigest() == expected and b.get('passed') is True and b.get('execution_completed') is True
                and not b.get('synthetic_fixture') and b.get('case') == case.name and b.get('rank') == rank
                and b.get('pilot_steps') == window.steps and b.get('recorded_steps') == window.steps
                and b.get('timing_mode') == 'nvtx' and b.get('warmup_steps') == 1
                and b.get('attention_setting') == gate['attention_setting'] and d.get('layout') == gate['layout']
                and d.get('manifest') == seal(manifest) and d.get('qualification_sha256') == checksum
                and d.get('protocol') == DIAGNOSTIC and re.fullmatch('[0-9a-f]{32}', d.get('run', ''))
                and d['run'] not in runs and d.get('CUDA_DEVICE_MAX_CONNECTIONS') == '1', 'Foreign diagnostic child')
        runs.add(d['run'])
        data = (TASK / ledger).read_bytes()
        require(sha256(data).hexdigest() == digest, 'Changed diagnostic ledger')
        launch_groups(data, ledger, window, rank, release['manifest'], checksum, gate, (d['run'], expected))


def observer_rules(case):
    require(case.context_operands, f'{case.name}: attention observer requires a registered CP operand protocol')
    missing = (f'{case.name}: missing case-bound attention observer evidence: resolved TE '
               'backend, layout, connection setting and rank-specific diagnostic launch ledgers')
    legacy = case.name == 'dense_te_cp2'
    path = RULES if legacy else RULES.with_name(f'attention_elapsed_rules_{case.name}.json')
    require(path.is_file(), missing)
    gate = rules() if legacy else json.loads(path.read_bytes())
    require(gate.get('case') == case.name and gate.get('strategy') == case.context_operands, missing)
    if not legacy or 'attention_setting' in gate:
        from probe_target_model_constructors import check_attention
        setting = gate.get('attention_setting')
        check_attention(case, setting, modules=not legacy or isinstance(setting, dict) and 'modules' in setting)
    if not legacy:
        diagnostic_release(case, gate)
    return gate


def sparse_boundary(position, phase, inv, block, name):
    """One dispatch pair (or a single copy release) per invocation, including memory use.

    Rotate backward posts and ready releases across invocations. No other CUDA markers
    run in that repeat, apart from the ordinary CMD and qualified operand events.
    """
    if name in ('parent.entry', 'parent.exit'):
        return True
    if inv is None:
        return False
    if position == 'first-use':
        if phase == 'forward':
            return block == 1 and name in ('partial.only.issue', 'partial.only.return')
        return block == inv % 2 and name in ('correction.first.issue', 'correction.first.return')
    if position == 'readiness':
        # The last backward round has one drain, unlike round zero.
        return block == (phase == 'backward') and name == 'drain.entry'
    if position in ('post', 'dependency'):
        turn = inv % 2 if phase == 'backward' else 0  # the two rounds of the registered pair
        return block == turn and (
            name in ('post.issue', 'post.return') if position == 'post' else name == 'copy.ready'
        )
    if position == 'join':
        return name in ('join.issue', 'join.return')
    role, turn = position.split('.')
    if block != int(turn):
        return False
    # The fused dispatch also encloses the first actual KV use; the first dKV
    # dispatch is retained in the simultaneous run. Corrections independently time completion.
    return name in (
        ('partial.only.issue', 'partial.only.return', 'partial.first.issue', 'partial.first.return')
        if role == 'partial'
        else ('correction.last.issue', 'correction.last.return')
    )


def schedule(ranks, gate):
    for rank in ranks:
        # Bookend the rank with noise controls. Place the independent repeats between
        # equal numbers of selective launches, so a common drift has both signs.
        controls = []
        attribution = []
        selective = []
        placement = []
        pair = 0
        for _ in range(gate['control_pairs']):
            controls.append([(rank, pair, 'marker-free', None)] * 2)
            pair += 1
        for variant, count in gate['pairs_each_order'].items():
            for _ in range(count):
                for order in ((variant, 'marker-free'), ('marker-free', variant)):
                    (selective if variant == 'selective' else attribution).append(
                        [(rank, pair, v, None) for v in order]
                    )
                    pair += 1
        for position in gate['placements']:
            placement.append([(rank, pair, 'placement', position)])
            pair += 1
        cut = len(selective) // 2
        for ordered in controls[:1] + attribution + selective[:cut] + placement + selective[cut:] + controls[1:]:
            yield from ordered


def pilot_ledgers(gate, task):
    return {r: [str(task / path), digest] for r, (path, digest) in gate['pilot_ledgers'].items()}


def full_inputs(case, raw, manifest, qualification):
    from context_budget import replay_identity
    from context_budget_protocol import measured_window
    from target_dense_timing_matrix import sha256 as file_digest

    budget = json.loads(raw)
    require(budget.get('case') == case.name and budget.get('manifest') == manifest and
            budget.get('qualification_sha256') == qualification and budget.get('synthetic_fixture') is False,
            'foreign diagnostic operands')
    inputs = budget['inputs']
    require(all(type(item.get('rank')) is int for item in inputs) and
            sorted(item['rank'] for item in inputs) == list(range(case.world)), 'incomplete or duplicate diagnostic rank')
    ledgers, producers = {}, {}
    for item in inputs:
        rank = str(item['rank'])
        run, business = item.get('run'), item.get('business_sha256')
        require(isinstance(run, str) and re.fullmatch('[0-9a-f]{32}', run) and isinstance(business, str) and
                re.fullmatch('[0-9a-f]{64}', business), 'missing full diagnostic producer')
        data = Path(item['business']).read_bytes()
        report = json.loads(data)
        diag = replay_identity(report, case)
        require(item.get('kind') == diag['protocol'] and not report.get('synthetic_fixture') and
                sha256(data).hexdigest() == business and diag['run'] == run and
                type(report.get('rank')) is int and report['rank'] == item['rank'] and
                report['case'] == case.name and diag['qualification_sha256'] == qualification and
                diag['manifest'] == manifest, 'foreign full diagnostic producer')
        capture = dict(run=run, sqlite_sha256=item.get('sqlite_sha256'))
        samples = [s for s in budget.get('samples', []) if s['rank'] == item['rank']]
        require(re.fullmatch('[0-9a-f]{64}', capture['sqlite_sha256'] or '') and
                [s['step'] for s in samples] == list(measured_window(case)) and
                all(type(s['rank']) is int and type(s['step']) is int and s.get('lane_capture') == capture for s in samples) and
                item.get('samples_sha256') == seal(samples), 'foreign full diagnostic capture or sample seal')
        if 'sqlite' in item:
            require(file_digest(item['sqlite']) == capture['sqlite_sha256'], 'full diagnostic SQLite changed')
        ledgers[rank] = [item['ledger'], item['ledger_sha256']]
        producers[rank] = [run, business, capture['sqlite_sha256'], item['samples_sha256']]
    require(len({v[0] for v in producers.values()}) == case.world, 'duplicate full diagnostic run')
    return ledgers, producers


def ledger_bindings(plan, case, registration):
    require(plan['gate'] == registration, 'plan gate differs from registered rules')
    cert = case.evidence()['qualification'].read_bytes()
    require(plan['qualification_sha256'] == sha256(cert).hexdigest() and
            plan['manifest'] == seal(json.loads(cert)['context_manifest']), 'foreign diagnostic operands')
    if case.pilot_steps:
        require(plan['ledgers'] == pilot_ledgers(registration, TASK) or
                case.name == 'dense_te_cp2' and plan['ledgers'] == pilot_ledgers(registration, SHORT_PILOT_TASK),
                'foreign pilot ledger')
        return {}
    ref = plan.get('diagnostic_receipt')
    require(isinstance(ref, list) and len(ref) == 2, 'missing full diagnostic receipt')
    raw = Path(ref[0]).read_bytes()
    require(sha256(raw).hexdigest() == ref[1], 'full diagnostic receipt changed')
    ledgers, producers = full_inputs(case, raw, plan['manifest'], plan['qualification_sha256'])
    require(ledgers == plan['ledgers'] and producers == plan.get('producers'), 'foreign full diagnostic ledger or producer')
    return producers


def bound_groups(plan, case, rank, producers):
    path, digest = plan['ledgers'][str(rank)]
    raw = Path(path).read_bytes()
    require(sha256(raw).hexdigest() == digest, f'rank {rank} diagnostic ledger changed')
    producer = tuple(producers[str(rank)]) if producers else None
    return launch_groups(raw, path, case, rank, plan['manifest'], plan['qualification_sha256'], plan['gate'], producer)


def create_plan(window, ledger_receipt=None, case_name="dense_te_cp2"):
    from context_budget_protocol import measured_window

    gate = observer_rules(get_case(case_name))
    pilot = window == 'pilot'
    case = get_case(gate['case']).operand_window(gate['pilot_steps'] if pilot else None)
    ranks = gate['pilot_ranks'] if pilot else list(range(case.world))
    cert = case.evidence()['qualification'].read_bytes()
    manifest = json.loads(cert)['context_manifest']
    provenance = {}
    producers = {}
    if pilot:
        ledgers = pilot_ledgers(gate, TASK)
    else:
        require(ledger_receipt is not None, 'full window needs the qualified full-rank diagnostic ledger receipt')
        raw = ledger_receipt.read_bytes()
        ledgers, producers = full_inputs(case, raw, seal(manifest), sha256(cert).hexdigest())
        provenance = dict(diagnostic_receipt=[str(ledger_receipt.resolve()), sha256(raw).hexdigest()], producers=producers)
    plan = dict(
        protocol=PROTOCOL,
        case=case.name,
        pilot_steps=case.pilot_steps,
        ranks=ranks,
        measured=list(measured_window(case)),
        phases=list(protocol(case).rounds),
        microbatches=case.microbatches,
        manifest=seal(manifest),
        qualification_sha256=sha256(cert).hexdigest(),
        arguments=training_arguments(case, None),
        **provenance,
        ledgers=ledgers,
        gate=gate,
        launches=[
            dict(rank=r, pair=p, purpose=v, position=s, slot=uuid4().hex) for r, p, v, s in schedule(ranks, gate)
        ],
    )
    if not pilot or case.name == 'dense_te_cp2':  # observer_rules already validated nonlegacy pilot ledgers
        for rank in ranks:
            bound_groups(plan, case, rank, producers)
    return plan


def read_plan(path):
    from context_budget_protocol import measured_window
    import re

    raw = path.read_bytes()
    plan = json.loads(raw)
    gate = plan['gate']
    base = get_case(plan['case'])
    registration = observer_rules(base)
    case = base.operand_window(plan['pilot_steps'])
    require(
        plan['protocol'] == PROTOCOL
        and case.context_operands == registration['strategy'],
        'unregistered case or plan version',
    )
    require(plan['pilot_steps'] in (None, registration['pilot_steps']), 'unregistered window')
    ranks = registration['pilot_ranks'] if case.pilot_steps else list(range(case.world))
    require(
        plan['ranks'] == ranks
        and plan['phases'] == list(protocol(case).rounds)
        and plan['measured'] == list(measured_window(case))
        and plan['microbatches'] == case.microbatches,
        'plan coverage differs from registered case',
    )
    require(set(plan['ledgers']) == {str(r) for r in ranks}, 'wrong diagnostic ledger ranks')
    producers = ledger_bindings(plan, case, registration)
    if not case.pilot_steps or case.name == 'dense_te_cp2':
        for rank in ranks:
            bound_groups(plan, case, rank, producers)
    require(plan['arguments'] == training_arguments(case, None), 'plan configuration differs')
    want = list(schedule(ranks, gate))
    launches = plan['launches']
    require(
        [(r['rank'], r['pair'], r['purpose'], r['position']) for r in launches] == want,
        'missing or non-counterbalanced launch order',
    )
    slots = [r['slot'] for r in launches]
    require(
        len(set(slots)) == len(slots) and all(re.fullmatch('[0-9a-f]{32}', s) for s in slots),
        'duplicate or invalid launch identity',
    )
    return plan, sha256(raw).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', type=Path)
    p.add_argument('--case', default='dense_te_cp2')
    p.add_argument('--window', choices=['pilot', 'full'], required=True)
    p.add_argument('--ledger-receipt', type=Path)
    a = p.parse_args()
    plan = create_plan(a.window, a.ledger_receipt, a.case)
    with a.path.open('x') as f:
        json.dump(plan, f, indent=2)
        f.write('\n')
    print(read_plan(a.path)[1], len(plan['launches']), 'launches')


if __name__ == '__main__':
    main()
