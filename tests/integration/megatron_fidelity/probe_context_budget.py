"""CPU end-to-end gate: run the diagnostic hooks against two stream clocks, export CUPTI-like SQL and freeze prices."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
import math
import re
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
from statistics import median

from context_budget import (ForwardLanes, PROTOCOL, bound_budget, cell_key, compare_held, digest, freeze, get_case,
                            source_snapshot)
from context_budget_protocol import budget_windows, measured_window
from context_budget_diagnostic import causal_pair
from context_operand_runtime import CopyCompletion, OrderedWork


class Profile:
    """An independent launch ledger. Device clocks never consult NVTX or host completion."""
    def __init__(self, rank):
        self.rank = rank; self.host = 0; self.tid = 1; self.stream_id = 17
        self.clocks = {17: 10**10, 23: 10**10}
        self.ranges, self.launches, self.expected = [], [], {}
        self.activities = defaultdict(list)
        self.nvtx = self

    def tick(self):
        self.host += 1
        return self.host

    @contextmanager
    def range(self, text):
        t = self.tick(); tid = self.tid
        try:
            yield
        finally:
            self.ranges.append((t, self.tick(), tid, text))

    @contextmanager
    def stream(self, which):
        previous = self.stream_id; self.stream_id = which
        try:
            yield
        finally:
            self.stream_id = previous

    def launch(self, expected, units=1, activity='KERNEL', block=None):
        stream = self.stream_id; start = self.clocks[stream]; end = start + self.unit*units
        corr = len(self.launches)+1
        self.launches.append((self.tick(), self.tid, corr))
        self.activities[activity].append((start, end, stream, 0, corr))
        self.clocks[stream] = end
        self.expected[corr] = (expected, self.step, self.phase, self.mb, self.inv, block)

    def db(self, path):
        with sqlite3.connect(path) as conn:
            conn.execute('CREATE TABLE TARGET_INFO_GPU (name, computeMajor, computeMinor)')
            conn.execute("INSERT INTO TARGET_INFO_GPU VALUES ('CPU stream fixture',0,0)")
            conn.execute('CREATE TABLE TARGET_INFO_SYSTEM_ENV (name,value)')
            conn.executemany('INSERT INTO TARGET_INFO_SYSTEM_ENV VALUES (?,?)', [(k, 'fixture') for k in ('NvDriverVersion','CudaDriverVersion')])
            for name, cols, rows in [('NVTX_EVENTS', 'start,end,globalTid,text', self.ranges),
                    ('CUPTI_ACTIVITY_KIND_RUNTIME', 'start,globalTid,correlationId', self.launches),
                    *(('CUPTI_ACTIVITY_KIND_'+k, 'start,end,streamId,globalPid,correlationId', v) for k, v in self.activities.items())]:
                conn.execute(f'CREATE TABLE {name} ({cols})')
                conn.executemany(f'INSERT INTO {name} VALUES ({",".join("?" for _ in cols.split(","))})', rows)


def fake_pair(p, cp):
    def post(block):
        with p.range('scaling_replay_io|rank='+str(p.rank)):
            p.launch('replay_io', 2, 'KERNEL' if block == 0 else 'MEMCPY', block)
        ep = dict(step=p.step, microbatch=p.mb, invocation=p.inv, **{'pass': p.phase, 'round': block})
        shared = CopyCompletion('cpu', None, ep)
        return [OrderedWork(SimpleNamespace(wait=lambda: True), shared) for _ in range(2)]

    def wait(works):
        for work in works:
            assert work.wait()

    class Pair:
        @staticmethod
        def forward():
            if not cp.active:
                return 'evaluation'
            p.launch('setup'); flash_attn_streams = [17, 23]
            for i in range(3):
                if i < 2:
                    with p.stream(flash_attn_streams[i % 2]):
                        if i == 0:
                            works = te.flash_attn_p2p_communicate(i); copied = p.clocks[17]
                        else:
                            wait(works); p.clocks[23] = max(copied, p.clocks[23])
                            if p.serial: p.clocks[23] = max(p.clocks.values())
                        p.launch(f'partial.{i}', 3 if i == 0 else 6, block=i)
                        if i == 1:
                            if p.serial: p.clocks[17] = p.clocks[23]
                            # Same host range, other device stream: role follows stream, not slot label.
                            with Profile.stream(p, 17): p.launch('correction.0', 1, block=0)
                if i:
                    if i == 2:
                        p.clocks[23] = max(p.clocks.values())
                    with p.stream(flash_attn_streams[(i-1) % 2]):
                        p.launch(f'correction.{i-1}', i, block=i-1)
            p.clocks[17] = max(p.clocks.values()); p.launch('finish')

        @staticmethod
        def backward():
            p.launch('setup'); works = []
            for i in range(2):
                wait(works)  # same round-0 completion again at top of round 1
                works = te.flash_attn_p2p_communicate(i)
                p.launch(f'partial.{i}', 3, block=i); p.launch(f'partial.{i}', 1, 'MEMSET', i)  # dQ
                wait(works); p.launch(f'correction.{i}', 2, block=i)  # dKV
    te = SimpleNamespace(AttnFuncWithCPAndKVP2P=Pair, flash_attn_p2p_communicate=post)
    return te


def attention_parent(p, cp, cap, te, phase, mb, invocations, alternate_serial):
    p.phase = cp.parent.phase = phase; p.mb = cp.microbatch = mb
    uid = f'r{p.rank}-{p.step}-{phase}-{mb}'
    cap.active_command.name_cmd = phase + '_step'; cap.active_command.cmd_uid = uid
    cmd = f'cmd_trace|rank={p.rank}|op={phase}_step|state=steady|stage={p.rank//2}|batch={mb}|iter={p.step}|cmd_uid={uid}'
    with p.range(cmd), p.range(cmd+'|phase=compute'):
        # In backward only the existing autograd launch-thread CMD identifies the parent.
        if phase == 'backward': p.tid = 2
        with p.range(cmd+'|autograd_node=test'), p.range(cmd+'|phase=compute|autograd_node=test'):
            p.inv = 0; p.clocks[23] = p.clocks[17]; p.launch('before', 3)
            with p.stream(23): p.launch('before', 2)
            for inv in range(invocations):
                p.inv = cp.parent.next_index = inv
                p.serial = alternate_serial and inv % 2 == 1
                if inv: p.launch('between', 2)
                getattr(te.AttnFuncWithCPAndKVP2P, phase)()
            p.launch('after', 4)
        p.tid = 1


def fixture(directory, rank, case):
    p = Profile(rank); cp = SimpleNamespace(rank=rank, active=True, parent=SimpleNamespace())
    window = measured_window(case)
    training, held = budget_windows(case) if case.pilot_steps is None else ([], [])
    cap = SimpleNamespace(warmup_steps=window.start, active_command=SimpleNamespace())
    te = fake_pair(p, cp); run = f'{rank+1:032x}'
    with causal_pair(te, cp, cap, p, CopyCompletion, run):
        for step in range(case.steps):
            p.step = cp.ordinal = step
            p.unit = (100 + rank*10)*1000
            if step in training: p.unit += int((step-median(training))*1000)
            if step in held: p.unit += int((step-median(held))*100)
            with p.range(f'dense_native_sample|rank={rank}|sample={step}'):
                if step not in window:
                    continue
                for phase in ('forward', 'backward'):
                    for mb in range(4):
                        attention_parent(p, cp, cap, te, phase, mb, 16, case.pilot_steps is not None)
        # The same TE function can run after the last training parent during evaluation.
        cp.active = False; cap.active_command = None; size = len(p.ranges)
        assert te.AttnFuncWithCPAndKVP2P.forward() == 'evaluation' and len(p.ranges) == size
    db = directory / f'rank{rank}.sqlite'; p.db(db)
    business = directory / f'rank{rank}.json'
    business.write_text(json.dumps(dict(case=case.name, rank=rank, torch='CPU fixture', timing_mode='nvtx', recorded_steps=case.steps, warmup_steps=window.start, pilot_steps=case.pilot_steps,
        execution_completed=True, passed=True, synthetic_fixture=True, budget_diagnostic=dict(protocol=PROTOCOL, run=run,
        manifest='1'*64, qualification_sha256='2'*64, CUDA_DEVICE_MAX_CONNECTIONS='1', sources=source_snapshot(case)[1]))))
    if case.pilot_steps is None:
        from target_dense_fake_work import comparison_fields
        initial, per_step = comparison_fields(case)
        business.with_suffix('.strict.json').write_text(json.dumps(dict(case=case.name, rank=rank, recorded_state_steps=case.steps,
            qualification_sha256='2'*64, context_manifest_sha256='1'*64, passed=True, execution_completed=True,
            synthetic_fixture=True, comparison=dict(exact=True, initial_fields_equal=dict.fromkeys(initial, True),
                steps=[dict(ordinal=i, exact=True, fields_equal=dict.fromkeys(per_step, True)) for i in range(case.steps)]))))
    return (business, db), p.expected


def refused(fn, message):
    try:
        fn()
    except ValueError as error:
        assert message in str(error), error
        return str(error)
    raise AssertionError(f'expected rejection: {message}')


def placement():
    """A pair of ranks with two invocations; exercise the production graph and max-predecessor clock."""
    from src.core.context_attention import AttentionGraph, p2p_attention
    def run(phase, extra):
        members = {r: SimpleNamespace(cmd_uid=str(r), attention_phase=phase) for r in range(2)}
        def cost(r, role):
            return (2. if role == 'before' else .25) + extra.get((phase, r, role), 0.)
        graph = AttentionGraph(phase, members, cost)
        def edge(i, block, r):
            return SimpleNamespace(identity=f'{phase}/inv{i}/round{block}/{r}', request=lambda _: None,
                send=SimpleNamespace(rank=r, name='send'), recv=SimpleNamespace(rank=1-r, name='recv'))
        p2p_attention(graph, phase, {i: {b: [edge(i, b, r) for r in members]
            for b in range(1 if phase == 'forward' else 2)} for i in range(2)})
        graph.arrivals = dict.fromkeys(members, 0.); graph.schedule(lambda _: .5, None)
        return graph.nodes
    result = {}
    for role in ('between', 'after', 'correction.1'):
        extra = {('backward', 1, role): 1.}
        if role != 'correction.1': extra['backward', 1, 'before'] = -1.
        assert run('forward', {}) == run('forward', extra)
        base, alt = run('backward', {}), run('backward', extra)
        changed = {k for k in base if base[k]['duration_ms'] != alt[k]['duration_ms']}
        assert changed == {k for k, n in base.items() if ('backward', n['rank'], n.get('budget_role')) in extra}
        reached = set(changed); shifted = set()
        for k, node in alt.items():
            pred = node['predecessors']
            if any(p in reached for p in pred): reached.add(k)
            if base[k]['finish_ms'] != node['finish_ms']: shifted.add(k)
            # Starting at the original arrivals, the observed shift is exactly the critical predecessor shift.
            edge_shift = max((alt[j]['finish_ms'] for j in pred), default=0.) - max((base[j]['finish_ms'] for j in pred), default=0.)
            assert node['ready_ms'] - base[k]['ready_ms'] == edge_shift
        assert shifted <= reached and shifted & changed
        first_post = 'backward/r1/inv0/block0/send/post'
        assert alt[first_post]['ready_ms'] - base[first_post]['ready_ms'] == (-1 if role != 'correction.1' else 0)
        gap = 'backward/r1/inv1/gap/non_attention'
        assert alt[gap]['duration_ms'] - base[gap]['duration_ms'] == int(role == 'between')
        assert alt['backward/r1/tail/non_attention']['duration_ms'] - base['backward/r1/tail/non_attention']['duration_ms'] == int(role == 'after')
        result[role] = dict(duration_changes=sorted(changed), shifted_finishes=len(shifted), unaffected=len(alt)-len(shifted))
    return result


def simulated_window(case, directory, structural, binding, bound):
    """Make a marked fixture of the 15-step low-intrusion capture shape. Use no native durations as prices."""
    from analyze_target_dense_q6 import capture_samples, Inputs, simulate_sample
    from target_dense_timing_matrix import expected_counts
    from src.core.megatron_trace import parse_megatron_cmd
    ranks, reports = {}, {}
    window = measured_window(case)
    for rank in range(case.world):
        report = json.loads((structural / f'rank{rank}.json').read_bytes())
        lines = (structural / f'rank{rank}.txt').read_text().splitlines()
        step = report['samples'][-1]; rows = []
        for i in window:
            sample = deepcopy(step); sample.update(ordinal=i, measured=True)
            mapping = {}
            for line in lines:
                name, fields = parse_megatron_cmd(line.split(':', 2)[2], rank)
                width = 1 if name in ('optimizer_step', 'dp_allreduce') else case.microbatches
                new = re.sub(r'\bbatch_id=(\d+)', lambda m: f'batch_id={int(m[1])+(i-window.start)*width}', line, count=1)
                new = new.replace('cmd_uid=', f'cmd_uid=s{i}_', 1)
                mapping[line] = new; rows.append(new)
            for command in sample['commands']: command['trace'] = mapping[command['trace']]
            report['samples'][i] = sample
        sub = directory/f'window-rank{rank}'; sub.mkdir(); txt = sub/f'rank{rank}.txt'
        txt.write_text('\n'.join(rows)+'\n')
        report.update(synthetic_fixture=True, passed=True, trace_sha256=digest(txt), recorded_steps=case.steps, warmup_steps=window.start,
            qualification_sha256=binding['qualification_sha256'], pipeline_receives=expected_counts(rank, 'on', case)['pipeline_receives'],
            reductions=[dict(ordinal=i, collectives=[dict(local_input_exact=True, output_exact=True)]) for i in range(case.steps)])
        reports[rank] = sub/'business.json'; reports[rank].write_text(json.dumps(report))
        _, grouped = capture_samples(Inputs(sub), 'business.json', txt.name, rank, 'on', case, allow_fixture=True)
        ranks[rank] = grouped[window[-1]]
    run = simulate_sample('event_on', 0, window[-1], ranks, None, directory/'simulation', python=sys.executable,
                          case=case, context_mode="budget_diagnostic", context_reports=reports, attention_budget=binding)
    attn = json.loads(Path(run['simulation']).read_bytes())['attention']
    prices = bound.cells
    assert attn['budget_ref'] == binding and attn['budget_cells'] == prices and attn['no_pending_work']
    assert attn['lane_regime'] == bound.lane_regime
    checked = Counter()
    for node in attn['nodes']:
        if role := node.get('budget_role'):
            k = cell_key(*divmod(node['rank'], 2), node['phase'], role)
            assert math.isclose(node['duration_ms'], prices[k], abs_tol=1e-12)
            checked[k] += 1
    assert checked.keys() == prices.keys() and len(attn['transfers']) == 768
    return dict(priced_nodes=sum(checked.values()), keys=len(checked), transfers=len(attn['transfers']),
                fixture_only_step_ms=run['predicted_ms'], simulation=run['simulation'])


def drift_controls(case, directory, load, prices):
    gated, hashes = source_snapshot(case)
    reported = {k for k in hashes if Path(k).name in {'simu_engine.py', 'context_budget_analysis.py', 'analyze_target_dense_q6.py', 'context_budget_diagnostic.py'}}
    assert len(reported) == 4
    changed, rejected = {}, {}
    for i, key in enumerate(sorted(gated | reported)):
        copy = directory/f'source-{i}-{Path(key).name}'
        copy.write_bytes(Path(key).read_bytes() + b' ')
        # Overlay just this source read with its scratch copy; preserve all recorded identities and input checks.
        with patch('context_budget.digest', lambda path: digest(copy if str(path) == key else path)):
            if key in gated:
                rejected[key] = refused(load, key)
            else:
                bound = load()
                assert prices == bound.cells and bound.source_drift['freeze_to_current'] == dict(refrozen=[], unobserved=[key])
                changed[key] = bound.source_drift['freeze_to_current']
    return dict(reported=changed, gated=rejected, **load().source_drift)


def misplacement_controls(case, parent):
    # Give the observed parent enough prefix to move either side of the limit while keeping total work fixed.
    p = deepcopy(parent); prefix = p['active_ms']/8
    p['active_ms'] += prefix
    next(r for r in p['roles'] if r['role'] == 'before')['active_ms'] += prefix
    for w in p['waits']:
        w['copy_ready_ms'] += prefix; w['local_ready_ms'] += prefix
        for key in ('positions', 'compute_positions'):
            w[key] = {name: v+prefix for name, v in w[key].items()}
    original = {r['role']: r['active_ms'] for r in p['roles']}
    base = compare_held(case, p, original, forward_lanes=ForwardLanes.INDEPENDENT); assert base['passed']
    controls = {}
    for label, multiplier in [('below', .8), ('above', 1.2)]:
        delta = multiplier * base['tolerance_ms']; misplaced = original.copy()
        misplaced['before'] -= delta; misplaced['after'] += delta
        check = compare_held(case, p, misplaced, forward_lanes=ForwardLanes.INDEPENDENT); first = check['waits'][0]
        assert check['passed'] == (label == 'below') and abs(check['compute_error_ms']) < 1e-9
        for field in ('readiness_error_ms', 'graph_readiness_error_ms'):
            assert math.isclose(first[field], -delta, abs_tol=1e-12)
        controls[label] = dict(accepted=check['passed'], parent_active_ms=p['active_ms'], tolerance_ms=check['tolerance_ms'],
            compute_error_ms=check['compute_error_ms'], signed_ready_error_ms=first['readiness_error_ms'],
            signed_graph_error_ms=first['graph_readiness_error_ms'], error_fraction=delta/p['active_ms'])
    return controls


def pilot_controls(case, directory, budget, profiles):
    from context_budget_protocol import validate_replay_mode
    pilot = case.operand_window(2); wd = directory/'pilot'; wd.mkdir()
    window = measured_window(pilot); validate_replay_mode(pilot, 'nvtx', window.start, True)
    failures = {}
    for mode in (None, 'off', 'on', 'on_nvtx'):
        failures[str(mode)] = refused(lambda: validate_replay_mode(pilot, mode, window.start, True), 'nvtx replay')
    for mode in ('off', 'on', 'nvtx', 'on_nvtx'):
        failures['unflagged_'+mode] = refused(lambda: validate_replay_mode(pilot, mode, window.start, False), 'strict replay only')
    # Exercise the operand constructor as well as the CLI policy. No CUDA or wire payload is needed to open a manifest.
    from context_operand_runtime import ContextOperands
    from context_operands import binding, protocol, seal
    recorded = dict(case=pilot.name, pilot_steps=pilot.steps, total_rank_steps=pilot.steps*pilot.world,
        execution_completed=True, source_hashes_unchanged=True, qualified_native_operands=True,
        context_registration=protocol(pilot).registration, context_source_sha256=source_snapshot(pilot)[1],
        ranks=[dict(rank=r, report_sha256='a'*64, steps=[dict(ordinal=i, context_sha256='b'*64)
              for i in range(pilot.steps)]) for r in range(pilot.world)])
    manifest, _ = binding(pilot, recorded, seal(recorded), 0)
    qualified = dict(case=pilot.name, pilot_steps=pilot.steps, execution_completed=True, passed=True,
                     native_business_sha256=seal(recorded), context_manifest=manifest)
    args = (pilot, wd, recorded, qualified, seal(recorded), 0, dict(case=pilot.name, logical_rank=0, steps=[{}, {}]))
    capture = SimpleNamespace(timing_mode='nvtx', warmup_steps=window.start)
    from target_dense_timing_matrix import TARGET
    with patch.object(sys, 'path', [str(TARGET), *sys.path]):
        cp = ContextOperands.replay(*args, timed=True, diagnostic_capture=capture, device='cpu')
    assert cp.mode == 'timed' and cp.manifest == manifest
    failures['runtime_unflagged'] = refused(lambda: ContextOperands.replay(*args, timed=True), 'strict replay only')
    for mode in ('off', 'on', 'on_nvtx'):
        capture.timing_mode = mode
        failures['runtime_'+mode] = refused(lambda: ContextOperands.replay(*args, timed=True, diagnostic_capture=capture), 'nvtx replay')
    pair, _ = fixture(wd, 0, pilot)
    command = [sys.executable, '-B', str(Path(__file__).with_name('context_budget.py')), '--case', case.name,
               '--report-only', '--profile', *map(str, pair)]
    summary = json.loads(subprocess.check_output(command, text=True))
    assert set(wd.iterdir()) == set(pair) and summary['pilot_steps'] == pilot.steps and summary['CUDA_DEVICE_MAX_CONNECTIONS'] == '1'
    sample, = summary['samples']; assert sample['step'] == window.start and sample['exclusions']['replay_io']['count'] > 0
    for p in sample['parents']:
        assert p['count'] == sum(r['count'] for r in p['roles']) and p['gpu_activity_ms'] >= p['active_ms']
        assert p['count'] == sum(r['count'] for r in p['role_totals'].values())
        assert math.isclose(p['gpu_activity_ms'], sum(r['gpu_activity_ms'] for r in p['role_totals'].values()))
        if p['phase'] == 'forward':
            for r in p['forward_overlap']:
                expected_fraction = float(r['invocation'] % 2 == 0)
                assert r['fraction_of_shorter'] == expected_fraction
                assert r['overlap_ms'] == expected_fraction * min(r['lane0_active_ms'], r['lane1_active_ms'])
    dist, = summary['forward_overlap'].values(); assert (dist['min'], dist['median'], dist['max']) == (0., .5, 1.)
    assert dist['verdict'] == 'refused'
    failures['freeze'] = refused(lambda: freeze(case, [pair], wd/'invalid-budget.json'), 'pilot diagnostics are report-only')
    # Rebind the first input's paths AND digests, so rejection is from its pilot identity.
    altered = deepcopy(budget); x = altered['inputs'][0]
    x.update(business=str(pair[0]), business_sha256=digest(pair[0]), sqlite=str(pair[1]), sqlite_sha256=digest(pair[1]))
    path = wd/'forged-full.json'; path.write_text(json.dumps(altered))
    failures['bound'] = refused(lambda: bound_budget(case, path, digest(path)), 'pilot diagnostics are report-only')
    from context_budget import report_profile
    full = report_profile(case, *profiles[0])
    assert full['orphans_before_window'] == budget['inputs'][0]['orphans_before_window'] == [dict(
        activity='kernel', correlation=900000, pid=0, start_ns=4, end_ns=5)]
    assert full['samples'] == [s for s in budget['samples'] if s['rank'] == 0]
    assert all(
        budget['forward_overlap'][k] == v for k, v in full['forward_overlap'].items())
    return dict(report_only_command=command, pooled=dist, examples=sample['parents'][0]['forward_overlap'][:2], refusals=failures)


def gate(directory, structural):
    from analyze_target_dense_q6 import analyze_formal, Inputs, simulate_sample
    from analyze_nsys_launches import analyze
    case = get_case('dense_te_cp2'); directory.mkdir()
    fixtures = [fixture(directory, rank, case) for rank in range(case.world)]
    profiles = [row[0] for row in fixtures]; path = directory/'budget.json'
    with sqlite3.connect(profiles[0][1]) as conn:
        conn.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(4,5,17,0,900000)')
    # Rank 1 ran before a reported simulator edit. Its immutable inputs still match rank 0's.
    earlier = json.loads(profiles[1][0].read_bytes()); hashes = earlier['budget_diagnostic']['sources']
    sim = next(key for key in hashes if key.endswith('/simu_engine.py'))
    previous = directory/'earlier-simu_engine.py'; previous.write_bytes(Path(sim).read_bytes() + b' ')
    hashes[sim] = digest(previous); profiles[1][0].write_text(json.dumps(earlier))
    qualified = [(*pair, pair[0].with_suffix('.strict.json')) for pair in profiles]
    b = freeze(case, qualified, path); checksum = digest(path)
    bound = bound_budget(case, path, checksum); prices = bound.cells
    assert bound.source_drift['diagnostic_to_freeze']['1'] == dict(refrozen=[sim], unobserved=[])
    assert bound.source_drift['between_ranks'] == {sim: {str(x['rank']): x['sources'][sim] for x in b['inputs']}}
    training, held = budget_windows(case)
    assert b['transferable'] and len(b['comparisons']) == case.world*len(held)*case.microbatches*2 and len(prices) == 68
    counts = Counter()
    for x, (_, expected) in zip(b['inputs'], fixtures, strict=True):
        for line in Path(x['ledger']).read_text().splitlines():
            row = json.loads(line); o = row['budget_owner']; corr = row['correlation_id']
            role, step, phase, mb, inv, block = expected.pop(corr)
            assert (o['role'], o['step'], o['phase'], o['mb'], o['invocation'], o['block']) == (role, step, phase, mb, inv, block)
            assert o['rank'] == x['rank'] and row['launch_tid'] == (2 if phase == 'backward' else 1)
            assert row['start_ns'] > row['launch_ns'] + 1000000000
            counts[role] += 1
        assert not expected
    for sample in b['samples']:
        assert sample['compute']['count'] == sum(x['count'] for roles in sample['roles'].values() for x in roles.values())
        for roles in sample['roles'].values():
            before = roles['before']; assert before['count'] == 8 and before['gpu_activity_ms'] > before['active_ms']
    for rank in range(case.world):
        value = (100+rank*10)/1000
        for phase in ('forward', 'backward'):
            before = b['cells'][cell_key(*divmod(rank, 2), phase, 'before')]
            assert abs(before['active_ms']-3*value)<1e-12 and abs(before['gpu_activity_ms']-5*value)<1e-12
            assert before['occurrences'] == len(training)*case.microbatches
    assert all(c['passed'] for c in b['comparisons'])
    assert len(b['readiness']) == case.world * 9  # post/local for each exchange, two forward starts and the join
    for cell in b['readiness'].values():
        for stats in cell.values():
            assert 0 <= stats['p95_abs_fraction'] <= stats['max_abs_fraction']
            assert [x['invocation'] for x in stats['signed_by_invocation']] == list(range(16))
    assert max(abs(c['compute_error_ms']) for c in b['comparisons']) > 1e-4
    assert max(abs(w['graph_pooling_error_ms']) for c in b['comparisons'] for w in c['waits']) > 1e-4
    p = b['samples'][-1]['parents'][0]
    corrupted = {r['role']: r['active_ms'] for r in p['roles']}; corrupted['before'] += p['active_ms']
    assert not compare_held(case, p, corrupted, forward_lanes=ForwardLanes.INDEPENDENT)['passed']
    misplacements = misplacement_controls(case, p)
    errors = {}; load = lambda: bound_budget(case, path, checksum)
    errors['case'] = refused(lambda: bound_budget(get_case('dense_te_cp1'), path, checksum), 'wrong case')
    errors['digest'] = refused(lambda: bound_budget(case, path, '0'*64), 'frozen budget changed')
    errors['native_overlap'] = refused(lambda: bound_budget(case, path, checksum, forbidden={digest(profiles[0][1])}), 'native acceptance')
    errors['no_budget'] = refused(lambda: analyze_formal(Inputs(directory), {'case': case.name}, None, None, directory), 'frozen budget file and digest')
    errors['placeholder'] = refused(lambda: simulate_sample('event_on', 0, 5, {}, 1., directory, case=case, attention_costs={}), 'placeholder')
    binding = dict(path=str(path), sha256=checksum, qualification_sha256=b['qualification_sha256'])
    native_inputs = Inputs(directory); native_inputs.bind(profiles[0][1])
    errors['native_in_formal'] = refused(lambda: bound_budget(case, path, checksum, formal=True,
        forbidden=set(native_inputs.sources.values())), 'native acceptance sample among budget inputs')
    errors['synthetic_formal'] = refused(lambda: bound_budget(case, path, checksum, formal=True), 'synthetic fixture')
    errors['unbound_formal'] = refused(lambda: analyze_formal(native_inputs, {'case': case.name}, None, None,
        directory, attention_budget=binding), 'all four selected operand releases')
    native_inputs.context_bindings = {r: {'qualification_sha256': b['qualification_sha256']} for r in range(case.world)}
    errors['fixture_as_ordinary'] = refused(lambda: analyze_formal(native_inputs, {'case': case.name}, None, None,
        directory, attention_budget=binding), 'not held-out-qualified ordinary evidence')
    errors['qualification'] = refused(lambda: bound_budget(case, path, checksum, qualification='0'*64), 'qualification mismatch')
    altered = deepcopy(b); key = cell_key(1, 0, 'backward', 'partial.1'); del altered['cells'][key]
    wrong = directory/'missing-key.json'; wrong.write_text(json.dumps(altered))
    errors['missing_key'] = refused(lambda: bound_budget(case, wrong, digest(wrong)), key)
    altered['cells'][key] = dict(b['cells'][key], active_ms=0.1); wrong.write_text(json.dumps(altered))
    errors['substituted_price'] = refused(lambda: bound_budget(case, wrong, digest(wrong)), 'do not reproduce')
    business, db = profiles[0]; original = business.read_bytes()
    from context_budget import replay_identity
    from context_operands import seal
    cert, release = directory/'test-qualification.json', directory/'test-release.json'
    manifest = {'fixture': True}; cert.write_text(json.dumps(dict(case=case.name, passed=True, execution_completed=True, context_manifest=manifest)))
    release.write_text(json.dumps(dict(case=case.name, freeze_released=True, owner_exit_code=0,
                                       terminal={'phase': 'Succeeded'}, qualification_sha256=digest(cert))))
    mock_case = SimpleNamespace(name=case.name, steps=case.steps, pilot_steps=None, evidence=lambda: dict(qualification=cert, qualification_submission=release))
    replay = json.loads(original); del replay['synthetic_fixture']
    replay['budget_diagnostic'].update(manifest=seal(manifest), qualification_sha256=digest(cert))
    assert replay_identity(replay, mock_case) == replay['budget_diagnostic']
    cert.write_bytes(cert.read_bytes()+b' ')
    errors['changed_wire_receipt'] = refused(lambda: replay_identity(replay, mock_case), 'changed operand qualification')
    business.write_bytes(original+b' '); errors['input_byte'] = refused(load, 'changed diagnostic input'); business.write_bytes(original)
    native = directory/'native.json'; native.write_text(json.dumps(dict(case=case.name, execution_completed=True, timing_mode='on')))
    errors['native_business'] = refused(lambda: freeze(case, [(native, db)], directory/'invalid'), 'native acceptance')
    with sqlite3.connect(':memory:') as conn, sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True) as source:
        source.backup(conn); conn.execute('DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=7')
        errors['orphan'] = refused(lambda: analyze(conn, 'dense_native_sample', warmup_steps=5, budget={}), 'correlations [7]')
        conn.rollback(); conn.execute('UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET globalTid=3 WHERE correlationId=7')
        from context_budget import STRATEGIES
        d = dict(strategy=STRATEGIES[case.context_operands], rank=0, degree=2, invocations=16,
                 microbatches=4, run=b['inputs'][0]['run'])
        errors['no_launch_role'] = refused(lambda: analyze(conn, 'dense_native_sample', warmup_steps=5, budget=d),
                                           'missing launch provenance for correlation 7 tid 3')
    drift = drift_controls(case, directory, load, prices)
    pilot = pilot_controls(case, directory, b, profiles)
    errors['different_window'] = refused(lambda: measured_window(SimpleNamespace(name='short_formal',
        pilot_steps=None, steps=case.steps-1)), 'short_formal: case.steps=')
    errors['missing_steps'] = refused(lambda: measured_window(SimpleNamespace(name='unset')), 'case.steps')
    with patch('analyze_target_dense_q6.checked_budget', return_value=bound):
        # Exercise report assembly alone, without purporting to qualify a synthetic price for formal use.
        stub = {'case': case.name, 'prerequisite_evidence': {'harness_source_drift': {'context_native': {}}}}
        formal = analyze_formal(Inputs(directory), stub, {}, {}, directory, repetitions=(), attention_budget=binding)
        assert formal['harness_source_drift'] == {'context_native': {}, 'attention_budget': bound.source_drift}
        assert len(formal['limitations']) == 2 and {m.split()[0] for m in formal['limitations']} == {'event_on_nvtx','active_on_nvtx'}
    from probe_context_budget_controls import (formal_controls, freeze_controls, inventory_controls,
                                                landmark_controls, lane_controls, launch_controls, training_launch_controls)
    simulation = simulated_window(case, directory, structural, binding, bound)
    controls = dict(launch=launch_controls(case, profiles[0], refused),
                    training_launch={r: training_launch_controls(case, directory, r, refused) for r in (0, 3)},
                    inventory=inventory_controls(case, directory, b, refused), landmarks=landmark_controls(case),
                    freeze=freeze_controls(case, directory, qualified, b, refused),
                    lanes=lane_controls(case, directory, profiles[0], refused),
                    formal=formal_controls(case, directory, b, refused))
    return dict(review_controls=controls, heldout_misplacement=misplacements, drift=drift, pilot=pilot, limitations=formal['limitations'], placement=placement(), simulation=simulation,
                checksum=checksum, roles=len(prices), assigned=sum(counts.values()), inventory=counts,
                heldout_parents=len(b['comparisons']), heldout_waits=sum(len(c['waits']) for c in b['comparisons']),
                max_graph_wait_error_ms=max(abs(w['graph_pooling_error_ms']) for c in b['comparisons'] for w in c['waits']),
                max_replay_wait_error_ms=max(abs(w['error_ms']) for c in b['comparisons'] for w in c['waits']),
                max_compute_error_ms=max(abs(c['compute_error_ms']) for c in b['comparisons']), errors=errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--structural-directory', required=True, type=Path)
    args = parser.parse_args(); print(json.dumps(gate(args.directory, args.structural_directory), indent=2))
