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
import sys
from types import SimpleNamespace

from context_budget import (PROTOCOL, bound_budget, cell_key, compare_held, digest, freeze, get_case,
                            sources, TRAIN)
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
                        p.launch(f'partial.{i}', 3 if i == 0 else 6, block=i)
                        if i == 1:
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


def fixture(directory, rank, case):
    p = Profile(rank); cp = SimpleNamespace(rank=rank, active=True, parent=SimpleNamespace())
    cap = SimpleNamespace(warmup_steps=5, active_command=SimpleNamespace())
    te = fake_pair(p, cp); run = f'{rank+1:032x}'
    with causal_pair(te, cp, cap, p, CopyCompletion, run):
        for step in range(15):
            p.step = cp.ordinal = step
            p.unit = (100 + rank*10 + (step-7 if step in TRAIN else 0))*1000 + (step-12)*100*(step >= 10)
            with p.range(f'dense_native_sample|rank={rank}|sample={step}'):
                if step < 5:
                    continue
                for phase in ('forward', 'backward'):
                    for mb in range(4):
                        p.phase = cp.parent.phase = phase; p.mb = cp.microbatch = mb
                        uid = f'r{rank}-{step}-{phase}-{mb}'
                        cap.active_command.name_cmd = phase + '_step'; cap.active_command.cmd_uid = uid
                        cmd = f'cmd_trace|rank={rank}|op={phase}_step|state=steady|stage={rank//2}|batch={mb}|iter={step}|cmd_uid={uid}'
                        with p.range(cmd), p.range(cmd+'|phase=compute'):
                            # In backward only the existing autograd launch-thread CMD identifies the parent.
                            if phase == 'backward': p.tid = 2
                            with p.range(cmd+'|autograd_node=test'), p.range(cmd+'|phase=compute|autograd_node=test'):
                                p.inv = 0; p.clocks[23] = p.clocks[17]; p.launch('before', 3)
                                with p.stream(23): p.launch('before', 2)
                                for inv in range(16):
                                    p.inv = cp.parent.next_index = inv
                                    if inv: p.launch('between', 2)
                                    getattr(te.AttnFuncWithCPAndKVP2P, phase)()
                                p.launch('after', 4)
                            p.tid = 1
        # The same TE function can run after the last training parent during evaluation.
        cp.active = False; cap.active_command = None; size = len(p.ranges)
        assert te.AttnFuncWithCPAndKVP2P.forward() == 'evaluation' and len(p.ranges) == size
    db = directory / f'rank{rank}.sqlite'; p.db(db)
    business = directory / f'rank{rank}.json'
    business.write_text(json.dumps(dict(case=case.name, rank=rank, timing_mode='nvtx', recorded_steps=15, warmup_steps=5,
        execution_completed=True, passed=True, synthetic_fixture=True, budget_diagnostic=dict(protocol=PROTOCOL, run=run,
        manifest='1'*64, qualification_sha256='2'*64, sources=sources(case)))))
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


def simulated_window(case, directory, structural, binding, prices):
    """Make a marked fixture of the 15-step low-intrusion capture shape. Use no native durations as prices."""
    from analyze_target_dense_q6 import capture_samples, Inputs, simulate_sample
    from target_dense_timing_matrix import expected_counts
    from src.core.megatron_trace import parse_megatron_cmd
    ranks, reports = {}, {}
    for rank in range(case.world):
        report = json.loads((structural / f'rank{rank}.json').read_bytes())
        lines = (structural / f'rank{rank}.txt').read_text().splitlines()
        step = report['samples'][-1]; rows = []
        for i in range(5, 15):
            sample = deepcopy(step); sample.update(ordinal=i, measured=True)
            mapping = {}
            for line in lines:
                name, fields = parse_megatron_cmd(line.split(':', 2)[2], rank)
                width = 1 if name in ('optimizer_step', 'dp_allreduce') else case.microbatches
                new = re.sub(r'\bbatch_id=(\d+)', lambda m: f'batch_id={int(m[1])+(i-5)*width}', line, count=1)
                new = new.replace('cmd_uid=', f'cmd_uid=s{i}_', 1)
                mapping[line] = new; rows.append(new)
            for command in sample['commands']: command['trace'] = mapping[command['trace']]
            report['samples'][i] = sample
        sub = directory/f'window-rank{rank}'; sub.mkdir(); txt = sub/f'rank{rank}.txt'
        txt.write_text('\n'.join(rows)+'\n')
        report.update(synthetic_fixture=True, passed=True, trace_sha256=digest(txt), recorded_steps=15, warmup_steps=5,
            qualification_sha256=binding['qualification_sha256'], pipeline_receives=expected_counts(rank, 'on', case)['pipeline_receives'],
            reductions=[dict(ordinal=i, collectives=[dict(local_input_exact=True, output_exact=True)]) for i in range(15)])
        reports[rank] = sub/'business.json'; reports[rank].write_text(json.dumps(report))
        _, grouped = capture_samples(Inputs(sub), 'business.json', txt.name, rank, 'on', case)
        ranks[rank] = grouped[14]
    run = simulate_sample('event_on', 0, 14, ranks, None, directory/'simulation', python=sys.executable,
                          case=case, context_reports=reports, attention_budget=binding)
    attn = json.loads(Path(run['simulation']).read_bytes())['attention']
    assert attn['budget_ref'] == binding and attn['budget_cells'] == prices and attn['no_pending_work']
    checked = Counter()
    for node in attn['nodes']:
        if role := node.get('budget_role'):
            k = cell_key(*divmod(node['rank'], 2), node['phase'], role)
            assert math.isclose(node['duration_ms'], prices[k], abs_tol=1e-12)
            checked[k] += 1
    assert checked.keys() == prices.keys() and len(attn['transfers']) == 768
    return dict(priced_nodes=sum(checked.values()), keys=len(checked), transfers=len(attn['transfers']),
                fixture_only_step_ms=run['predicted_ms'], simulation=run['simulation'])


def gate(directory, structural):
    from analyze_target_dense_q6 import analyze_formal, Inputs, simulate_sample
    from analyze_nsys_launches import analyze
    case = get_case('dense_te_cp2'); directory.mkdir()
    fixtures = [fixture(directory, rank, case) for rank in range(case.world)]
    profiles = [row[0] for row in fixtures]; path = directory/'budget.json'
    b = freeze(case, profiles, path); checksum = digest(path)
    prices = bound_budget(case, path, checksum)
    assert b['transferable'] and len(b['comparisons']) == 4*5*8 and len(prices) == 68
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
            assert before['occurrences'] == len(TRAIN)*4
    assert all(c['passed'] for c in b['comparisons'])
    assert max(abs(c['compute_error_ms']) for c in b['comparisons']) > 1e-4
    assert max(abs(w['graph_pooling_error_ms']) for c in b['comparisons'] for w in c['waits']) > 1e-4
    p = b['samples'][-1]['parents'][0]
    corrupted = {r['role']: r['active_ms'] for r in p['roles']}; corrupted['before'] += p['active_ms']
    assert not compare_held(p, corrupted)['passed']
    misplaced = {r['role']: r['active_ms'] for r in p['roles']}
    misplaced['after'] += misplaced['before']; misplaced['before'] = 0.
    check = compare_held(p, misplaced)
    assert not check['passed'] and abs(check['compute_error_ms']) < 1e-9
    assert any(abs(w['error_ms']) > w['replay_tolerance_ms'] for w in check['waits'])
    errors = {}; load = lambda: bound_budget(case, path, checksum)
    errors['case'] = refused(lambda: bound_budget(get_case('dense_te_cp1'), path, checksum), 'wrong case')
    errors['digest'] = refused(lambda: bound_budget(case, path, '0'*64), 'frozen budget changed')
    errors['native_overlap'] = refused(lambda: bound_budget(case, path, checksum, forbidden={digest(profiles[0][1])}), 'native acceptance')
    errors['no_budget'] = refused(lambda: analyze_formal(Inputs(directory), {'case': case.name}, None, None, directory), 'frozen diagnostic budget')
    errors['placeholder'] = refused(lambda: simulate_sample('event_on', 0, 5, {}, 1., directory, case=case, attention_costs={}), 'placeholder')
    binding = dict(path=str(path), sha256=checksum, qualification_sha256=b['qualification_sha256'])
    native_inputs = Inputs(directory); native_inputs.bind(profiles[0][1])
    errors['native_in_formal'] = refused(lambda: analyze_formal(native_inputs, {'case': case.name}, None, None,
        directory, attention_budget=binding), 'native acceptance sample among budget inputs')
    errors['synthetic_formal'] = refused(lambda: analyze_formal(Inputs(directory), {'case': case.name}, None, None,
        directory, attention_budget=binding), 'synthetic fixture')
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
    mock_case = SimpleNamespace(name=case.name, pilot_steps=None, evidence=lambda: dict(qualification=cert, qualification_submission=release))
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
    return dict(heldout_misplacement=dict(accepted=check['passed'], compute_error_ms=check['compute_error_ms'],
                maximum_wait_error_ms=max(abs(w['error_ms']) for w in check['waits'])), placement=placement(), simulation=simulated_window(case, directory, structural, binding, prices),
                checksum=checksum, roles=len(prices), assigned=sum(counts.values()), inventory=counts,
                heldout_parents=len(b['comparisons']), heldout_waits=sum(len(c['waits']) for c in b['comparisons']),
                max_graph_wait_error_ms=max(abs(w['graph_pooling_error_ms']) for c in b['comparisons'] for w in c['waits']),
                max_replay_wait_error_ms=max(abs(w['error_ms']) for c in b['comparisons'] for w in c['waits']),
                max_compute_error_ms=max(abs(c['compute_error_ms']) for c in b['comparisons']), errors=errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--structural-directory', required=True, type=Path)
    args = parser.parse_args(); print(json.dumps(gate(args.directory, args.structural_directory), indent=2))
