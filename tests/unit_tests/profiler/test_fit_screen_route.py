"""Host contracts for the replicated ladder. Device counters below are isolated test instruments."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

H = Path(__file__).resolve().parents[2] / 'integration/megatron_fidelity'
sys.path.insert(0, str(H))
import analyze_target_dense_q6 as analysis
import context_budget as price
import context_operands as wire
import fit_screen_memory as monitor
import run_fit_screen_child as worker
import submit_fit_screen as route
import target_dense_timing_matrix as timing
from probe_target_model_constructors import expected_control
from report_fit_screen_inputs import read_shape, check_pilot_operands
from submit_target_overlap_operands import validate_control_readiness
from submit_target_dense_overlap_qualification import prepare_plan as qualify_plan
from target_timing_cases import FIT_LADDER, FIT_STEPS, FIT_REPETITIONS, get_case, training_arguments


def runtime_args(case):
    values = dict(read_shape(case.name)['resolved_arguments'], **{'--train-iters': case.steps})
    return NS(**{k[2:].replace('-', '_'): v for k, v in values.items()})


@pytest.mark.parametrize('cp', [1, 2])
def test_real_commands_and_pilot_slots(cp):
    for _, pair in FIT_LADDER:
        case = route.window(pair[cp-1])
        rows = [worker.child(case, *slot) for slot in worker.slots(case)]
        assert Counter(r['mode'] for r in rows) == {
            'off': FIT_REPETITIONS, 'nvtx': FIT_REPETITIONS, 'strict': FIT_REPETITIONS * case.pp}
        for rep in range(FIT_REPETITIONS):
            ranks = tuple(r['rank'] for r in rows if r['mode'] == 'strict' and r['repetition'] == rep)
            assert ranks == case.strict_sample_ranks()
        assert len({r['cloud_directory'] for r in rows}) == len(rows)
        for row in rows:
            cmd = row['command']
            assert cmd[cmd.index('--pilot-steps')+1] == '2' and '--audit-work' not in cmd
            assert Path(row['directory']).is_relative_to(timing.CLOUD)
            if row['mode'] == 'strict':
                assert '--timing-mode' not in cmd and '--fit-memory' in cmd
                assert cmd[cmd.index('--qualification-report')+1] == str(case.evidence()['qualification'])
            else:
                assert cmd[-len(training_arguments(case, None)):] == training_arguments(case, None)
                assert ('--trace=cuda,nvtx' in cmd) == bool(row['profile']) == (row['mode'] == 'nvtx')
        assert case.context_operands == get_case(case.name).context_operands
        if cp == 1:
            with pytest.raises(ValueError, match='No context operand registration'):
                wire.protocol(case)
        with pytest.raises(ValueError, match='two-iteration pilot'):
            worker.child(get_case(case.name), 'off', 0, None)


@pytest.mark.parametrize('fault,expected,depths', [('none','fit',[32]), ('oom','fit',[32,28]),
            ('straddle','fit',[32,28]), ('validator','unverified',[32]), ('every-rung','nonfit',[32,28])])
def test_controller_order_and_repetition_decisions(fault, expected, depths):
    calls, published = [], []
    class Fixture:
        def prepare(self, case):
            calls.append((case.name, 'prepare'))
        def record_and_release(self, case, prep):
            calls.append((case.name, 'release'))
            return {'fixture': True}
        def measure(self, case, slot, dependencies):
            assert dependencies == {'fixture': True} and (case.name, 'release') in calls
            calls.append((case.name, slot))
            mode, rep, rank = slot
            verdict = 'fit'
            if 'l28' not in case.name or fault == 'every-rung':
                if mode == 'strict' and rank == case.strict_sample_ranks()[-1]:
                    if fault in ('oom','every-rung') or fault == 'straddle' and rep == 1:
                        verdict = 'nonfit'
                    if fault == 'validator' and rep == 0:
                        verdict = 'unverified'
            return dict(**route.descriptor(case, slot), verdict=verdict, execution_completed=verdict == 'fit')
    report = route.walk(Fixture(), lambda case, r: published.append(r))
    assert report['verdict'] == expected and [r['depth'] for r in report['rungs']] == depths
    assert len(published) == 2 * len(depths)
    for rec in published:
        case = route.window(rec['case'])
        assert len(rec['children']) == FIT_REPETITIONS * (2 + case.pp) and rec['pilot_steps'] == FIT_STEPS
        assert [x[1] for x in calls if x[0] == case.name] == ['prepare','release',*worker.slots(case)]
    if fault == 'straddle':
        assert report['rungs'][0]['verdict'] == 'indeterminate'
        last = route.window(published[0]['case']).strict_sample_ranks()[-1]
        assert published[0]['straddles'] == [{'mode':'strict', 'rank':last}]


@pytest.mark.parametrize('reader_fault', [False, True])
def test_second_outer_step_includes_preload_and_isolates_board_error(monkeypatch, tmp_path, reader_fault):
    import megatron.training.training as training
    import torch
    case = route.window(FIT_LADDER[0][1][0])
    args = runtime_args(case)
    reads, counters, calls = Event(), [], []
    uuid = str(uuid4())
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda d: NS(uuid=uuid, name='fixture'))
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda d: counters.append('reset'))
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda d: len(calls))
    monkeypatch.setattr(torch.cuda, 'max_memory_reserved', lambda d: len(calls))
    monkeypatch.setattr(monitor, 'resolved_control', lambda a,c: expected_control(case))
    again = False
    def read_board(identifier):
        nonlocal again
        assert identifier == 'GPU-' + uuid
        if reader_fault:
            reads.set()
            raise RuntimeError('board reader failed')
        if again:
            reads.set()  # first successful sample has already been counted
        again = True
        return 2, 3
    monkeypatch.setattr(monitor, 'board_read', read_board)
    def wrapped_step():
        calls.extend(['preload','optimizer','check'])
        if len(calls) == 6:
            assert counters == ['reset'] and reads.wait(3)
    monkeypatch.setattr(training, 'train_step', wrapped_step)
    report = {}
    with monitor.observe_step(case, 0, args, None, report, tmp_path):
        training.train_step(); training.train_step()
    observed = report['fit_memory']
    assert observed['completed_steps'] == 2 and counters == ['reset'] and observed['ordinal'] == 1
    assert observed['allocated_peak_bytes'] == observed['reserved_peak_bytes'] == 6
    if reader_fault:
        assert observed['errors'] == ['RuntimeError: board reader failed']
    else:
        assert not observed['errors'] and observed['board_peak_bytes'] == 2 and observed['capacity_bytes'] == 3
        assert observed['start_ns'] <= observed['first_sample_ns'] <= observed['last_sample_ns'] <= observed['end_ns']


def test_bound_board_query_and_dead_validator(monkeypatch):
    uuid = 'GPU-' + str(uuid4())
    def query(cmd, **kwargs):
        assert cmd[cmd.index('-i')+1] == uuid
        return f'{uuid}, 2, 3\n'
    monkeypatch.setattr(monitor.subprocess, 'check_output', query)
    assert monitor.board_read(uuid) == (2*2**20,3*2**20)
    empty_verdict = 'print(' + repr(json.dumps(dict(verdict='fit', returncode=0))) + ')'
    for command, timeout, reason in (([sys.executable,'-c',empty_verdict],5,'lacks workload evidence'),
                                     ([sys.executable,'-c','raise SystemExit(7)'],5,'CalledProcessError'),
                                     ([sys.executable,'-c','import time; time.sleep(30)'],0.1,'TimeoutExpired')):
        result = worker.isolated_verdict(command, timeout, 0)
        assert result['verdict'] == 'unverified' and reason in result['reason'] and result['returncode'] == 0


def test_rank_measurement_and_distributed_oom(tmp_path):
    # Explicit counter fixtures test the reader; no CUDA device, runtime extent or card size is claimed.
    case = route.window(FIT_LADDER[0][1][0]); row = worker.child(case, 'off', 0, None) | {'directory': str(tmp_path)}
    devices, observed = set(), {}
    for rank in range(case.world):
        uuid = 'GPU-' + str(uuid4()); devices.add(uuid)
        mem = dict(case=case.name, rank=rank, pilot_steps=2, ordinal=1, device_uuid=uuid, device_name='H800 test fixture',
                   configuration=expected_control(case), arguments={'--'+k.replace('_','-'):v for k,v in vars(runtime_args(case)).items()},
                   errors=[], completed_steps=2, board_samples=1, allocated_peak_bytes=1, reserved_peak_bytes=2,
                   board_peak_bytes=3, capacity_bytes=4, start_ns=1, first_sample_ns=2,last_sample_ns=3,end_ns=4)
        steps = [dict(forward_count=case.microbatches, backward_count=case.microbatches,optimizer_count=1,
                      optimizer=dict(update_successful=True,grad_norm_finite=True),ordinal=i,measured=i==1,wall_ms=0) for i in range(2)]
        observed[rank] = dict(case=case.name, rank=rank, pilot_steps=2, fit_memory=mem, execution_completed=True, samples=steps,
                       timing_mode='off', arguments=training_arguments(case,None), warmup_steps=1,
                       backward_deterministic_steps=2,timing_deterministic_backward=False)
        timing.write_json(tmp_path/f'rank{rank}.json',observed[rank])
    fit = worker.observe_child(case,row,0,devices)
    assert fit['verdict'] == 'fit' and [o['rank'] for o in fit['observations']] == list(range(case.world))
    observed[1]['fit_memory']['reserved_peak_bytes'] = 5
    timing.write_json(tmp_path/'rank1.json',observed[1])
    assert worker.observe_child(case,row,0,devices)['verdict'] == 'nonfit'
    observed[1]['fit_memory']['reserved_peak_bytes'] = 2
    observed[1]['samples'][0]['optimizer']['update_successful'] = False
    timing.write_json(tmp_path/'rank1.json',observed[1])
    assert worker.observe_child(case,row,0,devices)['verdict'] == 'unverified'
    assert worker.observe_child(case,row,1,devices)['verdict'] == 'unverified'
    oom = dict(observed[1]['fit_memory'], boundary='train_step', cuda_oom='CUDA out of memory (test fixture)')
    timing.write_json(tmp_path/'fit-oom-rank1.json',oom)
    assert worker.observe_child(case,row,1,devices)['verdict'] == 'nonfit'
    oom['configuration']['train_iters'] = 15
    timing.write_json(tmp_path/'fit-oom-rank1.json',oom)
    assert worker.observe_child(case,row,1,devices)['verdict'] == 'unverified'


@pytest.fixture(scope='module')
def actual_receipt(tmp_path_factory):
    # Run the production preflight/controller to its real missing CP2 wire gate. No caller
    # substitutes a verdict, device, counter, worker exit or timing/operand receipt.
    dest = tmp_path_factory.mktemp('published')
    case = get_case(FIT_LADDER[0][1][1])
    published = []
    with pytest.MonkeyPatch.context() as offline:
        # Restrict only the destination / search for releases; constructor inputs are real.
        offline.setattr(timing, 'TASK', dest)
        with pytest.raises(ValueError, match='missing case-bound CPU operand readiness'):
            route.walk(route.Workers((),1), lambda window, receipt: published.append(route.publish(window, receipt)))
    entry, = published
    path = Path(entry['path'])
    assert path.parent == dest and '_incomplete_' in path.name and entry['sha256'] == timing.sha256(path)
    report = json.loads(path.read_bytes())
    assert report['case'] == case.name and report['pilot_steps'] == FIT_STEPS and report['verdict'] == 'unverified'
    assert len(report['children']) == FIT_REPETITIONS * (2 + case.pp)
    assert all(x['returncode'] is None for x in report['children'])
    return case, path


@pytest.mark.parametrize('consumer', ['manifest','qualifier','matrix','matrix_capture','price_writer','price_reader',
                                     'native_plan','native_submission','native_business','native_verified',
                                     'cpu_arguments','cpu_readiness','released_qualification','strict_price_input',
                                     'strict_release','bound_budget','formal_simulator'])
def test_formal_consumers_refuse_produced_long_screen(actual_receipt, tmp_path, monkeypatch, consumer):
    case, path = actual_receipt
    receipt, checksum = json.loads(path.read_bytes()), timing.sha256(path)
    if consumer.startswith('native_'):
        monkeypatch.setattr(timing, 'TASK', tmp_path)
        for key in ('plan','submission','business','verified'):
            dst = tmp_path / f'{case.prefix}_native_timing_{key}_{case.native_timing_marker}.json'
            if key == consumer[7:]: dst.symlink_to(path)
            else: dst.write_text('{}')
        with pytest.raises(ValueError, match='pilot is not full-window timing evidence'):
            timing.released_native_reference(case, [])
    elif consumer in ('manifest','qualifier','matrix'):
        for key, dst in case.evidence(tmp_path).items():
            if key == 'configuration': continue
            if key == 'native_business': dst.symlink_to(path)
            elif key == 'readiness': dst.write_text(json.dumps({'context_operand_gates': case.context_operands}))
            else: dst.write_text('{}')
        with pytest.raises(ValueError, match='wrong case or pilot native receipt'):
            if consumer == 'manifest': wire.binding(case,receipt,checksum,'all')
            elif consumer == 'qualifier': qualify_plan(case,tmp_path)
            else: timing.prerequisites([],case,tmp_path)
    elif consumer == 'cpu_arguments':
        with pytest.raises(ValueError, match='pilot input is not formal evidence'):
            route.record_plan(case,path,tmp_path)
    elif consumer == 'cpu_readiness':
        with pytest.raises(ValueError, match='formal CPU gates required'):
            validate_control_readiness(case,receipt,path)
    elif consumer == 'released_qualification':
        with pytest.raises(ValueError, match='not the released CPU wire report'):
            wire.require_release(case,receipt,checksum,0)
    elif consumer == 'strict_price_input':
        with pytest.raises(ValueError, match='wrong case or rank'):
            price.strict_receipt(case,path,{'rank':0,'budget_diagnostic':{}})
    elif consumer == 'strict_release':
        from target_timing_release import strict_content
        with pytest.raises(ValueError, match='pilot is not full-window timing evidence'):
            strict_content(case,0,receipt)
    elif consumer == 'bound_budget':
        with pytest.raises(ValueError, match='wrong case or placeholder compute costs'):
            price.bound_budget(case,path,checksum,formal=True)
    elif consumer == 'formal_simulator':
        from simulate_trace_step import context_prices
        with pytest.raises(ValueError, match='pilot cannot supply a formal CP price'):
            context_prices(case,dict(context_mode='formal',budget_ref=dict(path=str(path),sha256=checksum,
                           qualification_sha256=timing.sha256(case.configuration))))
    elif consumer == 'matrix_capture':
        with pytest.raises(ValueError, match='pilot is not full-window timing evidence'):
            timing.validate_capture(receipt, {}, [])
    elif consumer == 'price_writer':
        with pytest.raises(ValueError, match='pilot diagnostics are report-only'):
            price.freeze(case, [(path,tmp_path/'absent.sqlite')],tmp_path/'never.json')
        assert not (tmp_path/'never.json').exists()
    else:
        with pytest.raises(ValueError, match='pilot cannot supply a formal CP price'):
            analysis.read_formal_budget(case,path,checksum,timing.sha256(case.configuration))


def test_native_formal_audit_barrier(monkeypatch, tmp_path, capsys):
    import capture_target_native as capture
    from capture_target_native_timing import run_capture
    argv = ['--target-source', str(timing.TARGET), '--output-directory', str(tmp_path), '--warmup-steps', '1',
            '--timing-mode', 'off', '--case', FIT_LADDER[0][1][0], '--pilot-steps', str(FIT_STEPS)]
    monkeypatch.setattr(sys, 'argv', [capture.__file__, *argv])
    with pytest.raises(SystemExit):
        capture.main()
    assert 'requires a named untimed native operand audit' in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run_capture([*argv, '--audit-work'])
    assert 'cannot enable work audit' in capsys.readouterr().err


@pytest.mark.parametrize('cp,key', [(1,'qualification_submission'), (2,'native_submission')])
def test_pilot_owner_cannot_certify_otherwise_formal_operands(cp,key,tmp_path):
    # Actual full formal operands, no cloud read. The only negative-control mutation
    # labels an otherwise acceptable terminal owner as belonging to the two-step pilot.
    case = get_case(f'dense_te_cp{cp}')
    root = timing.ROOT.parent / ('trace-fidelity-context-parallel' if cp == 1 else 'trace-fidelity-cp2-simulator')
    case = replace(case, configuration=root / case.configuration.relative_to(timing.ROOT))
    evidence = case.evidence(root / timing.TASK.relative_to(timing.ROOT))
    for k, dst in case.evidence(tmp_path).items():
        if k == 'configuration': continue
        if k == key:
            dst.write_text(json.dumps(dict(json.loads(evidence[k].read_bytes()),pilot_steps=FIT_STEPS)))
        else:
            dst.symlink_to(evidence[k])
    with pytest.raises(ValueError, match='pilot is not full-window timing evidence'):
        timing.prerequisites([],case,tmp_path)


def test_cp1_fit_refuses_actual_formal_operands(tmp_path):
    short = get_case('dense_te_cp1')
    root = timing.ROOT.parent / 'trace-fidelity-context-parallel'
    actual = short.evidence(root / timing.TASK.relative_to(timing.ROOT))
    case = route.window(FIT_LADDER[0][1][0]); pilot = case.evidence(tmp_path)
    for k in ('native_business','qualification','qualification_submission'):
        pilot[k].symlink_to(actual[k])
    with pytest.raises(ValueError, match='foreign pilot operand qualification'):
        check_pilot_operands(case.name,tmp_path)


def test_memory_protocol_plans_only_registered_children(monkeypatch, capsys):
    from memory_pilot import MODE, require_header
    monkeypatch.setattr(sys, 'argv', ['submit_fit_screen', '--plan-only', '--memory-pilot', 'fresh-cpu'])
    monkeypatch.setattr(route, 'Workers', lambda *a: pytest.fail('offline plan contacted platform'))
    assert route.main() == 0
    plans = json.loads(capsys.readouterr().out)
    assert [p['case'] for p in plans] == list(FIT_LADDER[0][1])
    for p in plans:
        case = route.window(p['case'], 'fresh-cpu')
        assert p['depth'] == 32 and p['selected_ranks'] == list(case.strict_sample_ranks())
        assert p['recorder'] == str(case.native_directory()) and 'fresh-cpu' in p['recorder']
        assert not case.context_operands or 'fresh-cpu' in p['wire_readiness']
        rows = p['children']
        assert [(r['mode'], r['repetition'], r['rank']) for r in rows] == list(worker.slots(case))
        assert Counter(r['mode'] for r in rows) == {'off':2, 'nvtx':2, MODE:8}
        assert len({r['directory'] for r in rows}) == len(rows)
        for r in rows:
            require_header(case, r)
            assert r['pilot_steps'] == 2 and r['command'][r['command'].index('--pilot-steps')+1] == '2'
            assert 'fresh-cpu' in r['command'] and 'fresh-cpu' in r['directory']
    with pytest.raises(ValueError, match='fresh marker'):
        route.window(plans[0]['case'], '../foreign')
    with pytest.raises(ValueError, match='full-depth'):
        route.window(FIT_LADDER[1][1][0], 'fresh-cpu')


@pytest.mark.parametrize('pair,expected', [(('fit','fit'), 'fit'), (('nonfit','nonfit'), 'nonfit'),
        (('fit','unverified'), 'unverified'), (('fit','nonfit'), 'unverified')])
def test_memory_protocol_replicated_verdict(pair, expected):
    from memory_pilot import MODE, require_header
    case = route.window(FIT_LADDER[0][1][0], 'verdict-fixture')
    rows = [dict(**route.descriptor(case, slot), verdict=(pair[slot[1]] if slot[0] == MODE else 'fit'),
                 execution_completed=True) for slot in worker.slots(case)]
    receipt = route.case_receipt(case, rows, {})
    require_header(case, receipt)
    assert receipt['verdict'] == expected
    rows[0]['receipt_version'] = 2
    with pytest.raises(ValueError, match='Foreign'):
        route.case_receipt(case, rows, {})


def test_memory_case_alone_cannot_publish_rung_fit():
    class Fixture:
        def prepare(self, case): pass
        def record_and_release(self, case, prep): return {}
        def measure(self, case, slot, dependencies):
            return dict(**route.descriptor(case, slot), verdict='fit', execution_completed=True)
    depth, pair = FIT_LADDER[0]
    run = lambda cases: route.walk(Fixture(), lambda case, receipt: case.name,
                                   ladder=[(depth, cases)], memory_marker='separate')
    single = run(pair[:1])
    assert single['verdict'] == 'fit' and single['case'] == pair[0] and 'rungs' not in single
    rung, = run(pair)['rungs']
    assert rung['verdict'] == 'fit' and [c['case'] for c in rung['cases']] == list(pair)


@pytest.mark.parametrize('cp', [1, 2])
def test_marked_operand_release_swaps_before_measurement(cp, tmp_path, monkeypatch):
    import report_fit_screen_inputs as inputs
    from memory_pilot import operand_identity
    name = f'dense_te_cp{cp}_s4096_pp4'
    base, depth = inputs.fit_case(name)
    original_root = timing.ROOT.parent / 'trace-fidelity-cp2-consolidation'
    base = replace(base, configuration=original_root / base.configuration.relative_to(timing.ROOT))
    monkeypatch.setattr(inputs, 'fit_case', lambda _: (base, depth))
    old = base.operand_window(2).evidence(original_root / timing.TASK.relative_to(timing.ROOT))
    keys = ('native_business', 'qualification', 'qualification_submission', 'native_submission', 'native_verified')
    old_slot = base.operand_window(2).evidence(tmp_path)
    for k in keys:
        old_slot[k].write_bytes(old[k].read_bytes())
    inputs.check_pilot_operands(name, tmp_path)

    def publish(marker):
        case = base.operand_window(2, memory_marker=marker)
        e = case.evidence(tmp_path)
        identity = operand_identity(case)
        business = json.loads(old['native_business'].read_bytes()) | identity
        business['attention_setting'] = {'environment': '1', 'torch_deterministic': False}
        timing.write_json(e['native_business'], business)
        business_sha = timing.sha256(e['native_business'])
        released = dict(freeze_released=True, terminal={'phase': 'Succeeded'}, owner_exit_code=0)
        timing.write_json(e['native_submission'], released | identity | dict(marker=case.native_marker,
            cloud_directory=str(case.native_directory()), local_report=str(e['native_business']),
            receipt_path=str(e['native_submission']), verified_path=str(e['native_verified']), source_release_evidence=marker))
        timing.write_json(e['native_verified'], identity | dict(passed=True, business_sha256=business_sha, release_evidence=marker))
        q = json.loads(old['qualification'].read_bytes()) | identity | dict(native_business_sha256=business_sha,
            attention_settings=[business['attention_setting'] | {'modules': [False]*8} for _ in range(case.world)])
        if case.context_operands:
            q['context_manifest']['native_business_sha256'] = business_sha
        timing.write_json(e['qualification'], q)
        producer = {k: str(e[k]) for k in ('native_business', 'native_submission', 'native_verified')}
        timing.write_json(e['qualification_submission'], identity | producer | released | dict(marker=case.operand_marker,
            qualification_sha256=timing.sha256(e['qualification']), qualification_report=str(e['qualification']),
            qualification_submission=str(e['qualification_submission']), source_sha256={p: timing.sha256(p) for p in producer.values()}))
        inputs.check_pilot_operands(name, tmp_path, memory_marker=marker)
        return e

    slots = {None: old_slot, 'A': publish('A'), 'B': publish('B')}
    for src, dst in ((None, 'A'), ('A', None), ('A', 'B'), ('B', 'A')):
        for k in keys if dst is not None else keys[:3]:  # unmarked preflight historically reads the three release inputs
            path = slots[dst][k]
            saved = path.read_bytes()
            path.write_bytes(slots[src][k].read_bytes())
            try:
                with pytest.raises(ValueError, match='Foreign|Wrong'):
                    inputs.check_pilot_operands(name, tmp_path, memory_marker=dst)
            finally:
                path.write_bytes(saved)
    # Even correct header strings cannot repair a broken link to the producing owner.
    path = slots['A']['qualification_submission']
    owner = json.loads(path.read_bytes())
    owner['source_sha256'][str(slots['A']['native_verified'])] = '0'*64
    timing.write_json(path, owner)
    with pytest.raises(ValueError, match='Wrong qualification producer release'):
        inputs.check_pilot_operands(name, tmp_path, memory_marker='A')


def test_marked_preparation_binds_run_and_original_wire_proof(tmp_path):
    from fit_wire_preparation import check_wire_proof, mirror_path, released_structural_plan
    from memory_pilot import operand_identity
    from target_timing_cases import fit_cpu_paths
    base = get_case('dense_te_cp2_s4096_pp4')
    a, b = [base.operand_window(2, memory_marker=marker) for marker in ('A', 'B')]
    assert len({fit_cpu_paths(base.name, memory_marker=m) for m in (None, 'A', 'B')}) == 3
    plan = released_structural_plan(base)
    release = {k: plan[k] for k in ('plan_path', 'receipt_path', 'verified_path', 'local_report')}
    business = json.loads(Path(plan['local_report']).read_bytes())
    hashes = {p: timing.sha256(p) for p in release.values()}
    for r in business['ranks']:
        for k in ('report', 'trace'):
            path = mirror_path(plan)/'samples'/Path(r[k]).name
            hashes[str(path)] = timing.sha256(path)
    gate = dict.fromkeys(('native_steps', 'strict_steps', 'timed_steps', 'timing_off_steps'), 120)
    gate.update(passed=True, structural=dict(business['exchanges'], ranks=8, endpoint_rows=1536),
                pilot_native_steps=16, pilot_strict_steps=16, qualification_sha256='a'*64,
                loss=dict(reduced_input_and_output_exact=True, differentiated_loss_unchanged=True,
                          only_failed_field='returned_loss', non_last_empty=True))
    ready = operand_identity(a) | dict(structural_release=release, wire_gate=gate, source_sha256=hashes,
                                        context_operand_gates=a.context_operands)
    check_wire_proof(base, ready)
    with pytest.raises(ValueError, match='Foreign full structural/wire proof'):
        check_wire_proof(base, ready | {'wire_gate': gate | {'pilot_strict_steps': 15}})
    for dest, source in ((b, ready), (None, ready), (a, {'pilot_steps': None}), (a, ready | operand_identity(b))):
        with pytest.raises(ValueError, match='Foreign'):
            validate_control_readiness(base, source, tmp_path/'unused', window=dest)
    with pytest.raises(ValueError, match='Foreign full structural/wire proof'):
        check_wire_proof(base, ready | {'structural_release': release | {'local_report': str(tmp_path/'copy.json')}})


def test_memory_sources_and_modes_stay_out_of_formal_plans():
    entry = [H/'target_dense_fake_work.py']
    marked = {p.name for p in timing.task_module_sources(entry, include_memory=True)}
    ordinary = {p.name for p in timing.task_module_sources(entry)}
    assert {'memory_pilot.py', 'memory_pilot_work.py', 'fit_wire_preparation.py'} <= marked - ordinary
    case = route.window(FIT_LADDER[0][1][0], 'run-A')
    with pytest.raises(ValueError, match='purpose and run marker disagree'):
        replace(case, operand_purpose=None)
    command = worker.child(case, 'memory-pilot', 0, 0)['command']
    assert '--fit-memory' not in command and command[command.index('--memory-pilot')+1] == 'run-A'
    with pytest.raises(ValueError, match='fresh marker'):
        route.window(case.name, True)


@pytest.mark.parametrize('cp', [1, 2])
def test_marked_argument_reference_requires_original_cpu_release(cp, tmp_path, monkeypatch):
    import report_fit_screen_inputs as inputs
    from memory_pilot import operand_identity
    from target_timing_cases import fit_cpu_paths
    case = get_case(f'dense_te_cp{cp}_s4096_pp4')
    marked = case.operand_window(2, memory_marker='A')
    original = timing.ROOT.parent/'trace-fidelity-cp2-consolidation'
    released = case.operand_window(2).evidence(original/timing.TASK.relative_to(timing.ROOT))
    args = Path(json.loads(released['native_submission'].read_bytes())['cpu_qualification'])
    full = json.loads((original/fit_cpu_paths(case.name)[1].relative_to(timing.ROOT)).read_bytes())
    # Use the original producer's argument bytes under their own path. The test creates only
    # the marked aggregate; the recorder's separate full source-freeze check still applies.
    paths = [args, case.configuration, *(released[k] for k in ('native_submission','native_business','native_verified'))]
    ready = full | operand_identity(marked) | dict(cpu_argument_release=str(released['native_submission']),
                source_sha256={str(path):timing.sha256(path) for path in paths})
    local = tmp_path/'generic.json'
    monkeypatch.setattr(inputs, 'fit_cpu_paths', lambda *a, **kw: (args, local))
    monkeypatch.setattr(timing, 'verify_readable', lambda _: None)  # private scratch is deliberately not worker-readable
    timing.write_json(local, ready)
    result = inputs.read_shape(case.name, memory_marker='A')
    assert result['cpu_arguments_path'] == str(args) and result['cpu_arguments_sha256'] == timing.sha256(args)
    timing.write_json(local, ready | {'cpu_argument_release': str(tmp_path/'copied-owner.json')})
    with pytest.raises(ValueError, match='Foreign CPU argument producer'):
        inputs.read_shape(case.name, memory_marker='A')
