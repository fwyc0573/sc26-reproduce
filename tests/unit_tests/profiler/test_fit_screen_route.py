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
sys.path.insert(0, str(Path(__file__).resolve().parent))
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
        with pytest.raises(ValueError, match='CP rank all exchange readiness: wrong pilot window in CPU readiness'):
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
    assert 'requires a named operand audit or a predeclared clean screen' in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run_capture([*argv, '--audit-work'])
    assert 'cannot enable work audit' in capsys.readouterr().err


@pytest.mark.parametrize('cp,key', [(1,'qualification_submission'), (2,'native_submission')])
def test_pilot_owner_cannot_certify_otherwise_formal_operands(cp,key,tmp_path):
    # Actual full formal operands, no cloud read. The only negative-control mutation
    # labels an otherwise acceptable terminal owner as belonging to the two-step pilot.
    case = get_case(f'dense_te_cp{cp}')
    evidence = case.evidence()
    for k, dst in case.evidence(tmp_path).items():
        if k == 'configuration': continue
        if k == key:
            dst.write_text(json.dumps(dict(json.loads(evidence[k].read_bytes()),pilot_steps=FIT_STEPS)))
        else:
            dst.symlink_to(evidence[k])
    from archived_operands import archived_sources
    with archived_sources(case), pytest.raises(ValueError, match='pilot is not full-window timing evidence'):
        timing.prerequisites([],case,tmp_path)


def test_cp1_fit_refuses_actual_formal_operands(tmp_path):
    short = get_case('dense_te_cp1')
    actual = short.evidence()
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
    assert receipt['verdict'] == expected and receipt['scope'] == 'Memory fit screen only'
    det_case = route.window('dense_te_cp1_s4096_pp4_det')
    det_rows = [dict(**route.descriptor(det_case, slot), verdict='fit', execution_completed=True) for slot in worker.slots(det_case)]
    det_receipt = route.case_receipt(det_case, det_rows, {})
    assert 'deterministic numerical' in det_receipt['scope'] and 'Memory fit screen only' not in det_receipt['scope']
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
    from archived_operands import archived_sources
    old_case = base.operand_window(2)
    old = old_case.evidence()
    keys = ('native_business', 'qualification', 'qualification_submission', 'native_submission', 'native_verified')
    old_slot = base.operand_window(2).evidence(tmp_path)
    for k in keys:
        old_slot[k].write_bytes(old[k].read_bytes())
    with archived_sources(old_case):
        inputs.check_pilot_operands(name, tmp_path)

        def publish(marker):
            case = base.operand_window(2, memory_marker=marker)
            e = case.evidence(tmp_path)
            identity = operand_identity(case)
            business = json.loads(old['native_business'].read_bytes()) | identity
            business['attention_setting'] = {'environment': '1', 'torch_deterministic': False}
            for row in business['ranks']:
                row['attention_setting'] = business['attention_setting'] | {'modules': [False]*8}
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


def wire_readiness(case, window, task):
    """Small synthetic release, with real on-disk bindings at every reader boundary."""
    import fit_wire_preparation as wire_prep
    from memory_pilot import operand_identity
    from submit_target_overlap_operands import TARGET_COMMIT
    directory = task / case.name
    directory.mkdir(exist_ok=True)
    plan_path = task / f'{case.prefix}_exchanges_{case.native_marker}_plan.json'
    release = dict(plan_path=str(plan_path), **{k: str(task / f'{case.name}-{k}.json')
                   for k in ('local_report', 'verified_path', 'receipt_path')})
    plan = dict(**release, case=case.name, marker=case.native_marker, cloud_directory=str(directory),
                capture_exchanges=True, configuration_sha256=timing.sha256(case.configuration),
                attention_environment=case.attention_environment, target_source=str(timing.TARGET), target_commit=TARGET_COMMIT)
    timing.write_json(plan_path, plan)
    samples = wire_prep.mirror_path(plan) / 'samples'
    samples.mkdir(parents=True, exist_ok=True)
    startup = dict(environment=case.attention_environment, torch_deterministic=False)
    rows, hashes = [], {}
    for rank in range(case.world):
        row = dict(rank=rank, attention_setting=startup | {'modules': [case.attention_deterministic]*8})
        for key, suffix in (('report', 'json'), ('trace', 'txt')):
            path = samples / f'rank{rank}.{suffix}'
            path.write_text(json.dumps(row) if key == 'report' else f'fixture rank {rank}')
            row[key], row[key + '_sha256'] = str(path), timing.sha256(path)
            hashes[str(path)] = timing.sha256(path)
        rows.append(row)
    exchanges = dict(matched_transfers=768, sent_bytes=4096)
    timing.write_json(plan['local_report'], dict(case=case.name, execution_completed=True, ranks=rows,
                      attention_setting=startup, exchanges=exchanges))
    timing.write_json(plan['receipt_path'], plan | dict(matrix_sha256=timing.sha256(plan_path), freeze_released=True,
                      terminal={'phase':'Succeeded'}, owner_exit_code=0, source_release_evidence='fixture'))
    timing.write_json(plan['verified_path'], dict(passed=True, release_evidence='fixture', business_sha256=timing.sha256(plan['local_report'])))
    hashes.update({p: timing.sha256(p) for p in release.values()})
    origin = dict(case=case.name, configuration_sha256=plan['configuration_sha256'],
                  structural_business_sha256=hashes[plan['local_report']],
                  attention_setting=startup | {'dispatch_deterministic': case.attention_deterministic})
    spec = wire.protocol(case)
    scaled = dict(case='cpu_pair', pilot_steps=None, native_business_sha256='a'*64)
    frozen = wire_prep.scaled_configuration(case)
    temporary = directory / 'fixture.json'
    temporary.write_text(json.dumps(frozen))
    hashes.update(wire_prep.outcome_sources(case))
    sources = {str(p): hashes[str(p)] for p in wire_prep.wire_sources(case) if p != case.configuration}
    sources[str(temporary)] = timing.sha256(temporary)
    temporary.unlink()
    manifest = scaled | spec.registration | dict(sources=sources, ranks=[dict(rank=i, group=spec.members(i), audit_sha256='b'*64,
                    steps=['c'*64]*case.steps) for i in range(case.world)])
    qualification = scaled | dict(passed=True, execution_completed=True, context_manifest=manifest, wire_origin=origin)
    source = directory / 'qualified.json'
    timing.write_json(source, qualification)
    sha = timing.sha256(source)
    path = wire_prep.qualification_path(window, sha)
    path.write_bytes(source.read_bytes())
    hashes[str(path)] = sha
    gate = dict.fromkeys(('native_steps', 'strict_steps', 'timed_steps', 'timing_off_steps'), case.steps * case.world)
    gate.update(origin, passed=True, structural=dict(exchanges, ranks=case.world, endpoint_rows=1536),
                pilot_native_steps=16, pilot_strict_steps=16, qualification_sha256=sha,
                loss=dict(reduced_input_and_output_exact=True, differentiated_loss_unchanged=True,
                          only_failed_field='returned_loss', non_last_empty=True))
    gate.update(scaled_configuration=frozen, source_sha256=wire_prep.outcome_sources(case),
                blocks=11520, refusals=wire_prep.refusal_diagnostics(case), timed_host_cost=dict(
                    exchanges=7680, fixture_payload_bytes=64, clock='perf_counter_ns', timed_block_reads={'irecv':11520},
                    pre_execute_median_us=1, post_execute_median_us=1, exchange_minus_execute_median_us=2,
                    in_clock_two_direct_wrappers_median_us=1))
    result = directory / 'result.json'
    timing.write_json(result, gate)
    sha = timing.sha256(result)
    persisted = wire_prep.result_path(window, sha)
    persisted.write_bytes(result.read_bytes())
    hashes[str(persisted)] = gate['result_sha256'] = sha
    identity = operand_identity(window) if window.is_memory_pilot else dict(case=case.name, pilot_steps=None)
    return identity | dict(structural_release=release, wire_gate=gate, source_sha256=hashes, context_operand_gates=case.context_operands)


def test_marked_preparation_binds_run_and_original_wire_proof(tmp_path, monkeypatch):
    from fit_wire_preparation import check_wire_proof
    from memory_pilot import operand_identity
    from target_timing_cases import fit_cpu_paths
    base = get_case('dense_te_cp2_s4096_pp4')
    a, b = [base.operand_window(2, memory_marker=marker) for marker in ('A', 'B')]
    assert len({fit_cpu_paths(base.name, memory_marker=m) for m in (None, 'A', 'B')}) == 3
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    ready = wire_readiness(base, a, tmp_path)
    gate, release = ready['wire_gate'], ready['structural_release']
    check_wire_proof(base, ready)
    with pytest.raises(ValueError, match='Foreign full structural/wire proof'):
        check_wire_proof(base, ready | {'wire_gate': gate | {'pilot_strict_steps': 15}})
    historical = json.loads(base.evidence()['readiness'].read_bytes())
    with pytest.raises(ValueError, match='Foreign wire gate'):
        check_wire_proof(base, ready | {'wire_gate': historical['wire_gate']})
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
    released = case.operand_window(2).evidence(tmp_path)
    args, aggregate = fit_cpu_paths(case.name)
    full = json.loads(aggregate.read_bytes())
    full['native_cpu_preparation'] = dict(report=str(args), report_sha256=timing.sha256(args))
    # Materialize the released producer and argument bindings entirely in the test directory.
    source = case.operand_window(2).evidence()
    for key in ('native_business', 'native_verified'):
        released[key].write_bytes(source[key].read_bytes())
    owner = json.loads(source['native_submission'].read_bytes())
    owner.update(receipt_path=str(released['native_submission']), local_report=str(released['native_business']),
                 verified_path=str(released['native_verified']), cpu_qualification=str(args),
                 qualification_sha256=timing.sha256(args),
                 source_sha256={str(args):timing.sha256(args)})
    timing.write_json(released['native_submission'], owner)
    monkeypatch.setattr(timing, 'TASK', tmp_path)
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


def test_deterministic_pair_and_single_plans(monkeypatch, capsys):
    from target_timing_cases import fit_cpu_paths
    def plan(*argv):
        monkeypatch.setattr(sys, 'argv', ['submit_fit_screen', '--plan-only', *argv])
        assert route.main() == 0
        return json.loads(capsys.readouterr().out)
    monkeypatch.setattr(route, 'Workers', lambda *args: pytest.fail('offline plan contacted platform'))
    default = plan()
    pair = plan('--deterministic-attention')
    assert [p['case'] for p in pair] == [n + '_det' for n in FIT_LADDER[0][1]]
    for p, sibling, ranks in zip(pair, default[:2], ([0, 1, 2, 3], [0, 2, 4, 7]), strict=True):
        assert [p] == plan('--case', p['case'])
        case, base = map(get_case, (p['case'], sibling['case']))
        assert p['selected_ranks'] == ranks and p['depth'] == 32
        assert p['environment'] == case.worker_environment and 'environment' not in sibling
        assert set(case.evidence().values()).isdisjoint(base.evidence().values())
        assert set(fit_cpu_paths(case.name)).isdisjoint(fit_cpu_paths(base.name))
        assert case.native_directory() != base.native_directory() and case.qualification_directory() != base.qualification_directory()
        config = json.loads(case.configuration.read_bytes())
        assert config['provenance']['base_sha256'] == timing.sha256(base.configuration)
        a, b = [training_arguments(c, None) for c in (case, base)]
        assert [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y] == [a.index('--data-cache-path')+1]
        assert p['wire_readiness'] != sibling['wire_readiness'] if case.cp > 1 else p['wire_readiness'] is None
        assert [(r['mode'], r['rank'], r['repetition']) for r in p['children']] == [
            (mode, rank, rep) for mode in ('off', 'nvtx', 'strict') for rep in range(2)
            for rank in (ranks if mode == 'strict' else [None])]
        for row in p['children']:
            assert row['environment'] == {'NVTE_ALLOW_NONDETERMINISTIC_ALGO': '0'}
            assert row['pilot_steps'] == 2 and 'purpose' not in row and '--memory-pilot' not in row['command']
        assert all('environment' not in row for row in sibling['children'])


@pytest.mark.parametrize('cp', [1, 2])
def test_memory_pilot_refuses_registered_deterministic_case(cp, tmp_path, monkeypatch):
    from prepare_target_dense_overlap_timing_cpu import prepare
    from memory_pilot import read_memory, header
    from target_timing_cases import fit_cpu_paths
    base = get_case(f'dense_te_cp{cp}_s4096_pp4')
    case = get_case(base.name + '_det')
    for action in (lambda: case.operand_window(2, memory_marker='fresh'),
                   lambda: fit_cpu_paths(case.name, memory_marker='fresh'),
                   lambda: prepare(case.name, timing.TARGET, tmp_path/'scratch', tmp_path/'args', tmp_path/'output', memory_marker='fresh')):
        with pytest.raises(ValueError, match='Memory pilot requires default attention'):
            action()
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(sys, 'argv', ['fit', '--plan-only', '--memory-pilot', 'fresh', '--case', case.name])
    with pytest.raises(SystemExit):
        route.main()
    marked = base.operand_window(2, memory_marker='fresh')
    with pytest.raises(ValueError, match='Foreign memory pilot'):
        read_memory(case.operand_window(2), 0, header(marked), {}, {}, {}, 'a'*64)


@pytest.mark.parametrize('cp', [1, 2])
@pytest.mark.parametrize('det', [False, True], ids=['default-input', 'deterministic-input'])
def test_sibling_evidence_refusals(cp, det, tmp_path, monkeypatch):
    import context_readiness as readiness
    import report_fit_screen_inputs as inputs
    from qualify_target_dense_operands import qualify_capture
    from target_timing_release import strict_content, MatrixRelease
    from target_dense_fake_work import comparison_fields
    source, target = (get_case(f'dense_te_cp{cp}_s4096_pp4' + ('_det' if flag else '')) for flag in (det, not det))
    record = dict(case=source.name, passed=True, execution_completed=True, pilot_steps=None, rank=0)
    ref = tmp_path/'record.json'
    timing.write_json(ref, record)
    with pytest.raises(ValueError, match='belongs to another case'):
        qualify_capture(target, tmp_path, record, 32, ())
    with pytest.raises(ValueError, match='CPU qualification differs'):
        route.record_plan(target, ref, tmp_path)
    with pytest.raises(ValueError, match='Foreign CPU readiness case'):
        validate_control_readiness(target, record, ref)
    monkeypatch.setattr(inputs, 'fit_cpu_paths', lambda *a, **kw: (ref, ref))
    with pytest.raises(ValueError, match='foreign CPU preparation case'):
        inputs.read_shape(target.name)
    initial, fields = comparison_fields(source)
    comp = dict(initial_fields_equal=dict.fromkeys(initial, True), exact=True, steps=[dict(ordinal=i, exact=True,
                fields_equal=dict.fromkeys(fields, True)) for i in range(15)])
    with pytest.raises(ValueError, match='Strict replay did not exactly match'):
        strict_content(target, 0, record | dict(recorded_state_steps=15, comparison=comp))
    with pytest.raises(ValueError, match='timing report belongs to another case'):
        timing.validate_capture(record, dict(case=target.name, rank=0, mode='on', expected={}), [])
    owner = dict(case=source.name, freeze_released=True, terminal={'phase':'Succeeded'}, owner_exit_code=0,
                 qualification_sha256='a'*64)
    wire.require_release(source, owner, 'a'*64, 0)
    with pytest.raises(ValueError, match='qualification is not the released'):
        wire.require_release(target, owner, 'a'*64, 0)
    release = MatrixRelease.__new__(MatrixRelease)
    release.case, release.marker, release.sha = target, target.marker, 'a'*64
    with pytest.raises(ValueError, match='Foreign matrix'):
        release.identified(release.identity(0, 'strict', 0) | {'case':source.name}, 0, 'strict', 0)
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    for key in ('plan','business','submission','verified'):
        timing.write_json(tmp_path / f'{target.prefix}_native_timing_{key}_{target.native_timing_marker}.json', record)
    with pytest.raises(ValueError, match='Foreign native timing case'):
        timing.released_native_reference(target, [])
    if cp == 2:
        with pytest.raises(ValueError, match='wrong case or pilot native receipt'):
            wire.admit(target, record, {}, 'a'*64, 0)
        with pytest.raises(ValueError, match='foreign qualification case'):
            wire.rank_binding(target, 0, record | {'context_manifest':record}, ref, timing.sha256(ref), {})
        if target.acceptance_contract is not None:
            artifact = record | dict(format=readiness.EMPIRICAL_FORMAT, basis=readiness.EMPIRICAL_BASIS)
            message = 'wrong empirical case or domain'
        else:
            artifact = record | dict(format=readiness.FORMAT, basis=readiness.BASIS)
            message = 'price belongs to another case'
        with pytest.raises(ValueError, match=message):
            readiness.read(target, artifact, 'a'*64, (), 'H800_SXM')
        with pytest.raises(ValueError, match='wrong case or rank'):
            price.strict_receipt(target, ref, dict(rank=0, budget_diagnostic={}))
        with pytest.raises(ValueError, match='wrong case or placeholder'):
            price.bound_budget(target, ref, timing.sha256(ref), formal=True)


@pytest.mark.parametrize('det', [True, False])
def test_wire_plan_and_native_mirror_must_belong_to_attention_case(det, tmp_path, monkeypatch):
    from context_exchanges import inspect_capture
    from fit_wire_preparation import released_structural_plan
    from submit_target_overlap_operands import TARGET_COMMIT
    base = get_case('dense_te_cp2_s4096_pp4')
    source, target = [get_case(base.name + ('_det' if flag else '')) for flag in (det, not det)]
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    name = lambda c: tmp_path / f'{c.prefix}_exchanges_{c.native_marker}_plan.json'
    plan = dict(case=source.name, marker=source.native_marker, capture_exchanges=True, configuration_sha256=timing.sha256(source.configuration),
                target_source=str(timing.TARGET), target_commit=TARGET_COMMIT, attention_environment=source.attention_environment,
                plan_path=str(name(source)), **{k:str(tmp_path/k) for k in ('receipt_path','verified_path','local_report')})
    timing.write_json(name(source), plan)
    assert released_structural_plan(source) == plan
    timing.write_json(name(target), plan | {'plan_path': str(name(target))})
    with pytest.raises(ValueError, match='foreign full structural plan'):
        released_structural_plan(target)
    if det:
        timing.write_json(name(source), plan | {'attention_environment':'1'})
        with pytest.raises(ValueError, match='foreign full structural plan'):
            released_structural_plan(source)
    (tmp_path/'samples').mkdir()
    timing.write_json(tmp_path/'samples/rank0.json', dict(case=source.name, rank=0, execution_completed=True))
    with pytest.raises(ValueError, match='Incomplete structural capture'):
        inspect_capture(target, tmp_path)


@pytest.mark.parametrize('cp', [1, 2])
@pytest.mark.parametrize('det', [False, True])
def test_live_strict_and_native_attention_guards(cp, det, tmp_path, monkeypatch):
    from megatron.training import training
    from probe_target_model_constructors import observe_model_attention
    from target_dense_fake_work import run_replay
    from qualify_target_dense_operands import qualify_capture
    case = get_case(f'dense_te_cp{cp}_s4096_pp4' + ('_det' if det else ''))
    sibling = get_case(f'dense_te_cp{cp}_s4096_pp4' + ('' if det else '_det'))
    native, q = tmp_path/'business.json', tmp_path/'qualification.json'
    for path in (native, q): timing.write_json(path, dict(case=case.name))
    opts = NS(fit_memory=False, qualification_report=q, rank=0, timing_mode=None, warmup_steps=None,
              attention_replay=None, attention_budget_diagnostic=False)
    for setting in ((None, '1') if det else ('0',)):
        if setting is None: monkeypatch.delenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', raising=False)
        else: monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', setting)
        with pytest.raises(ValueError, match='Attention environment'):
            run_replay(opts, case, tmp_path, None)
        with pytest.raises(ValueError, match='Attention environment'):
            qualify_capture(case, tmp_path, {'case':case.name}, 32, ())
    monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', case.attention_environment)
    for path in (native, q):
        timing.write_json(path, dict(case=sibling.name))
        with pytest.raises(ValueError, match='another registered case'):
            run_replay(opts, case, tmp_path, None)
        timing.write_json(path, dict(case=case.name))
    # Exercise the same setup hook used by the real native off and Nsight children.
    layers = [NS(self_attention=NS(core_attention=NS(deterministic=det))) for _ in range(8)]
    chunk = NS(decoder=NS(layers=layers))
    monkeypatch.setattr(training, 'setup_model_and_optimizer', lambda: ([chunk], None, None))
    report = {}
    with observe_model_attention(case, report):
        training.setup_model_and_optimizer()
    assert report['attention_setting']['modules'] == [det]*8
    layers[-1].self_attention.core_attention.deterministic = not det
    with pytest.raises(ValueError, match='Resolved attention modules'), observe_model_attention(case, {}):
        training.setup_model_and_optimizer()


def test_scaled_wire_gate_requires_own_release_and_qualification(tmp_path, monkeypatch):
    from fit_wire_preparation import check_wire_proof, qualification_path
    cases = [get_case('dense_te_cp2_s4096_pp4' + suffix) for suffix in ('', '_det')]
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    ready = [wire_readiness(c, c, tmp_path) for c in cases]
    for i, case in enumerate(cases):
        check_wire_proof(case, ready[i])
        with pytest.raises(ValueError, match='Foreign wire gate'):
            check_wire_proof(case, ready[i] | {'wire_gate': ready[1-i]['wire_gate']})
    historical = json.loads(cases[0].evidence()['readiness'].read_bytes())
    check_wire_proof(cases[0], historical)
    case, receipt = cases[1], ready[1]
    gate = receipt['wire_gate']
    for bad in (historical['wire_gate'], gate | {'structural_business_sha256': 'a'*64},
                gate | {'attention_setting': gate['attention_setting'] | {'dispatch_deterministic': False}}):
        with pytest.raises(ValueError):
            check_wire_proof(case, receipt | {'wire_gate': bad})
    path = qualification_path(case, gate['qualification_sha256'])
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='Changed persisted wire qualification'):
        check_wire_proof(case, receipt)
    # A rehashed, well-formed file with a different binding is still foreign.
    wrong = json.loads(path.read_bytes()) | {'wire_origin': ready[0]['wire_gate']}
    timing.write_json(path, wrong)
    sha = timing.sha256(path)
    other = qualification_path(case, sha)
    other.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match='Foreign or incomplete scaled wire qualification'):
        check_wire_proof(case, receipt | dict(wire_gate=gate | {'qualification_sha256': sha},
                         source_sha256=receipt['source_sha256'] | {str(other): sha}))


def test_worker_checks_actual_environment_before_occupying_slot(monkeypatch, tmp_path):
    case = route.window('dense_te_cp1_s4096_pp4_det')
    monkeypatch.setattr(timing, 'CLOUD', tmp_path / 'cloud')
    row = worker.child(case, 'strict', 0, 0)
    row['command'] = [sys.executable, '-B', '-c', 'import os; print(os.environ["NVTE_ALLOW_NONDETERMINISTIC_ALGO"])']
    monkeypatch.setattr(worker, 'child', lambda *args: row)
    plan_path, owner_path = tmp_path / 'plan.json', tmp_path / 'owner.json'
    plan = dict(**route.descriptor(case, ('strict', 0, 0)), source_sha256={}, child=row, receipt_path=str(owner_path),
                validator_seconds=30, local_report=str(tmp_path / 'measurement.json'))
    timing.write_json(plan_path, plan)
    owner = plan | dict(matrix_sha256=timing.sha256(plan_path), excluded_nodes=[])
    timing.write_json(owner_path, owner)
    monkeypatch.setattr(sys, 'argv', ['worker', '--plan', str(plan_path)])
    monkeypatch.setenv('KUBEBRAIN_NODE_NAME', 'fixture')
    monkeypatch.setattr(worker.subprocess, 'check_output', lambda *a, **kw: 'H800, GPU-' + str(uuid4()))
    out = Path(row['cloud_directory'])
    for value in (None, '1'):
        if value is None:
            monkeypatch.delenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', raising=False)
        else:
            monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', value)
        with pytest.raises(ValueError, match='Attention environment'):
            worker.main()
        assert not out.exists() and not Path(plan['local_report']).exists()
    monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', '0')
    worker.main()
    receipt = json.loads((out / 'measurement.json').read_bytes())
    assert (out / 'child.log').read_text().strip() == receipt['observed_attention_setting']['environment'] == '0'
    assert receipt['verdict'] == 'unverified'  # a process environment alone supplies no training evidence
    monkeypatch.setattr(route, 'verify_release', lambda *args: 'fixture terminal')
    route.release_measurement(None, owner, 0)
    assert owner['measurement']['sha256'] == timing.sha256(out/'measurement.json')
    for wrong in ({}, {'environment': '1', 'torch_deterministic': False}):
        timing.write_json(plan['local_report'], receipt | {'observed_attention_setting': wrong})
        with pytest.raises(ValueError, match='Attention environment'):
            route.release_measurement(None, owner, 0)


@pytest.mark.parametrize('boundary', ['setup', 'train_step'])
@pytest.mark.parametrize('marked', [False, True], ids=['deterministic', 'memory-v1'])
def test_oom_witness_binds_attention_at_failure(boundary, marked, monkeypatch, tmp_path):
    from megatron.training import training
    import torch
    from memory_pilot import header
    name = 'dense_te_cp1_s4096_pp4' + ('' if marked else '_det')
    case = route.window(name, 'oom-fixture' if marked else None)
    dev = str(uuid4())
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: NS(uuid=dev, name='H800 fixture'))
    monkeypatch.setattr(monitor, 'resolved_control', lambda *_: expected_control(case))
    frozen = training_arguments(case, None)
    args = NS(**{k[2:].replace('-', '_'): (frozen[i+1] if i+1 < len(frozen) and not frozen[i+1].startswith('--') else True)
                 for i, k in enumerate(frozen) if k.startswith('--')})
    def oom():
        raise torch.cuda.OutOfMemoryError('CUDA out of memory: CPU fixture')
    monkeypatch.setattr(training, 'train_step', oom)
    monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', case.attention_environment)
    setting = dict(environment=case.attention_environment, torch_deterministic=False)
    stage = setting | {'modules': [case.attention_deterministic]*8}
    report = {}
    with pytest.raises(torch.cuda.OutOfMemoryError), monitor.observe_step(case, 0, args, None, report, tmp_path):
        if boundary == 'setup':
            oom()
        report['attention_setting'] = stage
        training.train_step()
    path = tmp_path / 'fit-oom-rank0.json'
    witness = json.loads(path.read_bytes())
    assert witness['boundary'] == boundary and not witness['errors']
    assert witness['attention_setting'] == (stage if boundary == 'train_step' and not marked else setting)
    if marked:
        assert all(witness[k] == v for k, v in header(case).items())
    else:
        assert not {'purpose','receipt_version','memory_marker'}.intersection(witness)
    row = worker.child(case, 'off', 0, None) | {'directory': str(tmp_path)}
    def verdict(data):
        timing.write_json(path, data)
        return worker.observe_child(case, row, 1, {'GPU-' + dev})['verdict']
    assert verdict(witness) == 'nonfit'
    assert verdict({k:v for k,v in witness.items() if k != 'attention_setting'}) == 'unverified'
    assert verdict(witness | {'attention_setting': stage | {'environment': '0' if marked else '1'}}) == 'unverified'
    if not marked:
        assert verdict(witness | {'attention_setting': stage | {'modules': [True]*7+[False]}}) == 'unverified'
        assert verdict(witness | {'attention_setting': stage}) == 'nonfit'
        assert verdict(witness | {'attention_setting': setting}) == ('nonfit' if boundary == 'setup' else 'unverified')


@pytest.mark.parametrize('det', [False, True], ids=['default', 'deterministic'])
@pytest.mark.parametrize('managed', [False, True], ids=['standalone', 'managed'])
def test_native_timing_command_checks_attention_before_training(det, managed, tmp_path, monkeypatch):
    import capture_target_native_timing as wrapper
    import probe_target_model_constructors as probes
    from submit_target_native_timing import native_command
    case = get_case('dense_te_cp1_s4096_pp4' + ('_det' if det else ''))
    args = training_arguments(case, None)
    cmd = native_command(case, args, tmp_path, 'off', 0)['command']
    argv = cmd[cmd.index(wrapper.__file__) + 1:]
    assert ('--case' in argv) == det and argv[-len(args):] == args
    monkeypatch.delenv('FIDELITY_NATIVE_TIMING_CASE', raising=False)
    if managed:
        monkeypatch.setenv('FIDELITY_NATIVE_TIMING_CASE', case.name)
    checked = probes.checked_attention
    class BeforeTraining(Exception):
        pass
    def startup(selected):
        assert selected == case
        checked(selected)
        raise BeforeTraining  # stop at the real capture entry, before importing pretrain_gpt
    monkeypatch.setattr(probes, 'checked_attention', startup)
    monkeypatch.setattr(sys, 'argv', sys.argv[:])
    for value in (None, '0', '1'):
        if value is None:
            monkeypatch.delenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', raising=False)
        else:
            monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', value)
        if (value == '0') == det:
            with pytest.raises(BeforeTraining):
                wrapper.run_capture(argv)
        else:
            with pytest.raises(ValueError, match='Attention environment'):
                wrapper.run_capture(argv)


def test_unbound_native_timing_requires_unambiguous_dense_arguments():
    from capture_target_native_timing import resolve_timing_case
    for ambiguous in (['--transformer-impl', 'transformer_engine'], ['--num-layers', '32']):
        with pytest.raises(ValueError, match='one registered frozen'):
            resolve_timing_case(None, ambiguous)
    for legacy in (['--transformer-impl', 'local'], ['--num-experts', '8', '--transformer-impl', 'transformer_engine']):
        assert resolve_timing_case(None, legacy) is None


def test_plan_reports_nominal_or_bound_retry_input(tmp_path, monkeypatch):
    import target_timing_cases as registry
    case = get_case('dense_te_cp1_s4096_pp4')
    _, original = registry.fit_cpu_paths(case.name)
    preparation = json.loads(original.read_bytes())
    monkeypatch.setattr(registry, 'FIT_CPU_DIRECTORY', tmp_path)
    canonical, aggregate = registry.fit_cpu_paths(case.name)
    def planned():
        return route.describe([(case.fit_depth, (case.name,))])[0]['cpu_arguments']
    assert planned() == str(canonical)
    bound = aggregate.parent / 'retry1' / canonical.name
    bound.parent.mkdir(parents=True)
    bound.write_bytes((original.parent / canonical.name).read_bytes())
    preparation.update(native_cpu_preparation=dict(report=str(bound), report_sha256=timing.sha256(bound)),
                       source_sha256={str(p):timing.sha256(p) for p in (case.configuration, bound)})
    timing.write_json(aggregate, preparation)
    monkeypatch.setattr(timing, 'verify_readable', lambda _: None)  # pytest's private scratch parents
    assert planned() == read_shape(case.name)['cpu_arguments_path'] == str(bound)


@pytest.mark.parametrize('mode', ['off', 'nvtx'])
def test_successful_deterministic_sample_attention(mode, tmp_path):
    case = route.window('dense_te_cp2_s4096_pp4_det')
    row = worker.child(case, mode, 0, None) | {'directory': str(tmp_path)}
    if row['profile']:
        profile = tmp_path / 'profile'
        profile.write_text('fixture')
        row['profile'] = str(profile)
    startup = dict(environment='0', torch_deterministic=False)
    stage = startup | {'modules': [True]*8}
    argv = training_arguments(case, None)
    args = {k: argv[i+1] if i+1 < len(argv) and not argv[i+1].startswith('--') else True
            for i, k in enumerate(argv) if k.startswith('--')}
    devices, reports = set(), []
    for rank in range(case.world):
        device = 'GPU-' + str(uuid4())
        devices.add(device)
        memory = dict(case=case.name, rank=rank, pilot_steps=2, ordinal=1, device_uuid=device, device_name='H800 fixture',
                      configuration=expected_control(case), arguments=args, errors=[], completed_steps=2, board_samples=1,
                      allocated_peak_bytes=1, reserved_peak_bytes=2, board_peak_bytes=3, capacity_bytes=4,
                      start_ns=1, first_sample_ns=2, last_sample_ns=3, end_ns=4, attention_setting=startup)
        steps = [dict(forward_count=case.microbatches, backward_count=case.microbatches, optimizer_count=1,
                      optimizer=dict(update_successful=True, grad_norm_finite=True), ordinal=i, measured=i==1, wall_ms=0) for i in range(2)]
        report = dict(case=case.name, rank=rank, pilot_steps=2, execution_completed=True, samples=steps,
                      timing_mode=mode, arguments=argv, warmup_steps=1, backward_deterministic_steps=2,
                      timing_deterministic_backward=False, attention_setting=stage, fit_memory=memory)
        timing.write_json(tmp_path/f'rank{rank}.json', report)
        reports.append(report)
    def verdict():
        return worker.observe_child(case, row, 0, devices)['verdict']
    assert verdict() == 'fit'
    for setting, expected in ((None, 'unverified'), (startup | {'environment':'1'}, 'unverified'),
                              (stage, 'fit'), (stage | {'modules':[False]*8}, 'unverified')):
        memory = reports[0]['fit_memory']
        memory.pop('attention_setting', None)
        if setting is not None:
            memory['attention_setting'] = setting
        timing.write_json(tmp_path/'rank0.json', reports[0])
        assert verdict() == expected


@pytest.mark.parametrize('args', [('--case',''), ('--deterministic-attention','--case',''), ('--case','unknown'),
    ('--memory-pilot','x','--case','dense_te_cp1_s4096_pp4_l28'), ('--deterministic-attention','--memory-pilot','x'),
    ('--memory-pilot','x','--case','dense_te_cp1_s4096_pp4_det'), ('--case','dense_te_cp1_s4096_pp4'),
    ('--deterministic-attention','--case','dense_te_cp2_s4096_pp4')])
def test_invalid_case_never_emits_a_plan(args, monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['submit_fit_screen', '--plan-only', *args])
    with pytest.raises(SystemExit) as error:
        route.main()
    captured = capsys.readouterr()
    assert error.value.code == 2 and captured.out == '' and 'error:' in captured.err


def test_offline_argument_binding_on_both_interpreters(tmp_path):
    import os
    import subprocess
    import target_timing_cases as registry
    case = get_case('dense_te_cp1_s4096_pp4_det')
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(registry, 'FIT_CPU_DIRECTORY', tmp_path)
        nominal, aggregate = registry.fit_cpu_paths(case.name)
        foreign, _ = registry.fit_cpu_paths('dense_te_cp1_s4096_pp4')
    retry = aggregate.parent / 'retry1' / nominal.name
    script = ('import sys; from pathlib import Path; import target_timing_cases as r; '
              'r.FIT_CPU_DIRECTORY=Path(sys.argv.pop(1)); from submit_fit_screen import main; sys.exit(main())')
    for path in (None, nominal, retry, foreign):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            timing.write_json(path, {'case':case.name.removesuffix('_det') if path == foreign else case.name})
            digest = timing.sha256(path)
            timing.write_json(aggregate, dict(case=case.name, native_cpu_preparation=dict(report=str(path), report_sha256=digest),
                                              source_sha256={str(path):digest}))
        outputs = [subprocess.check_output([python, '-B', '-c', script, str(tmp_path), '--plan-only', '--case', case.name],
                   env=dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (timing.TARGET,H)))))
                   for python in (timing.PYTHON, '/data/ycfeng/tmp/stepmind-env/bin/python')]
        assert outputs[0] == outputs[1]
        planned, = json.loads(outputs[0])
        if path == foreign:
            assert planned['cpu_arguments'] is None and 'Unverified' in planned['cpu_arguments_error']
            assert str(foreign) not in outputs[0].decode()
        else:
            assert planned['cpu_arguments'] == str(path or nominal)


def test_persisted_wire_result_requires_all_post_capture_controls(tmp_path, monkeypatch):
    from copy import deepcopy
    import fit_wire_preparation as prep
    case = get_case('dense_te_cp2_s4096_pp4_det')
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    ready = wire_readiness(case, case, tmp_path)
    gate = ready['wire_gate']
    prep.check_wire_proof(case, ready)
    assert not list(tmp_path.rglob('fixture.json')) and len(gate['refusals']) == 40
    key = 'defined bit'
    for bad in (gate | {'blocks':0}, gate | {'timed_host_cost':dict(exchanges=0)},
                gate | {'refusals':{k:v for k,v in gate['refusals'].items() if k != key}},
                gate | {'refusals':gate['refusals'] | {key:'wrong error'}}):
        with pytest.raises(ValueError, match='Changed persisted final wire result'):
            prep.check_wire_proof(case, ready | {'wire_gate': bad})
        # A rehashed incomplete final artifact still cannot establish the controls.
        doc = deepcopy(bad)
        del doc['result_sha256']
        path = tmp_path/'result.json'
        timing.write_json(path, doc)
        sha = timing.sha256(path)
        dest = prep.result_path(case, sha)
        dest.write_bytes(path.read_bytes())
        with pytest.raises(ValueError, match='Incomplete scaled wire'):
            prep.check_wire_proof(case, ready | dict(wire_gate=doc | {'result_sha256':sha},
                                  source_sha256=ready['source_sha256'] | {str(dest):sha}))


def test_standalone_default_dense_te_cpu_preparation(tmp_path):
    import os
    import subprocess
    case = get_case('dense_te_cp1_s4096_pp4')
    output = tmp_path/'output'
    cmd = [timing.PYTHON, '-B', str(H/'capture_target_native_timing.py'), '--target-source', str(timing.TARGET),
           '--output-directory', str(output), '--timing-mode', 'off', '--warmup-steps', '5', '--prepare-only',
           '--prepare-cache-directory', str(tmp_path/'cache'), '--device-capability', '9', '0', *training_arguments(case, None)]
    env = dict(os.environ, RANK='0', WORLD_SIZE=str(case.world), LOCAL_RANK='0', CUDA_DEVICE_MAX_CONNECTIONS='1',
               CUDA_VISIBLE_DEVICES='', NVTE_ALLOW_NONDETERMINISTIC_ALGO='1',
               PYTHONPATH=os.pathsep.join(filter(None, (str(timing.TARGET), str(H), os.environ.get('PYTHONPATH')))))
    env.pop('FIDELITY_NATIVE_TIMING_CASE', None)
    completed = subprocess.run(cmd, cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert completed.returncode == 0, completed.stdout[-4000:]
    prepared = json.loads((output/'prepared.json').read_bytes())
    assert prepared['arguments'] == training_arguments(case, None)


def offline_pair_plan(root, *options):
    import os
    import subprocess
    script = ('import sys; from pathlib import Path; import target_timing_cases as r; '
              'r.FIT_CPU_DIRECTORY=Path(sys.argv.pop(1)); from submit_fit_screen import main; sys.exit(main())')
    outputs = [subprocess.check_output([py, '-B', '-c', script, str(root), '--plan-only', *options],
               env=dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (timing.TARGET,H)))))
               for py in (timing.PYTHON, '/data/ycfeng/tmp/stepmind-env/bin/python')]
    assert outputs[0] == outputs[1]
    return json.loads(outputs[0])


def test_malformed_cpu_binding_is_a_per_case_error(tmp_path):
    import target_timing_cases as registry
    case = get_case('dense_te_cp1_s4096_pp4_det')
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(registry, 'FIT_CPU_DIRECTORY', tmp_path)
        args, aggregate = registry.fit_cpu_paths(case.name)
    aggregate.parent.mkdir(parents=True)
    def plan():
        return offline_pair_plan(tmp_path, '--deterministic-attention')
    first, other = plan()
    assert first['case'] == case.name and first['cpu_arguments'] == str(args)
    timing.write_json(args, [])
    invalid_argument = dict(report=str(args), report_sha256=timing.sha256(args))
    for report, message in [([], 'CPU preparation must be an object'),
            (dict(case=case.name, native_cpu_preparation=None), 'native_cpu_preparation must be an object'),
            *((dict(case=case.name, native_cpu_preparation={'report': v}), 'report must be a nonempty path string') for v in (None,123,'  ')),
            (dict(case=case.name, native_cpu_preparation=invalid_argument, source_sha256=[]), 'source_sha256 must be an object'),
            (dict(case=case.name, native_cpu_preparation=invalid_argument, source_sha256={str(args):timing.sha256(args)}),
             'argument receipt must be an object')]:
        timing.write_json(aggregate, report)
        bad, intact = plan()
        assert intact == other and bad.pop('cpu_arguments') is None
        assert message in bad.pop('cpu_arguments_error')
        assert bad == {k:v for k,v in first.items() if k != 'cpu_arguments'}


@pytest.mark.parametrize('fault', ['looping-child', 'null-release', 'looping-release'])
def test_unreadable_cpu_path_preserves_other_case(fault, tmp_path, monkeypatch):
    from memory_pilot import operand_identity
    import target_timing_cases as registry
    monkeypatch.setattr(registry, 'FIT_CPU_DIRECTORY', tmp_path)
    marked = fault != 'looping-child'
    marker = 'offline' if marked else None
    options = ('--memory-pilot', marker) if marked else ('--deterministic-attention',)
    for cp in (2, 1):
        name = f'dense_te_cp{cp}_s4096_pp4' + ('' if marked else '_det')
        case = get_case(name).operand_window(2, memory_marker=marker)
        args, aggregate = registry.fit_cpu_paths(name, memory_marker=marker)
        args.parent.mkdir(parents=True)
        timing.write_json(args, {'case': name})
        checksum = timing.sha256(args)
        report = dict(case=name, native_cpu_preparation=dict(report=str(args), report_sha256=checksum),
                      source_sha256={str(args): checksum})
        if marked:
            report.update(operand_identity(case))
        timing.write_json(aggregate, report)
    first, other = offline_pair_plan(tmp_path, *options)
    assert first['cpu_arguments'] == str(args) and other['cpu_arguments'] and 'cpu_arguments_error' not in other
    loop = args.parent / 'loop'
    if fault != 'null-release':
        loop.symlink_to(loop.name)
    if marked:
        report['native_cpu_preparation']['report'] = str(tmp_path/'external'/args.name)
        report['cpu_argument_release'] = None if fault == 'null-release' else str(loop)
        reason = 'Foreign or unreadable CPU argument producer release'
    else:
        report['native_cpu_preparation']['report'] = str(loop)
        reason = 'unreadable or looping worker-readable argument receipt'
    timing.write_json(aggregate, report)
    bad, intact = offline_pair_plan(tmp_path, *options)
    assert intact == other and bad.pop('cpu_arguments') is None and reason in bad.pop('cpu_arguments_error')
    assert bad == {k:v for k,v in first.items() if k != 'cpu_arguments'}


def test_wire_controls_cannot_substitute_for_each_other(tmp_path, monkeypatch):
    from wire_proof_controls import verify_controls
    case = get_case('dense_te_cp2_s4096_pp4_det')
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    verify_controls(case, wire_readiness(case, case, tmp_path))
