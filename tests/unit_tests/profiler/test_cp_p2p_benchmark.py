"""Synthetic ns clocks and budgets; no H800 service price or spending decision."""

import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

H = Path(__file__).resolve().parents[2] / 'integration/megatron_fidelity'
sys.path.insert(0, str(H))
import cp_p2p_protocol as p
import t05_spending_approvals as approvals
from analyze_cp_p2p_benchmark import assemble
from context_readiness import transport_statistics, transport_trials
import evaluate_t05_transport_sensitivity as screen


def control(slot, src, trial, *, mode='minimal', eligible=300, query=999, after=16_999):
    # Synthetic RAW evidence; minimal normally reaches True *after* its selected negative.
    limit = p.probe_limit(mode, trial)
    polls = [[query, False]] if limit else []
    if limit > 1:
        polls.append([query + p.PROBE_SPACING_NS, True])
    completed = polls[-1][1] if polls else None
    return dict(token=p.tokens(slot, src), span_ns=[0, after], batch_entry_ns=1, batch_return_ns=2,
                eligibility_path='query_true' if mode == 'minimal' else 'profile_synchronize', eligible=eligible,
                gather_enqueued_ns=eligible, probe_start_ns=query, polls=polls, poll_count=len(polls),
                query=query if limit else None, completed=completed, sync_entry_ns=polls[-1][0] if polls else query,
                sync_return_ns=after, stop_reason='completed' if completed else 'budget_exhausted' if limit else 'no_poll_control')


def shift_control(row, delta):
    """Translate an entire local observation without changing durations or polling exposure."""
    for key in ('batch_entry_ns', 'batch_return_ns', 'eligible', 'gather_enqueued_ns', 'probe_start_ns',
                'query', 'sync_entry_ns', 'sync_return_ns'):
        if row[key] is not None:
            row[key] += delta
    row['span_ns'] = [t + delta for t in row['span_ns']]
    row['polls'] = [[t + delta, done] for t, done in row['polls']]
    return row


def rendezvous_record(deadline=0, barrier=None):
    return dict(deadline_ns=deadline, receipt_ns=deadline-1, spin_exit_ns=deadline, receipt_slack_ns=1,
                deadline_missed=False, spin_late_ns=0, measure_barrier_exit_ns=deadline + 1_000_000 if barrier is None else barrier)


def acquisition():
    directed = dict(basis=p.BASIS, accounting=p.DIRECTED, trials=[])
    grouped = []
    waves = []
    for spec in p.schedule():
        slot, regime, orientation = spec['wave_id'], spec['stratum'], spec['orientation']
        duration = dict(zip(p.REGIMES, (100_000, 300_000, 130_000, 340_000)))[regime]
        eps, controls = {}, {}
        for pair in spec['groups']:
            for r in pair:
                src = r ^ 1 if regime in (p.C, p.D) or r % 2 != orientation else r
                eps[r] = dict(incomplete=False, post=[0, 100], release=[duration, duration + 100], device=[[1000, duration - 1000]])
                controls[r] = dict(control(slot, src, spec['trial'], eligible=100,
                                           query=duration - p.PROBE_SPACING_NS - 50, after=duration + 100), incomplete=False)
        rows = assemble(spec, eps, controls)
        wave = dict(spec, rows=rows, endpoints=eps, minimal=controls, incomplete=False)
        if regime in (p.B, p.D):
            wave['common_device_ns'] = p.simultaneous(rows, regime)
        waves.append(wave)
        if spec['trial'] >= 0:
            (directed['trials'] if regime in (p.A, p.B) else grouped).extend(rows)
    return dict(case=p.CASE, domain='cpu-contract', complete=True, waves=waves, directed=directed, grouped=grouped,
                **p.matched_skew_policy())


def test_f005_stratum_selection_and_distributions():
    wire = screen.protocol(screen.get_case(p.CASE))
    report = acquisition()['directed']
    with pytest.raises(ValueError, match='mixed contention strata'):
        transport_trials(wire, report)
    for regime, ms in ((p.A, 0.1), (p.B, 0.3)):
        stats = transport_statistics(wire, report, stratum=regime)
        assert len(stats) == 8 and set(transport_trials(wire, report, stratum=regime).values()) == {ms}
        for v in stats.values():
            assert v['min_ms'] == v['median_ms'] == v['max_ms'] == ms
            assert v['lower_ms'] < ms < v['upper_ms'] and v['trials'][0]['raw']['stratum'] == regime
    for regime in (p.C, p.D):
        bad = dict(report, trials=[x for x in acquisition()['grouped'] if x['stratum'] == regime])
        with pytest.raises(ValueError, match='grouped completion'):
            transport_trials(wire, bad)


@pytest.mark.parametrize(
    'fault,reason',
    [
        ('late', 'latest post'),
        ('spread', 'spread'),
        ('gap', 'no common device'),
        ('missing', 'membership'),
        ('reverse', 'orientation'),
    ],
)
def test_four_pair_wave(fault, reason):
    wire = screen.protocol(screen.get_case(p.CASE))
    report = acquisition()['directed']
    rows = [r for r in report['trials'] if r['stratum'] == p.B][:4]
    x = rows[-1]
    delta = {'late': 310000, 'spread': p.SPREAD_NS}.get(fault, 0)
    if delta:
        x['post_bounds_ns'] = [[a + delta, b + delta] for a, b in x['post_bounds_ns']]
        x['release_bounds_ns'] = [t + delta for t in x['release_bounds_ns']]
    if fault == 'gap':
        rows[0]['device_intervals_ns'] = [[[100, 1000], [2000, 3000]]] * 2
        x['device_intervals_ns'] = [[[1100, 1900]]] * 2
    if fault == 'missing':
        report['trials'].remove(x)
    if fault == 'reverse':
        x['src'], x['dst'] = x['dst'], x['src']
    with pytest.raises(ValueError, match=reason):
        transport_trials(wire, report, stratum=p.B)


def test_clock_raw_ns_drift_heldout_and_interval():
    clk = p.ClockMap([[0, 2, 101], [500, 502, 601], [1000, 1002, 1101]], 1, ppm=500)
    assert clk.host(250) == [347, 353]

    def marker(a):
        return dict(gpu_ns=[a, a + 4], raw_ns=[a + 97, a + 109])

    clk.calibrate([marker(10), marker(990)], [marker(600)])
    assert clk.gpu_resolution_ns == 5 and clk.gpu(501)[0] < 601 < clk.gpu(501)[1]
    with pytest.raises(ValueError, match='held-out'):
        clk.calibrate([marker(10), marker(990)], [dict(marker(600), raw_ns=[900, 910])])
    with pytest.raises(ValueError, match='drift'):
        p.ClockMap([[0, 1, 10], [500, 501, 1000], [999, 1000, 1010]], 1)
    with pytest.raises(ValueError, match='outside RAW'):
        clk.host(5000)
    s = p.service_interval([[0, 50], [100, 200]], [400, 500])
    assert s == dict(lower_ns=200, upper_ns=400, duration_ns=300, error_ns=100)
    with pytest.raises(ValueError, match='nonpositive'):
        p.service_interval([[0, 50], [100, 200]], [200, 600])
    with pytest.raises(ValueError, match='uncertainty'):
        p.service_interval([[0, 50], [100, 200]], [400, 500], duration=300, error=300)


def test_tokens_poison_old_direction_and_offsets():
    expect = p.tokens(404, 2)
    p.verify_tokens(expect, 404, 2)
    for bad in (
        [p.POISON] * len(expect),
        p.tokens(403, 2),
        p.tokens(404, 3),
        expect[::-1],
        expect[:2] + [p.POISON] + expect[3:],
    ):
        with pytest.raises(ValueError, match='sentinel'):
            p.verify_tokens(bad, 404, 2)


def all_bounds():
    d = {}
    i = {}
    for r in range(8):
        for phase in ('forward', 'backward'):
            for role in screen.readiness_roles(phase, 2):
                key = screen.cell_key(r // 2, r % 2, phase, role)
                (i if role.startswith('issue.') else d)[key] = 0.001 if role.startswith('issue.') else 0.01
    return dict(
        case=p.CASE,
        domain='cpu-contract',
        purpose='t05-independent-bounds',
        device_ms=[d],
        issue_ms=[i],
        post_lag_ms=[[0.0] * 8],
        lane_regimes=[
            dict(policy='independent-streams', peer_holds=dict(partial_start=False, drain_return=False))
        ],
        traffic_residual_ms=[-0.001, 0.001],
    )


def synthetic_scheduler(prices_seen):
    # Exercise aggregation/policy Cartesian product independently of the heavy PP4 integration below.
    def run(b):
        price = max(b.transport.values())
        prices_seen.append(price)
        gap = max(b.group_delta.values()) if b.group_delta else 0.0
        start = max(b.lag)
        later = start + price + gap
        ep = [dict(rank=r, parent_uid='p', launch=dict(invocation=0, round=0)) for r in (0, 1)]
        e = dict(id='x', endpoints=ep, ready_ms=start, finish_ms=start + price, predecessors=['a', 'b'])
        nodes = [dict(id=s, rank=r, finish_ms=start) for r, s in enumerate(('a', 'b'))] + [
            dict(
                id='p/r1/inv0/block0/correction',
                parent_uid='p',
                phase='backward',
                budget_role='correction.0',
                kind='correction',
                rank=1,
                required_releases=['x'],
                release_ms=later,
                local_readiness_ms=start,
                exposed_wait_ms=later - start,
                ready_ms=later,
            )
        ]
        return dict(
            distributed_step_ms=1 + later,
            ranks=[dict(rank=r, finish_ms=1 + later, communication=[]) for r in range(8)],
            attention=dict(
                transfers=[e] * 768,
                nodes=nodes,
                parents=[dict(rank=1, cmd_uid='p', phase='backward', microbatch=0)],
                no_pending_work=True,
            ),
        )

    return run


def test_joint_sensitivity():
    report = acquisition()
    data = all_bounds()
    data['post_lag_ms'].append([0.004] * 8)
    prices_seen = []

    run = synthetic_scheduler(prices_seen)
    out = screen.evaluate(report, data, run, critical=False)
    assert prices_seen[0] == 0.39 and {0.1, 0.3} <= set(prices_seen)
    assert len(out['scenarios']) == 2 * (1 + 2 * 3 + 2) and not out['missing_bounds']
    assert all(not x['consistent'] for v in out['group_checks'].values() for x in v)
    extremes = [s['step_ms'] for s in out['scenarios'] if s['point'] in ('lower', 'upper')]
    assert (
        out['width'] == pytest.approx((max(extremes) - min(extremes)) / min(extremes))
        and out['width_verdict'] == 'exceeds'
    )
    assert all(
        s['matched_analytical_delta_ms'] == 0
        for s in out['scenarios']
        if s['model'] == 'analytical send_recv'
    )
    assert out['analytical_service_ms'] == 0.39 and len(out['directed_service'][p.A]) == 8
    report['directed']['trials'][0]['minimal_service_ns'][0] = 0
    assert screen.evaluate(report, data, run, critical=False)['width'] is None
    for key in ('issue_ms', 'post_lag_ms', 'lane_regimes', 'traffic_residual_ms'):
        bad = data.copy()
        del bad[key]
        with pytest.raises(screen.MissingBound):
            screen.evaluate(report, bad, run, critical=False)


def test_plan_parity_and_schedule():
    py310 = Path('/data/ycfeng/tmp/stepmind-env/bin/python')
    if not py310.is_file():
        pytest.skip('StepMind Python not installed')
    args = ['-B', str(H / 'submit_cp_p2p_benchmark.py'), '--plan-only']
    result = subprocess.check_output([sys.executable, *args])
    assert result == subprocess.check_output([py310, *args])
    plan = json.loads(result)
    assert plan['min_simultaneous_per_cell'] == 8 and plan['max_post_spread_ns'] == 250_000
    assert p.matched_skew_policy().items() <= plan.items() and plan['capture_policy'] == p.capture_policy()
    for path in [Path(__file__).resolve(), *(H / name for name in (
        'cp_p2p_benchmark.py', 'analyze_cp_p2p_benchmark.py', 'cp_p2p_protocol.py', 'submit_cp_p2p_benchmark.py',
        'run_cp_p2p_benchmark.py', 'evaluate_t05_transport_sensitivity.py', 't05_spending_evidence.py'))]:
        assert plan['source_sha256'][str(path)] == screen.sha256(path)
    assert str(H / 't05_spending_approvals.py') not in plan['source_sha256']
    assert str(H / 'target_timing_admission.py') in plan['source_sha256']
    assert str(H / 'target_timing_resource_approvals.py') not in plan['source_sha256']
    assert 'TORCH_NCCL_USE_COMM_NONBLOCKING=0' in plan['recipe']
    assert plan['gpu'] == 8 and plan['quota'] == 'codesign' and plan['elements'] * 2 == 33554432
    assert plan['transport_policy'] == p.TARGET_TRANSPORT and '${!NCCL_@}' in plan['recipe']
    assert 'umask 022' in plan['recipe'] and len(plan['waves']) == 675
    assert plan['modes'] == ['minimal', 'profile'] and plan['case'] == p.CASE


def test_released_pp4_graph(tmp_path):
    directory = Path(os.getenv('T05_RELEASED_TRACES', '/data/ycfeng/tmp/cp2-pp4-gpu-1126'))
    if not directory.is_dir():
        pytest.skip('local copy of original released rank traces unavailable')
    report = acquisition()
    data = all_bounds()
    run = screen.graph_from_capture(directory, tmp_path)
    out = screen.evaluate(report, data, run)
    assert out['width'] > 0 and len(out['scenarios']) == 9
    rep = out['scenarios'][0]
    assert rep['critical_edge'] and rep['critical_probe']['step_change_ms'] > 0
    for row in out['scenarios']:
        edge = row['representative']
        assert edge['release_ms'] > edge['later_post_ms'] and edge['pp_successor']
        assert row['finishing_ranks'] and row['delta_from_baseline_ms'] == row['step_ms'] - rep['step_ms']


def trace_endpoint(db, fault=None, rank=3, *, raw_only=False, stratum=p.A, nccl_pairs=None):
    """Rank 3 with one local ready marker, PG dependency, Work wait and sentinel gather."""
    from cp_p2p_profile import Profile

    host_pid = 100 + rank
    pid = host_pid << 24
    tid = pid + host_pid
    # Commit schema and synthetic trace together when sealing a file-backed rank export.
    db.executescript("""begin;
        create table NVTX_EVENTS(start,end,globalTid,text);
        create table StringIds(id integer primary key,value);
        create table CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,correlationId,nameId,returnValue);
        create table CUPTI_ACTIVITY_KIND_KERNEL(start,end,streamId,globalPid,correlationId,shortName,deviceId,contextId);
        create table CUPTI_ACTIVITY_KIND_CUDA_EVENT(contextId,deviceId,streamId,globalPid,correlationId);
        create table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION(contextId,eventId,streamId,globalPid,correlationId);
        create table TARGET_INFO_CUDA_CONTEXT_INFO(processId,contextId,deviceId);
        create table TARGET_INFO_GPU(id,name,uuid,busLocation);
        create table TARGET_INFO_CUDA_STREAM(processId,contextId,streamId,priority);""")
    db.executemany('insert into TARGET_INFO_GPU values(?,?,?,?)',
                   [(7-i, 'H800', f'ID{i}', f'0000:{0x4c+i:02x}:00.0') for i in range(8)])
    names = [
        'cudaLaunchKernel',
        'cudaDeviceSynchronize',
        'cudaEventRecord',
        'cudaStreamWaitEvent',
        'ncclDevKernel_SendRecv',
        'add_kernel',
        'indexSelect',
        'cudaEventRecordWithFlags',
    ]
    db.executemany('insert into StringIds values(?,?)', enumerate(names))
    db.execute(
        'insert into TARGET_INFO_CUDA_CONTEXT_INFO values(?,1,?)',
        (host_pid, rank ^ 1 if fault == 'context' else rank),
    )
    db.executemany(
        'insert into TARGET_INFO_CUDA_STREAM values(?,1,?,0)', [(host_pid, st) for st in (7, 13, 22)]
    )
    scopes = dict(
        clock0=(0, 2),
        cal0=(10, 100),
        clock1=(110, 112),
        ready=(200, 230),
        post=(240, 380),
        group_end=(260, 370),
        wait=(385, 395),
        consume=(400, 415),
        clock2=(5200, 5202),
        held=(5220, 5300),
        cal1=(5320, 5400),
        clock3=(5410, 5412),
    )
    if fault == 'held':  # leave room for an ordered but contradictory held-out RAW bracket
        scopes.update(cal1=(5520, 5600), clock3=(5610, 5612))
    order = p.operation_order(rank, stratum, 0)
    for i, op in enumerate(order):
        scopes['issue.' + op] = (245 + i * 8, 252 + i * 8)
    for n, (a, b) in scopes.items():
        db.execute('insert into NVTX_EVENTS values(?,?,?,?)', (a, b, tid, f't05:{rank}:0:' + n))

    def api(a, b, name, thread=tid):
        db.execute(
            'insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?,0)',
            (a, b, thread, a, names.index(name)),
        )

    def kernel(a, b, start, end, stream, name, thread=tid):
        api(a, b, 'cudaLaunchKernel', thread)
        db.execute(
            'insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,?,?,?,?,?,1)',
            (start, end, stream, pid, a, names.index(name), rank),
        )

    raw = dict(anchors={n: a + 101 for n, (a, b) in scopes.items() if n.startswith('clock')}, probes={})
    for n in ('cal0', 'held', 'cal1'):
        a, b = scopes[n]
        kernel(a + 5, a + 7, a + 30, a + 40, 7, 'add_kernel')
        api(a + 10, b - 2, 'cudaDeviceSynchronize')
        raw['probes'][n] = [a + 100, b + 100]
    kernel(210, 220, 225, 236, 7, 'add_kernel')
    for i, _ in enumerate(order):
        d = i * 8
        api(246 + d, 248 + d, 'cudaEventRecord' if fault == 'plain' else 'cudaEventRecordWithFlags')
        db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,?,7,?,?)', (rank, pid, 246 + d))
        api(250 + d, 252 + d, 'cudaStreamWaitEvent')
        db.execute(
            'insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(1,1,?,?,?)',
            (13 if fault == 'dependency' else 22, pid, 250 + d),
        )
    # The raw mutation seed omits NCCL internals so probes can insert their own.
    # All positive fixtures model both pairs from the pinned, uncaptured path.
    if nccl_pairs is None:
        nccl_pairs = not raw_only
    if nccl_pairs:
        for rec, wait, src, dst in [(261, 264, 44, 22), (291, 294, 22, 44)]:
            api(rec, rec + 1, 'cudaEventRecord')
            api(wait, wait + 1, 'cudaStreamWaitEvent')
            db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,?,?,?,?)', (rank, src, pid, rec))
            db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(1,3,?,?,?)', (dst, pid, wait))
    kernel(270, 280, 300, 5000, 22, 'ncclDevKernel_SendRecv', tid + int(fault == 'thread'))
    api(310, 311, 'cudaEventRecordWithFlags')
    api(388, 390, 'cudaStreamWaitEvent')
    db.execute(
        'insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(1,2,?,?,388)',
        (22 if fault == 'wait' else 13, pid),
    )
    kernel(405, 410, 5100, 5120, 13, 'indexSelect')
    if fault == 'held':
        raw['probes']['held'] = [5500, 5530]
    if fault == 'other work':
        kernel(180, 182, 290, 299, 22, 'add_kernel')
    if raw_only:
        return raw
    return Profile(db, dict(rank=rank, pid=host_pid, tid=host_pid, resolution_ns=1)).endpoint(0, raw, stratum)


@pytest.mark.parametrize(
    'fault,reason',
    [
        (None, None),
        ('thread', 'missing kernel correlation'),
        ('context', 'context/device'),
        ('wait', 'consuming stream'),
        ('dependency', 'PG wait'),
        ('plain', 'pinned c10d'),
        ('held', 'held-out'),
        ('other work', 'unrelated activity'),
    ],
)
def test_profile_chain(fault, reason):
    from contextlib import closing
    from late_peer_profile import Missing

    with closing(sqlite3.connect(':memory:')) as db:
        if fault:
            with pytest.raises((ValueError, Missing), match=reason):
                trace_endpoint(db, fault)
        else:
            ep = trace_endpoint(db)
            assert ep['post'][1] < ep['release'][0] and ep['device'][0][0] < ep['device'][0][1]
            assert ep['dependency'][0][2]['stream'] == 22 and ep['completion']['wait']['stream'] == 13


def test_analyzer_keeps_failed_simultaneous_wave():
    from analyze_cp_p2p_benchmark import wave_outcome

    wave = dict(wave_id=12, groups=list(map(list, p.PAIRS)), stratum=p.B, orientation=0, trial=4)
    eps = {r: dict(post=[0, 100], release=[300000, 300100], device=[[1000, 290000]]) for r in range(8)}
    for r in (6, 7):
        eps[r].update(post=[350000, 350100], release=[650000, 650100])
    clean = {
        r: control(12, r - r % 2, 4, after=300_000)
        for r in range(8)
    }
    out = wave_outcome(wave, eps, clean)
    assert out['stratum'] == p.B and out['wave_id'] == 12 and out['endpoints'] == eps and 'rows' not in out
    assert 'latest post' in out['rejected']


H800_0196_NVML = (2, 3, 1, 0, 4, 5, 7, 6)


def fixture_pid(mode, rank):
    return (100 if mode == 'profile' else 200) + rank


def fixture_nccl_log(mode, rank, gpu, peer, channels):
    pid = fixture_pid(mode, rank)
    prefix = f'node:{pid}:{pid} [{rank}] NCCL INFO'
    comm_id = (0x1000 if mode == 'profile' else 0x2000) + rank // 2
    comm = f'comm 0xabcd rank {rank % 2} nranks 2 cudaDev {rank}'
    bus = f'busId {0x4c + gpu:02x}000'
    init = f'{prefix} ncclCommInitRankConfig {comm} nvmlDev {gpu} {bus} commId {comm_id:#x} - Init'
    records = [f'{init} START']
    if rank % 2 == 0:
        records.extend(f'{prefix} Channel {ch:02d}/{channels:02d} : 0 1' for ch in range(channels))
    records.append(f'{prefix} {channels} coll channels, {channels} collnet channels, {channels} nvls channels, '
                   f'{channels} p2p channels, {channels} p2p channels per peer')
    records.append(f'{init} COMPLETE')
    helper = f'node:{pid}:{pid + 1000} [{rank}] NCCL INFO'
    records.extend(f'{helper} Channel {ch:02d}/{conn} : {rank % 2}[{gpu}] -> {(rank ^ 1) % 2}[{peer}] via P2P/CUMEM'
                   for conn in (0, 1) for ch in range(channels))
    records.append(f'{prefix} {comm} {bus} - Destroy COMPLETE')
    return '\n'.join(records) + '\n'


def fixture_topology():
    header = [*(f'GPU{i}' for i in range(8)), 'NIC0', 'CPU Affinity', 'NUMA Affinity', 'GPU NUMA ID']
    rows = ['\t\x1b[4m' + '\t'.join(header) + '\x1b[0m']
    for i in range(8):
        rows.append('\t'.join([f'GPU{i}', *(' X ' if i == j else 'NV8' for j in range(8)),
                               'PIX', '0-55', '0', '', 'N/A']))
    return '\n'.join(rows) + '\n'


def after_barrier(ns):
    """Place a profile fixture timestamp after the registered 5 ms deadline lead."""
    return 10_000 + p.DEADLINE_LEAD_NS + ns


def sql_capture(tmp_path, monkeypatch, bad_token=False, two_waves=False, *, first_trial=0, first_pair_only=False,
                nvml_map=tuple(range(8)), channels=2, source_plan=None, bidirectional=False):
    from contextlib import closing
    from target_dense_timing_matrix import sha256
    import submit_cp_p2p_benchmark as submit

    wave = dict(wave_id=0, groups=list(map(list, p.PAIRS)), stratum=p.D if bidirectional else p.B, repetition=0, orientation=0, trial=first_trial)
    plan = dict(
        waves=[wave, dict(wave, wave_id=1, trial=1)] if two_waves else [wave],
        marker='sql-fixture', capture_policy=p.capture_policy(),
        **p.matched_skew_policy(),
        min_simultaneous_per_cell=1,  # the mocked registration has only one or two waves
        transport_policy=p.TARGET_TRANSPORT,
        nccl_library='fixture.so',
        source_sha256={'fixture.so': 'a' * 64},
        modes=['minimal', 'profile'],
    )
    if first_pair_only:
        wave.update(groups=[[0, 1]], stratum=p.C if bidirectional else p.A)

    def fixture_plan(marker):
        hashes = source_plan(marker)['source_sha256'] if source_plan else {}
        return dict(plan, source_sha256={**hashes, **plan['source_sha256']})

    monkeypatch.setattr(submit, 'plan', fixture_plan)
    # This 1–2 slot SQLite fixture isolates profile reconstruction; it has no matched warmup trials.
    # The full schedule tests below exercise the actual qualification and its failure gate.
    monkeypatch.setattr('analyze_cp_p2p_benchmark.probe_qualification', lambda _: dict(passed=True))

    def save(name, value):
        (tmp_path / name).write_text(json.dumps(value))

    save('plan.json', fixture_plan(plan['marker']))
    digest = sha256(tmp_path / 'plan.json')
    for rank in range(8):
        with closing(sqlite3.connect(tmp_path / f'rank{rank}.sqlite')) as db:
            raw = trace_endpoint(db, rank=rank, raw_only=True, nccl_pairs=True, stratum=wave['stratum'])
            # CUDA ordinals are independent of the export row IDs and the NVML ordering.
            db.execute('alter table TARGET_INFO_GPU add column cuDevice')
            db.executemany('update TARGET_INFO_GPU set cuDevice=? where uuid=?',
                           [(r, f'ID{gpu}') for r, gpu in enumerate(nvml_map)])
            # Baseline uses the unshifted marker ranges; its correlations are distinct from every trial.
            baseline = dict(anchors=raw['anchors'].copy(), probes=raw['probes'].copy())
            prefix = f't05:{rank}:0:'
            db.execute("insert into NVTX_EVENTS select start,end,globalTid,replace(text,?,?) "
                       "from NVTX_EVENTS where substr(text,?) in "
                       "('clock0','cal0','clock1','clock2','held','cal1','clock3')",
                       (prefix, f't05:{rank}:baseline:', len(prefix) + 1))
            for table, fields in {
                'RUNTIME': 'start,end,globalTid,8000+correlationId%1000,nameId,returnValue',
                'KERNEL': 'start,end,streamId,globalPid,8000+correlationId%1000,shortName,deviceId,contextId',
            }.items():
                db.execute(f'insert into CUPTI_ACTIVITY_KIND_{table} select {fields} from CUPTI_ACTIVITY_KIND_{table} '
                           'where correlationId in (15,20,5225,5230,5325,5330)')
            db.executemany('insert into StringIds values(?,?)', [(8, 'cudaStreamSynchronize'), (9, 'cudaEventQuery')])
            pid = (100 + rank) << 24
            for corr, a, b, name, result, stream, event in (
                (5050, 430, 480, 8, 0, 7, 0xffffffff), (5092, 5092, 5104, 9, 600, 0xffffffff, 2),
                (5114, 5114, 5140, 8, 0, 13, 0xffffffff),
            ):
                db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?,?)',
                           (a, b, pid + 100 + rank, corr, name, result))
                db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,?,?,?,?)',
                           (1, event, stream, pid, corr))
            for table in ('NVTX_EVENTS', 'CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_KERNEL'):
                where = "text like 't05:%:0:%'" if table == 'NVTX_EVENTS' else 'correlationId < 8000'
                shift = 'case when start >= 200 then ? else 10000 end'
                db.execute(f'update {table} set start=start+{shift},end=end+{shift} where {where}',
                           (after_barrier(0), after_barrier(0)))
            for name, t in raw['anchors'].items():
                raw['anchors'][name] = t + (10_000 if name in ('clock0', 'clock1') else after_barrier(0))
            for name, ts in raw['probes'].items():
                raw['probes'][name] = [t + (10_000 if name == 'cal0' else after_barrier(0)) for t in ts]
            if two_waves:
                for table, fields in {
                    'NVTX_EVENTS': f"start+10000000,end+10000000,globalTid,replace(text,'t05:{rank}:0:','t05:{rank}:1:')",
                    'CUPTI_ACTIVITY_KIND_RUNTIME': 'start+10000000,end+10000000,globalTid,correlationId+10000,nameId,returnValue',
                    'CUPTI_ACTIVITY_KIND_KERNEL': 'start+10000000,end+10000000,streamId,globalPid,correlationId+10000,shortName,deviceId,contextId',
                    'CUPTI_ACTIVITY_KIND_CUDA_EVENT': 'contextId,deviceId,streamId,globalPid,correlationId+10000',
                    'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION': 'contextId,eventId,streamId,globalPid,correlationId+10000',
                }.items():
                    where = "text like 't05:%:0:%'" if table == 'NVTX_EVENTS' else 'correlationId < 8000'
                    db.execute(f'insert into {table} select {fields} from {table} where {where}')
            if first_pair_only and rank > 1:
                db.execute('delete from NVTX_EVENTS where text like ?', (f't05:{rank}:0:%',))
                for table in ('RUNTIME', 'KERNEL', 'CUDA_EVENT', 'SYNCHRONIZATION'):
                    db.execute(f'delete from CUPTI_ACTIVITY_KIND_{table} where correlationId < 8000')
            db.commit()
        (tmp_path / f'rank{rank}.nsys-rep').write_bytes(b'synthetic inventory object')
        gpu, peer = nvml_map[rank], nvml_map[rank ^ 1]
        for mode in plan['modes']:
            pid = fixture_pid(mode, rank)
            (tmp_path / f'{mode}.nccl.node.{pid}.log').write_text(fixture_nccl_log(mode, rank, gpu, peer, channels))
            setting = dict(
                pid=pid,
                tid=pid,
                rank=rank,
                resolution_ns=1,
                group=list(p.PAIRS[rank // 2]),
                nondeterministic='0',
                environment={
                    'CUDA_DEVICE_MAX_CONNECTIONS': '1',
                    'TORCH_NCCL_BLOCKING_WAIT': None,
                    'NCCL_BLOCKING_WAIT': None,
                    'TORCH_NCCL_USE_COMM_NONBLOCKING': '0',
                },
                blocking_wait=False, nccl_options_blocking=-2147483648,
                high_priority=False,
                device='H800',
                capability=[9, 0],
                te='2.20.2',
                torch='fixture',
                torch_commit='1',
                cuda='fixture',
                nccl_library='fixture.so',
                nccl_sha256='a' * 64,
                nccl_build=[2, 28, 9],
                nccl_runtime=[2, 28, 9],
                host='node.example.test',
                boot_id='test',
                time_namespace='test',
                uuid=f'id{gpu}',
                transport=p.TARGET_TRANSPORT['environment'],
                transport_policy=p.TARGET_TRANSPORT['name'],
                nccl_debug_file=f'{mode}.nccl.%h.%p.log',
                affinity=(aff := p.affinity_request([[0, i, [i, i + 16]] for i in range(16)], rank)),
            )
            masks = {str(pid): aff['requested'], str(pid + 1000): aff['helpers']}
            aff.update(applied=aff['requested'], helpers_applied=aff['helpers'], threads_before=masks, threads_after=masks)
            waves, rdv = {}, {}
            for spec in plan['waves']:
                slot = spec['wave_id']
                shift = slot * 10_000_000
                src = rank ^ 1 if bidirectional else rank - rank % 2
                row = control(slot, src, spec['trial'], mode=mode)
                deadline = 0
                if mode == 'profile':
                    deadline = after_barrier(250)  # creation follows the pre-barrier clock1
                    row = control(slot, src, spec['trial'], mode=mode, eligible=600, query=5190, after=5250)
                    row.update(span_ns=[280, 5250], batch_entry_ns=345, batch_return_ns=475, gather_enqueued_ns=520,
                               sync_entry_ns=5210)
                shift_control(row, after_barrier(shift) if mode == 'profile' else shift)
                if mode == 'profile':
                    row.update(anchors={n: t + shift for n, t in raw['anchors'].items()},
                               probes={n: [t + shift for t in v] for n, v in raw['probes'].items()})
                else:
                    row.update(anchors={}, probes={})
                if bad_token and rank == 3 and mode == 'profile' and slot == 0:
                    row['token'][2] = p.POISON
                if list(p.PAIRS[rank // 2]) in spec['groups']:
                    waves[str(slot)] = row
                rdv[str(slot)] = rendezvous_record(shift + deadline, after_barrier(shift + 5295) if mode == 'profile' else None)
            record = dict(mode=mode, registration=digest, settings=setting, waves=waves, rendezvous=rdv)
            if mode == 'profile':
                record['baseline_calibration'] = baseline
            save(f'{mode}-{rank}.json', record)
    inventory = {path.name: sha256(path) for path in tmp_path.iterdir()}
    save(
        'inventory.json',
        dict(
            cards=[f'{r},H800,GPU-id{r},0x232410DE,fixture' for r in range(8)],
            files=inventory,
            plan_sha256=digest,
            node='node',
            topology=fixture_topology(),
        ),
    )
    return digest


@pytest.mark.parametrize('bad_token', [False, True])
def test_reopen_sql_inventory(tmp_path, monkeypatch, bad_token):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, bad_token)
    result = analyze(tmp_path, digest)
    assert result['complete'] is not bad_token
    if bad_token:
        assert 'r3: sentinel' in result['waves'][0]['rejected'] and not result['directed']['trials']
    else:
        assert len(result['directed']['trials']) == 4 and result['waves'][0]['common_device_ns']
        with pytest.raises(screen.MissingBound, match='full preregistered'):
            screen.check_acquisition(result)
    exported = json.loads(json.dumps(result))
    reference = dict(path='.', inventory_sha256=result['inventory_sha256'], plan_sha256=digest)
    screen.reopen_analysis(tmp_path, reference, exported)
    with pytest.raises(screen.MissingBound, match='original profiles'):
        screen.reopen_analysis(tmp_path, reference, dict(exported, complete=int(exported['complete'])))
    exported['complete'] = not exported['complete']
    with pytest.raises(screen.MissingBound, match='original profiles'):
        screen.reopen_analysis(tmp_path, reference, exported)
    (tmp_path / 'rank3.nsys-rep').write_bytes(b'changed')
    with pytest.raises(ValueError, match='inventory changed'):
        analyze(tmp_path, digest)


def test_deterministic_spending_boundary():
    result = screen.spending_width([100.0, 105.0], [], 'H800_SXM', p.CASE)
    assert result['width'] == 0.05 and result['width_verdict'] == 'within'
    result = screen.spending_width([100.0, 105.0], [], 'H800_SXM', 'dense_te_cp2_s4096_pp4')
    assert (
        result['conditional_width'] == 0.05
        and result['width'] is None
        and result['width_verdict'] == 'unknown'
    )
    assert screen.spending_width([], ['missing issue'], 'H800_SXM', p.CASE)['width'] is None


def rehash(directory, name):
    inventory = directory / 'inventory.json'
    value = json.loads(inventory.read_bytes())
    value['files'][name] = screen.sha256(directory / name)
    inventory.write_text(json.dumps(value))


@pytest.mark.parametrize('fault', ['override', 'shm', 'copied', 'wrong-device'])
def test_target_route(tmp_path, monkeypatch, fault):
    from analyze_cp_p2p_benchmark import analyze

    plan = sql_capture(tmp_path, monkeypatch)
    for mode in ('minimal', 'profile'):
        if fault == 'override':
            for rank in range(8):
                f = tmp_path / f'{mode}-{rank}.json'
                rec = json.loads(f.read_bytes())
                rec['settings']['transport']['NCCL_P2P_DISABLE'] = '1'
                f.write_text(json.dumps(rec))
                rehash(tmp_path, f.name)
        for rank in range(8) if fault in ('shm', 'override') else [7]:
            f = tmp_path / f'{mode}.nccl.node.{fixture_pid(mode, rank)}.log'
            if fault == 'copied':
                f.write_bytes((tmp_path / f'{mode}.nccl.node.{fixture_pid(mode, 0)}.log').read_bytes())
            elif fault == 'wrong-device':
                f.write_text(f.read_text().replace('1[7] -> 0[6]', '1[6] -> 0[7]'))
            else:
                f.write_text(f.read_text().replace('P2P/CUMEM', 'SHM/direct/direct'))
            rehash(tmp_path, f.name)
    with pytest.raises(
        ValueError, match={'override': 'conflicting NCCL', 'shm': 'not target P2P'}.get(fault, 'rank 7')
    ):
        analyze(tmp_path, plan)


def test_permuted_nvml_capture(tmp_path, monkeypatch):
    from analyze_cp_p2p_benchmark import analyze

    plan = sql_capture(tmp_path, monkeypatch, nvml_map=H800_0196_NVML)
    log = tmp_path / 'profile.nccl.node.100.log'
    log.write_text(log.read_text().replace('node:', 'node.example.test:'))
    rehash(tmp_path, log.name)
    report = analyze(tmp_path, plan)
    assert report['complete'] is True
    for rank, gpu in enumerate(H800_0196_NVML):
        settings = report['ranks'][rank]
        assert settings['minimal']['comm_id'] != settings['profile']['comm_id']
        for mode in ('minimal', 'profile'):
            assert settings[mode]['nvml_index'] == gpu
            assert settings[mode]['bus_id'] == (0x4c + gpu) << 12
            assert settings[mode]['comm_id'] == report['ranks'][rank ^ 1][mode]['comm_id']


@pytest.mark.parametrize('fault,reason', [
    ('cuda channel', 'channel route does not belong to rank 0'),
    ('peer channel', 'channel route does not belong to rank 0'),
    ('different transport', 'unmatched minimal/profile routes'),
    ('fragment', 'Init START does not match rank 0'),
    ('trailing junk', 'Init START does not match rank 0'),
    ('missing commId', 'Init START does not match rank 0'),
    ('missing init', 'Init START for rank 0, found 0'),
    ('duplicate init', 'Init START for rank 0, found 2'),
    *[(field, 'Init START does not match rank 0') for field in ('rank', 'nranks', 'cudaDev', 'nvmlDev')],
])
def test_permuted_nccl_log_refusals(tmp_path, monkeypatch, fault, reason):
    from analyze_cp_p2p_benchmark import analyze

    plan = sql_capture(tmp_path, monkeypatch, nvml_map=H800_0196_NVML)
    log = tmp_path / 'profile.nccl.node.100.log'
    init, channel = log.read_text().split('\n', 1)
    init += '\n'
    if fault == 'cuda channel':
        channel = channel.replace('0[2]', '0[0]')
    elif fault == 'peer channel':
        channel = channel.replace('1[3]', '1[1]')
    elif fault == 'different transport':
        channel = channel.replace('CUMEM', 'IPC')
    elif fault == 'fragment':
        init = init.partition(' NCCL INFO ')[0] + ' NCCL INFO Init START rank 0 nranks 2 cudaDev 0 nvmlDev 2\n'
    elif fault == 'trailing junk':
        init = init.rstrip('\n') + ' trailing junk\n'
    elif fault == 'missing commId':
        init = init.replace('commId 0x1000', 'commId 0x')
    elif fault == 'missing init':
        init = ''
    elif fault == 'duplicate init':
        init *= 2
    else:
        wrong = {'rank': (0, 1), 'nranks': (2, 8), 'cudaDev': (0, 2), 'nvmlDev': (2, 0)}
        old, new = wrong[fault]
        init = init.replace(f' {fault} {old} ', f' {fault} {new} ')
    log.write_text(init + channel)
    rehash(tmp_path, log.name)
    with pytest.raises(ValueError, match=reason):
        analyze(tmp_path, plan)


@pytest.mark.parametrize('mode', ['minimal', 'profile'])
def test_peer_comm_id_must_match_within_launch(tmp_path, monkeypatch, mode):
    from analyze_cp_p2p_benchmark import analyze

    plan = sql_capture(tmp_path, monkeypatch)
    log = tmp_path / f'{mode}.nccl.node.{fixture_pid(mode, 0)}.log'
    log.write_text(log.read_text().replace('commId 0x', 'commId 0xf'))
    rehash(tmp_path, log.name)
    with pytest.raises(ValueError, match=f'{mode} commId mismatch for CP pair'):
        analyze(tmp_path, plan)


def test_profile_refuses_minimal_process_log(tmp_path, monkeypatch):
    from analyze_cp_p2p_benchmark import analyze

    plan = sql_capture(tmp_path, monkeypatch)
    log = tmp_path / 'profile.nccl.node.100.log'
    log.write_bytes((tmp_path / 'minimal.nccl.node.200.log').read_bytes())
    rehash(tmp_path, log.name)
    with pytest.raises(ValueError, match='NCCL emitter for rank 0'):
        analyze(tmp_path, plan)


@pytest.mark.parametrize('record,old,new', [
    ('Init START', 'node:', 'other:'),
    ('Init COMPLETE', ':100:', ':200:'),
    ('Destroy COMPLETE', ':100:', ':200:'),
    ('Channel 01/02', ':100:', ':200:'),
    ('p2p channels per peer', '[0]', '[1]'),
    ('Channel 00/1', ':100:', ':200:'),
    ('Channel 00/1', '[0]', '[1]'),
    ('Channel 00/1', 'node:', 'node.foreign:'),
    ('Channel 00/1', ':1100 ', ':thread '),
])
def test_extra_foreign_record_refuses_whole_log(tmp_path, monkeypatch, record, old, new):
    from analyze_cp_p2p_benchmark import analyze

    plan = sql_capture(tmp_path, monkeypatch)
    log = tmp_path / 'profile.nccl.node.100.log'
    text = log.read_text()
    line, = (line for line in text.splitlines() if record in line)
    assert old in line
    log.write_text(text + line.replace(old, new) + '\n')
    rehash(tmp_path, log.name)
    with pytest.raises(ValueError, match='NCCL emitter for rank 0'):
        analyze(tmp_path, plan)


@pytest.mark.parametrize('fault,reason', [
    ('channel 15', 'incomplete P2P channel/connector coverage for rank 0'),
    ('15/1', 'incomplete P2P channel/connector coverage for rank 0'),
    ('all /1', 'incomplete P2P channel/connector coverage for rank 0'),
    ('declaration gap', 'incomplete channel declarations for rank 0'),
    ('inconsistent total', 'incomplete channel declarations for rank 0'),
    ('count mismatch', 'uncharacterized NCCL channel layout for rank 0'),
    ('coll mismatch', 'channel declarations disagree with coll count for rank 0'),
    ('peer layout', 'minimal channel layout mismatch for CP pair'),
])
def test_matching_mode_omissions_do_not_prove_coverage(tmp_path, monkeypatch, fault, reason):
    from analyze_cp_p2p_benchmark import analyze

    plan = sql_capture(tmp_path, monkeypatch, channels=16)
    rank = int(fault == 'peer layout')
    for mode in ('minimal', 'profile'):
        log = tmp_path / f'{mode}.nccl.node.{fixture_pid(mode, rank)}.log'
        lines = log.read_text().splitlines()
        if fault == 'peer layout':  # Eight channels instead of its peer's sixteen, but locally complete.
            lines = fixture_nccl_log(mode, rank, rank, rank ^ 1, 8).splitlines()
        elif fault == 'inconsistent total':
            lines = [line.replace('Channel 15/16', 'Channel 15/15') for line in lines]
        elif fault == 'count mismatch':
            lines = [line.replace('16 p2p channels', '8 p2p channels') for line in lines]
        elif fault == 'coll mismatch':
            lines = [line.replace('16 coll channels', '32 coll channels') for line in lines]
        elif fault == 'declaration gap':
            lines = [line for line in lines if 'Channel 08/16' not in line]
        else:
            marker = {'channel 15': 'Channel 15/', '15/1': 'Channel 15/1 ', 'all /1': '/1 :'}[fault]
            lines = [line for line in lines if not (' via ' in line and marker in line)]
        log.write_text('\n'.join(lines) + '\n')
        rehash(tmp_path, log.name)
    with pytest.raises(ValueError, match=reason):
        analyze(tmp_path, plan)


def profile_routes(lines, rank=0):
    from analyze_cp_p2p_benchmark import routes

    settings = dict(rank=rank, host='node', pid=fixture_pid('profile', rank), nvml_index=rank)
    return routes('\n'.join(lines), settings, rank ^ 1)


@pytest.mark.parametrize('replacement,reason', [
    ([], 'missing P2P channel count'),
    (['16 p2p channels, 16 p2p channels per peer'], 'invalid P2P channel count'),
    (['16 COLL CHANNELS'], 'invalid P2P channel count'),
    (['16', '16'], 'invalid P2P channel count'),  # two otherwise valid summaries
    (['016'], 'invalid P2P channel count'),
])
def test_rank_zero_requires_one_full_summary(replacement, reason):
    lines = fixture_nccl_log('profile', 0, 0, 1, 16).splitlines()
    idx, = (i for i, line in enumerate(lines) if 'coll channels' in line)
    prefix, _, summary = lines[idx].partition('NCCL INFO ')
    lines[idx:idx+1] = [prefix + 'NCCL INFO ' + (summary.replace('16', body, 1) if body.isdigit() else body)
                        for body in replacement]
    with pytest.raises(ValueError, match=reason + ' for rank 0'):
        profile_routes(lines)


@pytest.mark.parametrize('channels', [0, 12, 128])
def test_only_characterized_channel_counts(channels):
    lines = fixture_nccl_log('profile', 1, 1, 0, channels).splitlines()
    with pytest.raises(ValueError, match='uncharacterized NCCL channel layout for rank 1'):
        profile_routes(lines, rank=1)


@pytest.mark.parametrize('channels,nvls', [(1, 64), (64, 0)])
def test_channel_count_boundaries(channels, nvls):
    text = fixture_nccl_log('profile', 0, 0, 1, channels).replace(f'{channels} nvls', f'{nvls} nvls')
    assert len(profile_routes(text.splitlines())['routes']) == 2 * channels


@pytest.mark.parametrize('old,new', [('16 collnet', '0 collnet'), ('16 nvls', '65 nvls')])
def test_impossible_summary_refused_even_when_peers_and_modes_agree(tmp_path, monkeypatch, old, new):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, channels=16)
    for mode in ('minimal', 'profile'):
        for rank in (0, 1):
            log = tmp_path / f'{mode}.nccl.node.{fixture_pid(mode, rank)}.log'
            log.write_text(log.read_text().replace(old, new))
            rehash(tmp_path, log.name)
    with pytest.raises(ValueError, match='uncharacterized NCCL channel layout for rank 0'):
        analyze(tmp_path, digest)


@pytest.mark.parametrize('fault,reason', [
    ('p2p total', 'uncharacterized NCCL channel layout'),
    ('declaration', 'unexpected channel declarations'),
    ('route', 'incomplete P2P channel/connector coverage'),
    ('foreign summary fragment', 'foreign or malformed NCCL emitter'),
])
def test_local_rank_one_channel_evidence(fault, reason):
    text = fixture_nccl_log('profile', 1, 1, 0, 8)
    if fault == 'p2p total':
        text = text.replace('8 p2p channels,', '16 p2p channels,')
    elif fault == 'declaration':
        text = text.replace('8 coll channels', 'Channel 00/01 : 0 1\nnode:101:101 [1] NCCL INFO 8 coll channels')
    elif fault == 'foreign summary fragment':
        text += 'other:101:101 [1] NCCL INFO 8 COLL CHANNELS\n'
    else:
        text = '\n'.join(line for line in text.splitlines() if 'Channel 07/1 ' not in line)
    with pytest.raises(ValueError, match=reason + ' for rank 1'):
        profile_routes(text.splitlines(), rank=1)


@pytest.mark.parametrize('old,new', [
    ('comm 0xabcd', 'comm 0xdeed'), ('rank 0', 'rank 1'), ('nranks 2', 'nranks 4'),
    ('cudaDev 0', 'cudaDev 1'), ('nvmlDev 0', 'nvmlDev 1'), ('busId 4c000', 'busId 5c000'),
    ('commId 0x1000', 'commId 0x2000'),
])
def test_complete_must_identify_the_started_communicator(old, new):
    lines = fixture_nccl_log('profile', 0, 0, 1, 2).splitlines()
    changed = [line.replace(old, new) if 'Init COMPLETE' in line else line for line in lines]
    with pytest.raises(ValueError, match='NCCL Init COMPLETE identity mismatch for rank 0'):
        profile_routes(changed)


@pytest.mark.parametrize('fault,reason', [
    ('missing', 'expected one NCCL Init COMPLETE for rank 0, found 0'),
    ('duplicate', 'expected one NCCL Init COMPLETE for rank 0, found 2'),
    ('trailing junk', 'NCCL Init COMPLETE does not match rank 0'),
])
def test_complete_must_be_unique_and_well_formed(fault, reason):
    lines = fixture_nccl_log('profile', 0, 0, 1, 2).splitlines()
    idx, = (i for i, line in enumerate(lines) if 'Init COMPLETE' in line)
    if fault == 'trailing junk':
        lines[idx] += ' trailing junk'
    elif fault == 'duplicate':
        lines.append(lines[idx])
    else:
        lines.pop(idx)
    with pytest.raises(ValueError, match=reason):
        profile_routes(lines)


@pytest.mark.parametrize('record,before,reason', [
    ('Init COMPLETE', 'Init START', 'NCCL Init COMPLETE before START'),
    ('coll channels', 'Init START', 'channel summary outside NCCL initialization'),
    ('coll channels', 'Channel 00/0 ', 'channel summary outside NCCL initialization'),
    ('Channel 01/02', 'Init START', 'channel declaration outside NCCL initialization'),
    ('Channel 01/02', 'Channel 00/0 ', 'channel declaration outside NCCL initialization'),
    ('Channel 00/1 ', 'Init START', 'channel route before NCCL Init START'),
    ('Channel 00/1 ', 'Init COMPLETE', None),
    ('Destroy COMPLETE', 'Channel 01/1 ', 'channel route after NCCL Destroy COMPLETE'),
    ('Destroy COMPLETE', 'Init COMPLETE', 'duplicate or premature NCCL Destroy COMPLETE'),
])
def test_nccl_record_order(record, before, reason):
    lines = fixture_nccl_log('profile', 0, 0, 1, 2).splitlines()
    moved, = (line for line in lines if record in line)
    lines.remove(moved)
    idx, = (i for i, line in enumerate(lines) if before in line)
    lines.insert(idx, moved)
    if reason:
        with pytest.raises(ValueError, match=reason + ' for rank 0'):
            profile_routes(lines)
    else:
        assert len(profile_routes(lines)['routes']) == 4


@pytest.mark.parametrize('fault,reason', [('missing', None), ('other comm', None), ('start only', None),
                                         ('duplicate', 'duplicate or premature'), ('other bus', 'destroy identity')])
def test_nccl_teardown_identity(fault, reason):
    lines = fixture_nccl_log('profile', 0, 0, 1, 2).splitlines()
    destroy = lines.pop()
    if fault == 'other comm':
        lines.insert(1, destroy.replace('0xabcd', '0xff'))
        lines.append(destroy)
    elif fault == 'start only':
        lines.insert(-1, destroy.replace('Destroy COMPLETE', 'Destroy START'))
    elif fault == 'duplicate':
        lines.extend([destroy, destroy])
    elif fault == 'other bus':
        lines.append(destroy.replace('4c000', '5c000'))
    if reason:
        with pytest.raises(ValueError, match=reason):
            profile_routes(lines)
    else:
        assert len(profile_routes(lines)['routes']) == 4


@pytest.mark.parametrize('mechanism,reason', [
    ('P2P/direct pointer', 'channel route is not target P2P'),
    ('P2P/CUMEM/read', 'channel route is not target P2P'),
    ('P2P/IPC/read', 'channel route is not target P2P'),
    ('SHM/direct/direct', 'channel route is not target P2P'),
    ('NET/Socket/0', 'channel route is not target P2P'),
    ('P2P/IPC', 'mixed P2P transport mechanisms for rank 0'),
])
def test_one_incompatible_connector_in_both_modes(tmp_path, monkeypatch, mechanism, reason):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch)
    for mode in ('minimal', 'profile'):
        log = tmp_path / f'{mode}.nccl.node.{fixture_pid(mode, 0)}.log'
        log.write_text(log.read_text().replace('P2P/CUMEM', mechanism, 1))
        rehash(tmp_path, log.name)
    with pytest.raises(ValueError, match=reason):
        analyze(tmp_path, digest)


@pytest.mark.parametrize('ranks,reason', [((0,), 'minimal P2P transport mismatch for CP pair'), ((0, 1), None)])
def test_eight_channel_ipc_pair(tmp_path, monkeypatch, ranks, reason):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, channels=8)
    for mode in ('minimal', 'profile'):
        for rank in (0, 1):
            log = tmp_path / f'{mode}.nccl.node.{fixture_pid(mode, rank)}.log'
            text = log.read_text().replace('8 nvls', '2 nvls')
            log.write_text(text.replace('P2P/CUMEM', 'P2P/IPC') if rank in ranks else text)
            rehash(tmp_path, log.name)
    if reason:
        with pytest.raises(ValueError, match=reason):
            analyze(tmp_path, digest)
    else:
        report = analyze(tmp_path, digest)
        assert report['complete']
        for rank in ranks:
            for receipt in report['ranks'][rank].values():
                assert receipt['channel_counts'] == dict(coll=8, collnet=8, nvls=2, p2p=8, p2p_per_peer=8)
                assert receipt['p2p_channels'] == 8 and len(receipt['routes']) == 16
                assert receipt['p2p_transport'] == 'P2P/IPC'


@pytest.mark.parametrize('ranks,reason', [
    ((1,), 'profile channel layout mismatch for CP pair'),
    ((0, 1), 'unmatched minimal/profile channel layout for rank 0'),
])
def test_compare_all_summary_fields(tmp_path, monkeypatch, ranks, reason):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch)
    for rank in ranks:
        log = tmp_path / f'profile.nccl.node.{fixture_pid("profile", rank)}.log'
        log.write_text(log.read_text().replace('2 nvls channels', '0 nvls channels'))
        rehash(tmp_path, log.name)
    with pytest.raises(ValueError, match=reason):
        analyze(tmp_path, digest)


@pytest.mark.parametrize('mode', ['minimal', 'profile'])
@pytest.mark.parametrize('field,value', [('pid', None), *(('capability', cap) for cap in
                         ([8, 0], [9, False], [9, 0.0], ['9', 0], [9], [9, 0, 0], '9.0'))])
def test_registered_worker_process_and_device(tmp_path, monkeypatch, mode, field, value):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch)
    path = tmp_path / f'{mode}-7.json'
    rec = json.loads(path.read_bytes())
    rec['settings'][field] = fixture_pid(mode, 0) if field == 'pid' else value
    path.write_text(json.dumps(rec))
    rehash(tmp_path, path.name)
    reason = f'{mode} duplicate PID across ranks' if field == 'pid' else 'foreign rank, trial inventory or runtime'
    with pytest.raises(ValueError, match=reason):
        analyze(tmp_path, digest)


@pytest.mark.parametrize('mapping', [H800_0196_NVML, (2, 0, 1, 3, 4, 5, 6, 7)])
def test_nvlink_requires_mapped_peer(tmp_path, monkeypatch, mapping):
    from analyze_cp_p2p_benchmark import analyze, nvlink_pair

    plan = sql_capture(tmp_path, monkeypatch, nvml_map=mapping)
    path = tmp_path / 'inventory.json'
    inv = json.loads(path.read_bytes())
    matrix = [line.split('\t') for line in inv['topology'].splitlines()]
    gpu, peer = mapping[:2]
    matrix[1][2] = 'NV8'  # The CUDA ordinal pair (GPU0, GPU1) would pass.
    matrix[1 + gpu][1 + peer] = 'PHB'
    inv['topology'] = '\n'.join('\t'.join(row) for row in matrix)
    path.write_text(json.dumps(inv))
    assert nvlink_pair(inv['topology'], 0, 1)
    with pytest.raises(ValueError, match=f'no registered NVLink peer for GPU{gpu} to GPU{peer}'):
        analyze(tmp_path, plan)


@pytest.mark.parametrize('separator', [' ', '\t'])
def test_nvlink_columns_follow_labels(separator):
    from analyze_cp_p2p_benchmark import nvlink_pairs

    order = (7, 2, 5, 3, 1, 4, 6, 0)
    header = separator.join(f'GPU{i}' for i in order)
    rows = [separator.join([f'GPU{i}', *('X' if j == i else 'NV18' if j == (i ^ 1) else 'PHB' for j in order)])
            for i in reversed(order)]
    assert nvlink_pairs('\n'.join([header, *rows])) == {(i, i ^ 1) for i in range(8)}


@pytest.mark.parametrize('fault', ['empty peer cell', 'shifted peer cell', 'duplicate row', 'duplicate GPU column', 'duplicate NIC column',
                                   'missing row', 'extra row', 'extra GPU column', 'duplicate header',
                                   'wrong diagonal', 'reverse PHB', 'invalid NV count'])
def test_nvlink_matrix_refusals(tmp_path, monkeypatch, fault):
    from analyze_cp_p2p_benchmark import analyze

    plan = sql_capture(tmp_path, monkeypatch, nvml_map=H800_0196_NVML)
    path = tmp_path / 'inventory.json'
    inv = json.loads(path.read_bytes())
    rows = [line.split('\t') for line in inv['topology'].splitlines()]
    if fault == 'empty peer cell':
        rows[3][4] = ''  # GPU2 -> GPU3; the following GPU4 cell still says NV8.
    elif fault == 'shifted peer cell':
        rows[3][4:5] = ['NV8', 'PHB']  # An extra cell would shift a link token into the affinity suffix.
    elif fault == 'duplicate row':
        rows.append(rows[3].copy())
        rows[-1][4] = 'PHB'
    elif fault == 'duplicate GPU column':
        rows[0][4] = 'GPU2'
    elif fault == 'duplicate NIC column':
        rows[0][10] = 'NIC0'
    elif fault == 'missing row':
        rows.pop()
    elif fault == 'extra row':
        rows.append(['GPU8', *rows[-1][1:]])
    elif fault == 'extra GPU column':
        rows[0][9] = 'GPU8'
    elif fault == 'duplicate header':
        rows.append(rows[0])
    elif fault == 'wrong diagonal':
        rows[3][3] = 'NV8'
    elif fault == 'reverse PHB':
        rows[4][3] = 'PHB'
    else:
        rows[3][4] = 'NV0'
    inv['topology'] = '\n'.join('\t'.join(row) for row in rows)
    path.write_text(json.dumps(inv))
    with pytest.raises(ValueError, match='NVLink'):
        analyze(tmp_path, plan)


@pytest.mark.parametrize('modes,ranks,reason', [
    (('minimal',), (0,), 'minimal NCCL busIds'), (('profile',), (0,), 'profile NCCL busIds'),
    (('profile',), (0, 1), 'unmatched minimal/profile NCCL busId'),
    (('minimal', 'profile'), (0, 1), 'TARGET_INFO_GPU UUID/busLocation'),
])
def test_nccl_bus_placement(tmp_path, monkeypatch, modes, ranks, reason):
    from analyze_cp_p2p_benchmark import analyze, ProfileIdentityError

    digest = sql_capture(tmp_path, monkeypatch)
    for mode in modes:
        for rank in ranks:
            log = tmp_path / f'{mode}.nccl.node.{fixture_pid(mode, rank)}.log'
            log.write_text(log.read_text().replace(f'busId {0x4c+rank:x}000', f'busId {0x4c+(rank^1):x}000'))
            rehash(tmp_path, log.name)
    with pytest.raises(ProfileIdentityError, match=reason):
        analyze(tmp_path, digest)


@pytest.mark.parametrize('mutation,reason', [
    ('drop table TARGET_INFO_GPU', 'cannot read'),
    ("delete from TARGET_INFO_GPU where uuid='ID2'", 'UUID/busLocation'),
    ("insert into TARGET_INFO_GPU select * from TARGET_INFO_GPU where uuid='ID2'", 'duplicate'),
    ("insert into TARGET_INFO_GPU(id,name,uuid,busLocation) values (99,'H800',' gpu-id2 ','0000:f7:00.0')", 'duplicate'),
    ("insert into TARGET_INFO_GPU(id,name,uuid,busLocation) values (99,'H800','other','0000:4e:00.0')", 'duplicate'),
    ("update TARGET_INFO_GPU set uuid=null where uuid='ID2'", 'empty or duplicate'),
    *[(f"update TARGET_INFO_GPU set busLocation={location} where uuid='ID2'", 'invalid TARGET_INFO_GPU busLocation')
      for location in ("'4e000'", "'0000:4e:20.0'", "'0000:4e:00.8'", 'null')],
])
def test_nsight_bus_identity_is_fatal(tmp_path, monkeypatch, mutation, reason):
    from analyze_cp_p2p_benchmark import analyze, ProfileIdentityError

    digest = sql_capture(tmp_path, monkeypatch, nvml_map=H800_0196_NVML)
    path = tmp_path / 'rank0.sqlite'
    with sqlite3.connect(path) as db:
        db.execute(mutation)
    db.close()
    rehash(tmp_path, path.name)
    with pytest.raises(ProfileIdentityError, match=reason):
        analyze(tmp_path, digest)


def test_nsight_pci_domain_device_and_function():
    from analyze_cp_p2p_benchmark import verify_profile_bus

    with sqlite3.connect(':memory:') as db:
        db.execute('create table TARGET_INFO_GPU(uuid,busLocation)')
        db.execute("insert into TARGET_INFO_GPU values ('GPU-ABC','000A:B0:1F.7')")
        verify_profile_bus(db, dict(rank=0, uuid='abc', bus_id=0xab01f7))
    db.close()


@pytest.mark.parametrize('index', [' 1 ', '0_1', '01'])
def test_nvml_index_decimal_spelling(index):
    from analyze_cp_p2p_benchmark import nvml_by_uuid

    cards = [f'{index if r == 1 else r},H800,GPU-id{r},0x232410DE,fixture' for r in range(8)]
    if index == ' 1 ':
        assert nvml_by_uuid(cards)['id1'] == 1
    else:
        with pytest.raises(ValueError, match='invalid NVML card index'):
            nvml_by_uuid(cards)


@pytest.mark.parametrize('card,reason', [
    ('1,H800,GPU-id0,0x232410DE,fixture', 'NVML card indices'),
    ('8,H800,GPU-id0,0x232410DE,fixture', 'NVML card indices'),
    ('two,H800,GPU-id0,0x232410DE,fixture', 'invalid NVML card index'),
    ('0,H800,GPU-other,0x232410DE,fixture', 'unmatched minimal/profile device or placement'),
    ('0,H800, ID1 ,0x232410DE,fixture', 'duplicate NVML card UUID'),
    ('0,H800,Gpu-,0x232410DE,fixture', 'empty or duplicate NVML card UUID'),
    ('0,H800,GPU-id0,0x00000000,fixture', 'NVML card model or PCI ID'),
    ('0,H100,GPU-id0,0x232410DE,fixture', 'NVML card model or PCI ID'),
    ('0,H800,GPU-id0,0x232410DE', 'invalid NVML card record'),
])
def test_nvml_card_inventory_refusals(tmp_path, monkeypatch, card, reason):
    from analyze_cp_p2p_benchmark import analyze

    plan = sql_capture(tmp_path, monkeypatch, nvml_map=H800_0196_NVML)
    path = tmp_path / 'inventory.json'
    inv = json.loads(path.read_bytes())
    inv['cards'][0] = card
    path.write_text(json.dumps(inv))
    with pytest.raises(ValueError, match=reason):
        analyze(tmp_path, plan)


@pytest.mark.parametrize('modes,reason', [
    (('minimal',), 'unmatched minimal/profile device or placement'),
    (('minimal', 'profile'), 'mixed node, time namespace, runtime or GPU placement'),
])
def test_rank_uuid_placement_refusals(tmp_path, monkeypatch, modes, reason):
    from analyze_cp_p2p_benchmark import analyze

    plan = sql_capture(tmp_path, monkeypatch, nvml_map=H800_0196_NVML)
    for mode in modes:
        path = tmp_path / f'{mode}-0.json'
        rec = json.loads(path.read_bytes())
        rec['settings']['uuid'] = f'id{H800_0196_NVML[1]}'
        path.write_text(json.dumps(rec))
        rehash(tmp_path, path.name)
    with pytest.raises(ValueError, match=reason):
        analyze(tmp_path, plan)


@pytest.mark.parametrize(
    'missing,reason', [('minimal', 'missing minimal rank record'), ('sqlite', 'missing SQLite scope slot'),
                       ('null', 'duplicate or invalid NVTX scope'), ('string', 'duplicate or invalid NVTX scope'),
                       ('inverted', 'duplicate or invalid NVTX scope'), ('duplicate', 'duplicate or invalid NVTX scope')]
)
def test_missing_wave_preserved(tmp_path, monkeypatch, missing, reason):
    from analyze_cp_p2p_benchmark import analyze

    plan = sql_capture(tmp_path, monkeypatch, two_waves=True)
    before = analyze(tmp_path, plan)
    assert before['complete']
    if missing == 'minimal':
        f = tmp_path / 'minimal-3.json'
        rec = json.loads(f.read_bytes())
        del rec['waves']['0']
        f.write_text(json.dumps(rec))
    else:
        f = tmp_path / 'rank3.sqlite'
        with sqlite3.connect(f) as db:
            if missing == 'sqlite':
                db.execute("delete from NVTX_EVENTS where text like 't05:3:0:%'")
            elif missing == 'duplicate':
                db.execute("insert into NVTX_EVENTS select * from NVTX_EVENTS where text='t05:3:0:issue.recv'")
            else:
                db.execute("update NVTX_EVENTS set end=? where text='t05:3:0:consume'",
                           ({'null': None, 'string': 'incomplete', 'inverted': 1}[missing],))
    rehash(tmp_path, f.name)
    out = analyze(tmp_path, plan)
    bad, good = out['waves']
    assert bad['wave_id'] == 0 and bad['incomplete'] and 'r3: ' + reason in bad['rejected']
    assert not out['complete']
    if missing == 'minimal':  # no end time with which to verify the next receipt
        assert good['incomplete'] and 'minimal chronology' in good['rejected'] and not out['directed']['trials']
    else:
        assert good == before['waves'][1] and out['directed']['trials'] == good['rows']
    with pytest.raises(screen.MissingBound, match='complete matched'):
        screen.transport(out)


@pytest.mark.parametrize('stratum', p.REGIMES)
@pytest.mark.parametrize(
    'fault', [None, 'missing record', 'missing wait', 'foreign wait', 'wrong event', 'other work']
)
def test_owned_prerequisites(stratum, fault):
    from cp_p2p_profile import Profile
    from late_peer_profile import Missing

    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, fault='other work' if fault == 'other work' else None,
                             rank=0, raw_only=True, stratum=stratum, nccl_pairs=True)
        if fault == 'foreign wait':
            db.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set streamId=13 where correlationId=264')
        if fault in ('missing record', 'missing wait'):
            corr = (246 if fault == 'missing record' else 250) + (8 if stratum in (p.C, p.D) else 0)
            db.execute('delete from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=?', (corr,))
        if fault == 'wrong event':
            db.execute('alter table CUPTI_ACTIVITY_KIND_CUDA_EVENT add column eventId')
            db.execute('update CUPTI_ACTIVITY_KIND_CUDA_EVENT set eventId=999 where correlationId=246')
        prof = Profile(db, dict(rank=0, pid=100, tid=100, resolution_ns=1))
        if fault:
            with pytest.raises((ValueError, Missing), match='c10d|PG wait|unrelated activity'):
                prof.endpoint(0, raw, stratum)
        else:
            ep = prof.endpoint(0, raw, stratum)
            assert len(ep['dependency']) == (2 if stratum in (p.C, p.D) else 1)
            assert len(ep['nccl_internal_dependencies']) == 1


@pytest.mark.parametrize('stratum', [p.B, p.D])
def test_late_host_and_late_fourth_pair(stratum):
    from cp_p2p_profile import Profile

    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, rank=0, raw_only=True, stratum=stratum, nccl_pairs=True)
        for name, start, end in [
            ('group_end', 260, 5020),
            ('post', 240, 5030),
            ('wait', 5040, 5050),
            ('consume', 5060, 5070),
        ]:
            db.execute('update NVTX_EVENTS set start=?,end=? where text=?', (start, end, 't05:0:0:' + name))
        for corr, a, b in [(388, 5041, 5043), (405, 5061, 5063)]:
            db.execute(
                'update CUPTI_ACTIVITY_KIND_RUNTIME set start=?,end=? where correlationId=?', (a, b, corr)
            )
        if stratum == p.D:  # Two kernels required for this batch, both on the PG stream.
            db.execute('update CUPTI_ACTIVITY_KIND_KERNEL set end=1300 where correlationId=270')
            db.execute(
                'insert into CUPTI_ACTIVITY_KIND_KERNEL select 1400,5000,streamId,globalPid,285,shortName,deviceId,contextId from CUPTI_ACTIVITY_KIND_KERNEL where correlationId=270'
            )
            db.execute(
                'insert into CUPTI_ACTIVITY_KIND_RUNTIME select 285,287,globalTid,285,nameId,0 from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=270'
            )
        ep = Profile(db, dict(rank=0, pid=100, tid=100, resolution_ns=1)).endpoint(0, raw, stratum)
        assert p.service_interval([ep['post']] * 2, ep['release'])['lower_ns'] > 0
        assert (
            ep['post'][1] == max(start for start, end in ep['device']) < ep['post_upper_witness_ns']['host']
        )
        rows = [
            dict(
                stratum=stratum,
                wave_id=0,
                src=src,
                dst=src ^ 1,
                group=list(pair),
                post_bounds_ns=[ep['post']] * 2,
                release_bounds_ns=ep['release'],
                device_intervals_ns=[ep['device']] * 2,
            )
            for pair in p.PAIRS
            for src in (pair if stratum == p.D else pair[:1])
        ]
        assert p.simultaneous(rows, stratum)
        for row in rows:
            if row['group'] == [6, 7]:
                row['post_bounds_ns'] = [[n + 10000 for n in ep['post']]] * 2
                row['release_bounds_ns'] = [n + 10000 for n in ep['release']]
        with pytest.raises(ValueError, match='late pair'):
            p.simultaneous(rows, stratum)


@pytest.mark.parametrize(
    'lo,hi,verdict',
    [
        (200.2, 210.21, 'within'),
        (1, 1.05, 'within'),
        (100, 105, 'within'),
        (200.2, 210.20, 'within'),
        (200.2, 210.22, 'exceeds'),
    ],
)
def test_exact_width(lo, hi, verdict):
    assert screen.spending_width([lo, hi], [], 'H800_SXM', p.CASE)['width_verdict'] == verdict


def put(directory, name, data):
    path = directory / name
    path.write_text(json.dumps(data))
    return dict(path=name, sha256=screen.sha256(path))


def test_relabelled_graph_is_structural(tmp_path):
    from target_timing_cases import training_arguments

    directory = Path(os.getenv('T05_RELEASED_TRACES', '/data/ycfeng/tmp/cp2-pp4-gpu-1126'))
    case = screen.get_case(p.CASE)
    rows = []
    for rank in range(8):
        original = directory / f'structural_rank{rank}.txt'
        (tmp_path / f'rank{rank}.txt').symlink_to(original)
        raw = json.loads((directory / f'structural_rank{rank}.json').read_bytes())
        raw.update(
            case=p.CASE,
            arguments=training_arguments(case, None),
            attention_setting=dict(environment='0', torch_deterministic=False, modules=[True] * 8),
        )
        ref = put(tmp_path, f'rank{rank}.json', raw)
        rows.append(dict(rank=rank, trace_sha256=screen.sha256(original), report_sha256=ref['sha256']))
    index = dict(case=p.CASE, domain='H800_SXM', ranks=rows)
    put(tmp_path, 'index', index)
    run = screen.graph_from_capture(tmp_path, tmp_path, tmp_path / 'index')
    verdict = screen.spending_width([100, 103], [], 'H800_SXM', run.graph_case)
    assert run.capture_release_sha256 is None and verdict['conditional_width'] == 0.03
    assert verdict['width'] is None and verdict['width_verdict'] == 'unknown'
    put(tmp_path, 'index', dict(index, release=put(tmp_path, 'fake-release', {'passed': True})))
    with pytest.raises(ValueError, match='no independently approved'):
        screen.graph_from_capture(tmp_path, tmp_path, tmp_path / 'index')


@pytest.mark.parametrize(
    'fault',
    [
        'unapproved',
        'broader-skew-scope',
        'empty',
        'unrelated',
        'wrong-case',
        'wrong-axis',
        'wrong-domain',
        'wrong-units',
        'wrong-values',
        'reused',
        None,
    ],
)
def test_axis_approval_reopens_scoped_producer(tmp_path, monkeypatch, fault):
    import t05_spending_evidence as ev

    # Synthetic reviewer pin only inside this test. No acquisition or scheduler
    # is mocked into a measured width; stop at admission of the joint alternatives.
    bounds = all_bounds()
    bounds['traffic_residual_ms'] = [0, 0]
    analysis = put(tmp_path, 'analysis', {'domain': 'H800_SXM'})
    index = dict(analysis_sha256=analysis['sha256'])
    tail = dict(registration='a' * 64, stratum=p.C, pair=[0, 1], signed_skew_ns=[900, 1100])
    manifest = dict(format='t05-approved-bounds-v1', case=p.CASE, domain='H800_SXM', axes={})
    for axis, units in ev.AXES.items():
        values = bounds[axis]
        scope = f'all registered {axis} alternatives'
        receipt = dict(
            format='t05-axis-producer-v1',
            case=p.CASE,
            domain='H800_SXM',
            axis=axis,
            units=units,
            scope=scope,
            producer='unit fixture',
            values=values,
            sources=[put(tmp_path, axis + '.source', {'sample': axis})],
        )
        if axis == 'traffic_residual_ms':
            receipt['unmatched_skew_coverage'] = [tail]
            for failure, key, replacement in [
                ('wrong-case', 'case', 'default'),
                ('wrong-axis', 'axis', 'device_ms'),
                ('wrong-domain', 'domain', 'cpu-contract'),
                ('wrong-units', 'units', 'ns'),
                ('wrong-values', 'values', [-1, 1]),
            ]:
                if fault == failure:
                    receipt[key] = replacement
        producer = put(tmp_path, axis + '.producer', receipt)
        if axis == 'traffic_residual_ms':
            if fault == 'empty':
                (tmp_path / producer['path']).write_bytes(b'')
                producer['sha256'] = screen.sha256(tmp_path / producer['path'])
            if fault == 'unrelated':
                producer = put(tmp_path, 'other', {'measured': True})
            if fault == 'reused':
                producer = manifest['axes']['issue_ms']['producer']
        index[axis] = put(
            tmp_path,
            axis,
            dict(
                case=p.CASE,
                domain='H800_SXM',
                purpose=bounds['purpose'],
                axis=axis,
                measured=True,
                values=values,
                evidence=[producer],
            ),
        )
        manifest['axes'][axis] = dict(axis_sha256=index[axis]['sha256'], producer=producer, scope=scope)
    manifest['axes']['traffic_residual_ms']['unmatched_skew_coverage'] = [
        dict(tail, signed_skew_ns=[0, 1100]) if fault == 'broader-skew-scope' else tail]
    ref = index['bounds_approval'] = put(tmp_path, 'manifest', manifest)
    if fault != 'unapproved':
        monkeypatch.setattr(approvals, 'BOUNDS_APPROVALS', frozenset([ref['sha256']]))
    put(tmp_path, 'index', index)
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'screen',
            '--analysis',
            str(tmp_path / 'analysis'),
            '--bounds',
            str(tmp_path / 'index'),
            '--traces',
            str(tmp_path),
            '--output',
            str(tmp_path / 'out'),
        ],
    )
    monkeypatch.setattr(screen, 'reopen_analysis', lambda *args: None)
    admitted = []

    def stop(report, data, run):
        assert data._traffic_coverage == (('a' * 64, p.C, (0, 1), 900, 1100),)
        admitted.extend(screen.alternatives(data.values()))
        raise ValueError('fixture ends before scheduling')

    monkeypatch.setattr(screen, 'graph_from_capture', lambda *args: None)
    monkeypatch.setattr(screen, 'evaluate', stop)
    assert screen.main() == 2
    verdict = json.loads((tmp_path / 'out').read_bytes())
    assert verdict['width_verdict'] == 'unknown' and verdict['width'] is None
    assert bool(admitted) is (fault is None)
    if fault:
        assert any('producer' in s or 'approved' in s or 'evidence' in s for s in verdict['missing_bounds'])


def test_pp4_post_lag_and_semantic_consumers(tmp_path):
    run = screen.graph_from_capture(
        Path(os.getenv('T05_RELEASED_TRACES', '/data/ycfeng/tmp/cp2-pp4-gpu-1126')), tmp_path
    )
    device, issue, _, lane = next(screen.alternatives(all_bounds()))
    prices = screen.transport(acquisition())[p.A]['prices']['median']
    for partial_hold in (False, True):
        times = []
        for lag in (0.0, 0.15):
            b = screen.ScreenBudget(
                device | issue,
                {},
                dict(lane, peer_holds=dict(partial_start=partial_hold, drain_return=False)),
                prices,
                'cpu-contract',
            )
            b.lag, b.group_delta, b.probe, b.epsilon = [lag] * 8, None, set(), 0.02
            sim = run(b)
            edges = sim['attention']['transfers']
            n = {n['id']: n for n in sim['attention']['nodes']}
            view = screen.boundary(sim, edges[0])
            assert view['consumer_id'].endswith('/inv0/block1/partial_attention')
            local = n[view['consumer_id'].replace('/block1/', '/block0/')]
            assert view['policy_held_local'] == (
                [dict(id=local['id'], start_ms=local['ready_ms'], exposed_wait_ms=local['exposed_wait_ms'])]
                if partial_hold
                else []
            )
            times.append((local['ready_ms'], view['release_ms'], view['first_use_ms']))
            for rnd in (0, 1):
                edge = next(
                    e
                    for e in edges
                    if e['endpoints'][1]['launch']['pass'] == 'backward'
                    and int(e['endpoints'][1]['launch']['round']) == rnd
                    and int(e['endpoints'][1]['launch']['invocation']) == 1
                )
                v = screen.boundary(sim, edge)
                assert (
                    v['consumer_id'].endswith(f'/inv1/block{rnd}/correction') and not v['policy_held_local']
                )
        assert tuple(b - a for a, b in zip(*times)) == pytest.approx(
            (0.15 if partial_hold else 0.0, 0.15, 0.15)
        )


@pytest.mark.parametrize('fault', [None, 'sqlite', 'inventory', 'child', 'gpu-query', 'topology', 'nsys-version', 'nsys-help'])
def test_local_profile_export_and_publish(tmp_path, monkeypatch, fault):
    import run_cp_p2p_benchmark as worker
    from analyze_cp_p2p_benchmark import nvlink_pair

    cloud, local = tmp_path / 'cloud', tmp_path / 'worker-temp'
    local.mkdir()
    monkeypatch.setenv('TMPDIR', str(local))
    monkeypatch.setenv('KUBEBRAIN_NODE_NAME', 'fixture')
    plan = dict(
        marker='test',
        cloud_directory=str(cloud),
        modes=['minimal', 'profile'],
        transport_policy=p.TARGET_TRANSPORT,
    )
    ref = put(tmp_path, 'registration', plan)
    monkeypatch.setattr(worker, 'plan', lambda marker: plan)
    topology = fixture_topology().replace('NV8', '\x1b[1mNV8\x1b[0m').replace('\n', '\r\n').encode()
    tools = tmp_path / 'bin'
    tools.mkdir()
    (tools / 'matrix').write_bytes(topology)
    (tools / 'cards').write_text('\n'.join(f'{i},H800,uuid{i},0x232410DE,driver' for i in range(8)))
    for tool, select in [('nvidia-smi', 'if [ "$1" = topo ]; then op=topology; else op=gpu-query; fi'),
                         ('nsys', 'if [ "$1" = --version ]; then op=nsys-version; else op=nsys-help; fi')]:
        exe = tools / tool
        exe.write_text('#!/bin/sh\n' + select + '''
if [ "$op" = "$FAIL_DISCOVERY" ]; then echo "$op stdout"; echo "$op stderr" >&2; exit 27; fi
case "$op" in
  gpu-query) cat "$(dirname "$0")/cards";;
  topology) cat "$(dirname "$0")/matrix";;
  *) echo fixture;;
esac
''')
        exe.chmod(0o700)
    monkeypatch.setenv('PATH', str(tools) + os.pathsep + os.environ['PATH'])
    monkeypatch.setenv('FAIL_DISCOVERY', fault or '')
    real_run = subprocess.run
    staged = {}

    def fake_run(cmd, **kwargs):
        if cmd[0] == 'nvidia-smi' or (cmd[0] == 'nsys' and cmd[1] != 'export'):
            return real_run(cmd, **kwargs)
        stage = Path(kwargs['env']['TMPDIR'])
        assert (
            stage.parent == local
            and not cloud.is_relative_to(stage)
            and not (cloud / 'inventory.json').exists()
        )
        if cmd[0] == 'nsys':
            rep = Path(cmd[-1])
            sql = Path(cmd[-2].split('=', 1)[1])
            assert cmd[:3] == ['nsys', 'export', '--type=sqlite'] and rep.parent == sql.parent == stage
            with sqlite3.connect(sql) as db:
                db.execute('create table StringIds(id)')
            staged[sql.name] = screen.sha256(sql)
        else:
            mode = cmd[-2]
            if fault == 'child' and mode == 'profile':
                kwargs['stdout'].write('rank 7 capture failure: diagnostic detail\n')
                raise subprocess.CalledProcessError(27, cmd)
            assert Path(cmd[-3]) == stage
            if mode == 'profile':
                assert '--output=' + str(stage / 'rank%q{RANK}') in cmd
            for r in range(8):
                put(stage, f'{mode}-{r}.json', dict(settings=dict(pid=100 + r)))
                (stage / f'{mode}.nccl.node.{100 + r}.log').write_text('log')
                if mode == 'profile':
                    f = stage / f'rank{r}.nsys-rep'
                    f.write_bytes(f'report {r}'.encode())
                    staged[f.name] = screen.sha256(f)

    monkeypatch.setattr(subprocess, 'run', fake_run)
    if fault in ('inventory', 'sqlite'):
        copy = worker.shutil.copyfileobj

        def bad_copy(src, dst, **kw):
            copy(src, dst, **kw)
            if dst.name.endswith('.sqlite' if fault == 'sqlite' else '/inventory.pending'):
                dst.write(b'corrupted')

        monkeypatch.setattr(worker.shutil, 'copyfileobj', bad_copy)
    if fault:
        discovery = fault in ('gpu-query', 'topology', 'nsys-version', 'nsys-help')
        expected = subprocess.CalledProcessError if fault == 'child' else ValueError
        reason = f'{fault} stderr' if discovery else 'diagnostic detail' if fault == 'child' else 'checksum mismatch'
        with pytest.raises(expected, match=reason) as ex:
            worker.run(tmp_path / 'registration', ref['sha256'])
        assert not (cloud / 'inventory.json').exists()
        stage, = local.iterdir()
        status = json.loads((cloud / 'failure/failure.json').read_text())
        assert status == json.loads((stage / 'failure.json').read_text())
        assert Path(status['local_stage']) == stage and str(stage) in str(ex.value)
        if discovery:
            assert status['returncode'] == ex.value.returncode == 27
            assert status['stdout_tail'] == fault + ' stdout\n' and status['stderr_tail'] == fault + ' stderr\n'
            assert status['command'] == {
                'gpu-query': ['nvidia-smi', '--query-gpu=index,name,uuid,pci.device_id,driver_version', '--format=csv,noheader'],
                'topology': ['nvidia-smi', 'topo', '-m'], 'nsys-version': ['nsys', '--version'],
                'nsys-help': ['nsys', 'profile', '--help'],
            }[fault]
            log = Path(status['log'])
            assert log.parent == stage
            data = log.read_bytes()
            assert data == (cloud / 'failure' / log.name).read_bytes()
            assert status['stdout_tail'].encode() in data and status['stderr_tail'].encode() in data
        elif fault == 'child':
            assert ex.value.returncode == status['returncode'] == 27
            assert 'diagnostic detail' in (cloud / 'failure/profile.log').read_text()
            assert (stage / 'minimal-7.json').is_file()
        else:
            assert len(staged) == 16 and all(screen.sha256(stage / f) == h for f, h in staged.items())
            assert 'checksum mismatch' in status['error']
    else:
        worker.run(tmp_path / 'registration', ref['sha256'])
        assert not list(local.iterdir())
        inventory = json.loads((cloud / 'inventory.json').read_bytes())
        stored = inventory['topology']
        assert stored.encode('utf-8') == topology and all(nvlink_pair(stored, rank) for rank in (0, 1))
        assert not nvlink_pair(stored.replace('NV8', 'PHB'), 0)
        files = inventory['files']
        assert len(staged) == 16 and len(files) == 51 and staged.items() <= files.items()
        assert all(screen.sha256(cloud / name) == digest for name, digest in files.items())


def test_native_transport_observes_libc_override():
    # Isolate libc's environment from the test runner. os.environ alone misses
    # overrides loaded by C libraries after Python starts.
    cmd = """import ctypes, os
from cp_p2p_benchmark import native_nccl_environment, checked_launch_environment
ctypes.CDLL(None).setenv(b'NCCL_P2P_DISABLE', b'1', 1)
assert 'NCCL_P2P_DISABLE' not in os.environ
assert native_nccl_environment()['NCCL_P2P_DISABLE'] == '1'
key = 'TORCH_NCCL_USE_COMM_NONBLOCKING'
os.environ[key] = '0'
assert checked_launch_environment() == {key: '0'}
ctypes.CDLL(None).setenv(key.encode(), b'1', 1)
assert os.environ[key] == '0'
try:
    checked_launch_environment()
except ValueError as exc:
    assert 'launch mode' in str(exc)
else:
    raise AssertionError('accepted libc communicator override')
"""
    subprocess.run(
        [sys.executable, '-B', '-c', cmd],
        cwd=H,  # The isolated interpreter must be able to import the benchmark script.
        env={k: v for k, v in os.environ.items() if k != 'NCCL_P2P_DISABLE'},
        check=True,
    )


@pytest.mark.parametrize('fault', [None, 'foreign qualification', 'relabelled sidecar', 'foreign source',
                                   'altered recipe', 'missing field', 'nonzero exit', 'rank hashes',
                                   'rank count', 'rank IDs', 'command count', 'command order'])
def test_original_capture_receipt(tmp_path, monkeypatch, fault):
    """Exercise the independent release join without promoting a real graph or timing."""
    import t05_spending_evidence as ev
    from target_timing_cases import training_arguments

    case = screen.get_case(p.CASE)
    argv = training_arguments(case, None)
    sources = {'fixture-recorder': 'a' * 64}
    qual = put(
        tmp_path,
        'qualification',
        dict(
            case='default' if fault == 'foreign qualification' else p.CASE,
            passed=True,
            execution_completed=True,
            world_size=8,
            arguments=argv,
            target_commit='fixture',
            source_sha256=sources,
        ),
    )
    plan = dict(
        case=p.CASE,
        target_commit='fixture',
        configuration_sha256=screen.sha256(case.configuration),
        commands=[dict(case=p.CASE, training_arguments=argv)],
        source_sha256=sources,
        qualification_sha256=qual['sha256'],
    )
    ranks, sidecars = [], {}
    for r in range(8):
        ref = put(
            tmp_path,
            f'r{r}',
            dict(
                rank=r,
                case=p.CASE,
                source_sha256={'fixture-recorder': 'b' * 64} if fault == 'foreign source' else sources,
            ),
        )
        sidecars[r] = tmp_path / ref['path']
        ranks.append(dict(rank=r, trace_sha256='f' * 64, report_sha256=ref['sha256']))
    if fault == 'command order':
        plan['commands'].append(dict(plan['commands'][0], tag='next'))
    commands = [dict(c, returncode=0, ranks=[dict(r) for r in ranks]) for c in plan['commands']]
    if fault == 'altered recipe':
        commands[0]['training_arguments'] = argv + ['--altered']
    elif fault == 'missing field':
        del commands[0]['training_arguments']
    elif fault == 'nonzero exit':
        commands[0]['returncode'] = 27
    elif fault == 'rank hashes':
        commands[0]['ranks'][0]['trace_sha256'] = '0' * 64
    elif fault == 'rank IDs':
        commands[0]['ranks'][7]['rank'] = 6
    elif fault == 'rank count':
        commands[0]['ranks'].pop()
    elif fault == 'command count':
        commands.clear()
    elif fault == 'command order':
        commands.reverse()
    business = put(
        tmp_path,
        'business',
        dict(
            plan,
            commands=commands,
            execution_completed=True,
            source_hashes_unchanged=True,
            configuration_report_sha256=qual['sha256'],
            ranks=ranks,
        ),
    )
    verified = put(
        tmp_path,
        'verified',
        dict(
            passed=True,
            business_sha256=business['sha256'],
            release_evidence=dict(
                live_phase='Succeeded', owner_exit_code=0, source_mount_verified=True, image_verified=True
            ),
        ),
    )
    release = put(
        tmp_path,
        'release',
        dict(
            format='t05-deterministic-capture-v1',
            case=p.CASE,
            domain='H800_SXM',
            plan=put(tmp_path, 'plan', plan),
            qualification=qual,
            business=business,
            verified=verified,
        ),
    )
    monkeypatch.setattr(approvals, 'CAPTURE_RELEASES', frozenset([release['sha256']]))
    if fault == 'relabelled sidecar':
        ranks[7]['report_sha256'] = '0' * 64
    if fault:
        with pytest.raises(ValueError, match='qualification|rank bytes|producer|recipe|command'):
            ev.deterministic_capture(tmp_path, release, case, ranks, sidecars)
    else:
        assert ev.deterministic_capture(tmp_path, release, case, ranks, sidecars) == release['sha256']


def test_decorated_nvlink_topology(tmp_path, monkeypatch):
    from analyze_cp_p2p_benchmark import analyze, nvlink_pair
    from target_dense_timing_matrix import TASK

    archive = TASK / 'target_dense_te_cp2_late_peer_profiles_20261126latepeer01.json'
    topo = json.loads(archive.read_bytes())['topology']
    assert '\x1b[4m' in topo
    with pytest.raises(ValueError, match='NVLink topology header'):
        nvlink_pair(topo, 0)  # This real capture exposed only four GPU columns.
    plan = sql_capture(tmp_path, monkeypatch)
    f = tmp_path / 'inventory.json'
    inv = json.loads(f.read_bytes())
    assert '\x1b[4m' in inv['topology'] and all(nvlink_pair(inv['topology'], rank) for rank in range(8))
    assert analyze(tmp_path, plan)['complete'] and json.loads(f.read_bytes())['topology'] == inv['topology']
    inv['topology'] = inv['topology'].replace('GPU0\t X \tNV8', 'GPU0\t X \tPHB')
    f.write_text(json.dumps(inv))
    with pytest.raises(ValueError, match='no registered NVLink peer for GPU0'):
        analyze(tmp_path, plan)


@pytest.mark.parametrize('fault', ['foreign-tid', 'runtime'])
def test_fatal_capture_identity(tmp_path, monkeypatch, fault):
    from analyze_cp_p2p_benchmark import analyze

    plan = sql_capture(tmp_path, monkeypatch, two_waves=True)
    if fault == 'foreign-tid':
        f = tmp_path / 'rank3.sqlite'
        with sqlite3.connect(f) as db:
            db.execute("update NVTX_EVENTS set globalTid=globalTid+1,end=null where text='t05:3:0:consume'")
    else:
        f = tmp_path / 'minimal-4.json'
        rec = json.loads(f.read_bytes())
        rec['settings']['torch'] = 'different'
        f.write_text(json.dumps(rec))
    rehash(tmp_path, f.name)
    with pytest.raises(ValueError, match='process/thread|mixed node'):
        analyze(tmp_path, plan)


@pytest.mark.parametrize('stratum', p.REGIMES)
@pytest.mark.parametrize('thread,stream', [(0, 22), (1, 22), (1, 7), (1, 13), (1, 44), (0, 99), (1, 99)])
def test_wait_submitter_and_stream(stratum, thread, stream):
    from cp_p2p_profile import Profile

    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, rank=0, raw_only=True, stratum=stratum, nccl_pairs=True)
        pid = 100 << 24
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(266,267,?,266,3,0)', (pid + 100 + thread,))
        db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(1,999,?,?,266)', (stream, pid))
        profile = Profile(db, dict(rank=0, pid=100, tid=100, resolution_ns=1))
        if stream == 99:
            ep = profile.endpoint(0, raw, stratum)
            assert len(ep['nccl_internal_dependencies']) == len(ep['nccl_finish']['waits']) == 1
        else:
            with pytest.raises(ValueError, match='PG wait|unexplained wait'):
                profile.endpoint(0, raw, stratum)


@pytest.mark.parametrize('at', [248, 391])
def test_unrelated_issuer_wait_inside_owned_scope(at):
    from cp_p2p_profile import Profile

    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, rank=0, raw_only=True, nccl_pairs=True)
        pid = 100 << 24
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,3,0)', (at, at+1, pid+100, at))
        db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(1,999,99,?,?)', (pid, at))
        ep = Profile(db, dict(rank=0, pid=100, tid=100, resolution_ns=1)).endpoint(0, raw)
        assert ep['dependency'][0][1]['corr'] == 250 and ep['completion']['wait']['call']['corr'] == 388


@pytest.mark.parametrize('fault', [None, 'wrong finish', 'missing finish record', 'missing prepare',
                                   'missing finish wait', 'no pairs', 'wrong Work'])
@pytest.mark.parametrize('explicit_ids', [False, True])
def test_local_event_pairs(explicit_ids, fault):
    from cp_p2p_profile import Profile
    from late_peer_profile import Missing

    pid = 100 << 24
    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, rank=0, raw_only=True, nccl_pairs=fault != 'no pairs')
        if explicit_ids:
            db.execute('alter table CUPTI_ACTIVITY_KIND_CUDA_EVENT add column eventId')
            db.execute('update CUPTI_ACTIVITY_KIND_CUDA_EVENT set eventId=3 where correlationId in (261,291)')
        if fault in ('missing finish record', 'missing prepare', 'missing finish wait'):
            corr = {'missing finish record': 291, 'missing prepare': 261, 'missing finish wait': 294}[fault]
            for table in ('RUNTIME', 'CUDA_EVENT', 'SYNCHRONIZATION'):
                db.execute(f'delete from CUPTI_ACTIVITY_KIND_{table} where correlationId=?', (corr,))
        if fault == 'wrong finish':
            db.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set eventId=999 where correlationId=294')
        if fault == 'wrong Work' and explicit_ids:
            db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,0,22,?,310,998)', (pid,))
        profile = Profile(db, dict(rank=0, pid=100, tid=100, resolution_ns=1))
        if not fault or (not explicit_ids and fault == 'wrong Work'):
            assert profile.endpoint(0, raw)['completion']['wait']['event'] == 2
        else:
            with pytest.raises((ValueError, Missing), match='NCCL|grouped Work record'):
                profile.endpoint(0, raw)


@pytest.mark.parametrize('fault', ['replace', 'extra', 'ambiguous', 'excess SendRecv', 'duplicate launch'])
def test_attribution_requires_matched_sendrecv(fault):
    from cp_p2p_profile import Profile

    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, rank=0, raw_only=True, nccl_pairs=True)
        name = 'ncclDevKernel_AllReduce_Sum_f32_RING_LL'
        if fault in ('replace', 'ambiguous'):
            db.execute('update StringIds set value=? where id=4', (name if fault == 'replace' else 'ncclKernel',))
        else:
            db.execute('insert into StringIds values(8,?)', (name,))
            db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME select 285,287,globalTid,285,nameId,0 '
                       'from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=270')
            db.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL select 5001,5060,streamId,globalPid,?,?,deviceId,contextId '
                       'from CUPTI_ACTIVITY_KIND_KERNEL where correlationId=270',
                       (270 if fault == 'duplicate launch' else 285, 8 if fault == 'extra' else 4))
        with pytest.raises(ValueError, match='SendRecv|launch without CUDA activity'):
            Profile(db, dict(rank=0, pid=100, tid=100, resolution_ns=1)).endpoint(0, raw)


@pytest.mark.parametrize('eid,start,end,explicit,refuses', [
    (3, 262, 263, False, True),   # prepare
    (3, 292, 293, False, True),   # finish
    (2, 382, 383, True, True),    # explicit Work
    (2, 382, 383, False, True),   # anonymous Work
    (1, 248, 249, False, True),   # c10d issue
    (2, 309, 310, False, True),   # touches start of claimed Work record
    (2, 390, 395, False, True),   # touches end of consumer wait
    (2, 397, 398, False, True),   # after the wait, before the Work query
    (4, 382, 383, False, False),  # independent event in gap
])
def test_rerecorded_event_is_local_to_its_wave(tmp_path, monkeypatch, eid, start, end, explicit, refuses):
    from analyze_cp_p2p_benchmark import analyze

    plan = sql_capture(tmp_path, monkeypatch, two_waves=True)
    f = tmp_path / 'rank3.sqlite'
    pid = 103 << 24
    with sqlite3.connect(f) as db:
        db.execute('alter table CUPTI_ACTIVITY_KIND_CUDA_EVENT add column eventId')
        # The scratch event is reused in the second intact wave.
        db.execute('update CUPTI_ACTIVITY_KIND_CUDA_EVENT set eventId=3 where correlationId%10000 in (261,291)')
        if explicit:
            db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,3,22,?,310,2)', (pid,))
    rehash(tmp_path, f.name)
    baseline = analyze(tmp_path, plan)
    assert baseline['complete']
    with sqlite3.connect(f) as db:
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,9001,2,0)', (after_barrier(start), after_barrier(end), pid+104))
        db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,3,99,?,9001,?)', (pid, eid))
    rehash(tmp_path, f.name)
    report = analyze(tmp_path, plan)
    bad, good = report['waves']
    assert report['complete'] is not refuses and good == baseline['waves'][1]
    if refuses:
        reason = 'overwritten or ambiguous Work event recording before query' if start == 397 else 'overwritten or ambiguous event recording'
        assert 'r3: ' + reason in bad['rejected']
        assert report['directed']['trials'] == good['rows']
    else:
        assert bad == baseline['waves'][0]


@pytest.mark.parametrize('consumed,admits', [(11, True), (12, False), (None, False), (0xffffffff, False)])
def test_event_instance_resolves_concurrent_recordings(consumed, admits):
    from cp_p2p_profile import Profile
    from late_peer_profile import Missing

    pid = 100 << 24
    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, rank=0, raw_only=True, nccl_pairs=True)
        db.execute('alter table CUPTI_ACTIVITY_KIND_CUDA_EVENT add column eventId')
        for table in ('CUDA_EVENT', 'SYNCHRONIZATION'):
            db.execute(f'alter table CUPTI_ACTIVITY_KIND_{table} add column cudaEventSyncId')
        db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,0,22,?,310,2,11)', (pid,))
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(389,392,?,9001,2,0)', (pid+101,))
        db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,0,99,?,9001,2,12)', (pid,))
        db.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set cudaEventSyncId=? where correlationId=388', (consumed,))
        profile = Profile(db, dict(rank=0, pid=100, tid=100, resolution_ns=1))
        if admits:
            assert profile.endpoint(0, raw)['completion']['wait']['event'] == 2
        else:
            with pytest.raises(Missing, match='event recording'):
                profile.endpoint(0, raw)


@pytest.mark.parametrize('regime', p.REGIMES)
@pytest.mark.parametrize('name,stream,start,end,admits', [
    (None, 22, 266, 267, False),             # orphan UNKNOWN
    (None, 22, 0, 0, False), (None, 22, None, None, False),
    (None, 99, 0, 0, True),
    ('cuStreamWaitValue32_v2', None, 0, 0, False),
    ('cuStreamWaitEvent', 13, 403, 404, False), ('cuStreamWaitEvent', 13, 408, 409, False),
    ('cuStreamWaitEvent', 13, 410, 411, False), ('cuStreamWaitEvent', 13, 412, 413, True),
    (None, 99, 266, 267, True),
    ('cuStreamWaitValue32_v2', None, 266, 267, False),
    ('cuStreamWaitValue64_v2', 22, 266, 267, False),
    ('cuStreamBatchMemOp_v2', 22, 266, 267, False),
    ('cuStreamWaitValue32_v2', 99, 266, 267, True),
    ('cuStreamQuery', 22, 266, 267, True),
    ('cuStreamWaitEvent', 22, 12, 13, True),
    ('cuStreamWaitEvent', 22, 12, 20, False),   # enqueue touches fence start
    ('cuStreamWaitEvent', 22, 50, 51, False),   # during fence
    ('cuStreamWaitEvent', 22, 266, 267, False),
])
def test_process_blockers_at_calibration_fence(regime, name, stream, start, end, admits):
    from cp_p2p_profile import Profile

    pid = 100 << 24
    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, rank=0, raw_only=True, stratum=regime, nccl_pairs=True)
        db.execute('update CUPTI_ACTIVITY_KIND_KERNEL set start=4200 where correlationId=270')
        for col in ('syncType', 'start', 'end'):
            db.execute(f'alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column {col}')
        if stream is not None:
            db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(1,?,?,?,9001,?,?,?)',
                       (0xffffffff if name == 'cuStreamQuery' else 999, stream, pid,
                        2 if name == 'cuStreamWaitEvent' else 0, start, end))
        if name:
            db.execute('create table CUPTI_ACTIVITY_KIND_DRIVER as select * from CUPTI_ACTIVITY_KIND_RUNTIME where 0')
            db.execute('insert into StringIds values(99,?)', (name,))
            db.execute('insert into CUPTI_ACTIVITY_KIND_DRIVER values(?,?,?,9001,99,0)', (start, end, pid+101))
        profile = Profile(db, dict(rank=0, pid=100, tid=100, resolution_ns=1))
        if admits:
            ep = profile.endpoint(0, raw, regime)
            assert ep['calibration']['cal0']['fence_ns'] == [20, 98]
            assert ep['post'][1] == ep['post_upper_witness_ns']['host'] < ep['post_upper_witness_ns']['device']
        else:
            with pytest.raises(ValueError, match='unexplained wait'):
                profile.endpoint(0, raw, regime)


@pytest.mark.parametrize('label,warmup', [('t05:3:0:issue:recv', False), ('t05:3:0', False),
                                         (None, True), (None, False), ('t05:3:0:issue.send', True)])
def test_identified_issue_role_error(tmp_path, monkeypatch, label, warmup):
    from analyze_cp_p2p_benchmark import analyze

    plan = sql_capture(tmp_path, monkeypatch, two_waves=True, first_trial=-1 if warmup else 0)
    before = analyze(tmp_path, plan)
    assert before['complete']
    f = tmp_path / 'rank3.sqlite'
    with sqlite3.connect(f) as db:
        if label is None:
            db.execute("delete from NVTX_EVENTS where text='t05:3:0:issue.recv'")
        else:
            db.execute("update NVTX_EVENTS set text=? where text='t05:3:0:issue.recv'", (label,))
    rehash(tmp_path, f.name)
    if label == 't05:3:0:issue.send':
        # The failed token must not hide the incomplete trace slot on this warmup.
        f = tmp_path / 'profile-3.json'
        rec = json.loads(f.read_bytes())
        rec['waves']['0']['token'][2] = p.POISON
        f.write_text(json.dumps(rec))
        rehash(tmp_path, f.name)
    report = analyze(tmp_path, plan)
    bad, good = report['waves']
    assert not report['complete'] and bad['incomplete'] and 'r3: wrong NVTX roles' in bad['rejected']
    assert 'issue.recv' in bad['rejected'] and 'rows' not in bad
    assert good == before['waves'][1] and report['directed']['trials'] == good['rows']
    with pytest.raises(screen.MissingBound, match='complete matched'):
        screen.transport(report)
    # A mislabeled top-level completeness flag cannot bypass the hardware schedule check.
    specs = json.loads((tmp_path / 'plan.json').read_bytes())['waves']
    monkeypatch.setattr(screen, 'schedule', lambda: specs)
    with pytest.raises(screen.MissingBound, match='complete trace slots'):
        screen.transport(dict(report, complete=True))


@pytest.mark.parametrize('label,foreign_thread,reason', [('t05:4:0', False, 'foreign NVTX rank'),
                                                       ('t05:3:0', True, 'wrong profiler process/thread'),
                                                       ('t05:bad', False, 'unidentified NVTX rank or wave')])
def test_unidentifiable_slot_is_fatal(tmp_path, monkeypatch, label, foreign_thread, reason):
    from analyze_cp_p2p_benchmark import analyze
    from cp_p2p_profile import ProfileIdentityError

    plan = sql_capture(tmp_path, monkeypatch, two_waves=True)
    f = tmp_path / 'rank3.sqlite'
    with sqlite3.connect(f) as db:
        db.execute("update NVTX_EVENTS set text=?,globalTid=globalTid+? where text='t05:3:0:issue.recv'",
                   (label, int(foreign_thread)))
    rehash(tmp_path, f.name)
    with pytest.raises(ProfileIdentityError, match=reason):
        analyze(tmp_path, plan)


@pytest.mark.parametrize('rank', range(1, 8))
def test_h800_zero_record_device_uses_process_context(rank):
    from cp_p2p_profile import Profile
    from late_peer_profile import Missing

    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, rank=rank, raw_only=True, nccl_pairs=True)
        settings = dict(rank=rank, pid=100+rank, tid=100+rank, resolution_ns=1)
        db.execute('update CUPTI_ACTIVITY_KIND_CUDA_EVENT set deviceId=0')
        assert Profile(db, settings).endpoint(0, raw)['completion']['wait']['device'] == rank
        db.execute('update CUPTI_ACTIVITY_KIND_CUDA_EVENT set deviceId=9 where correlationId=261')
        with pytest.raises(Missing, match='device contradicts'):
            Profile(db, settings).endpoint(0, raw)
        db.execute('update CUPTI_ACTIVITY_KIND_CUDA_EVENT set deviceId=0,contextId=2 where correlationId=261')
        with pytest.raises(Missing, match='context 2 does not resolve'):
            Profile(db, settings).endpoint(0, raw)


@pytest.mark.parametrize('typ', [0, 2, 3])
@pytest.mark.parametrize('extra,stream,event,other_type,admits', [
    ('cudaEventQuery_v3020', 0xffffffff, 9, 2, True),
    ('cudaStreamSynchronize_v3020', 22, 0xffffffff, 3, True),
    ('cudaEventQuery_v3020', 22, 9, 2, False),
    ('cudaStreamSynchronize_v3020', 22, 9, 3, False),
    (None, 22, 9, 3, False),  # orphan, including the actual H800 wait encoding
    (None, 22, 9, 0, False),
    ('cudaStreamWaitEvent', 99, 9, 0, True),
    ('cudaStreamWaitEvent', 99, 9, None, True),  # issuer API-only inside Work.wait
])
def test_sync_shape_and_wait_ownership(typ, extra, stream, event, other_type, admits):
    from cp_p2p_profile import Profile

    pid = 100 << 24
    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, rank=0, raw_only=True, nccl_pairs=True)
        db.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column syncType')
        db.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set syncType=?', (typ,))
        db.execute('alter table CUPTI_ACTIVITY_KIND_RUNTIME add column streamId')
        if extra:
            db.execute('insert into StringIds values(99,?)', (extra,))
            at = 391 if extra == 'cudaStreamWaitEvent' else 232  # synchronize an idle stream
            db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,9001,99,0,?)',
                       (at, at+1, pid+100, None if stream == 0xffffffff else stream))
        if other_type is not None:
            db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(1,?,?,?,9001,?)',
                       (event, stream, pid, other_type))
        profile = Profile(db, dict(rank=0, pid=100, tid=100, resolution_ns=1))
        if admits:
            assert profile.endpoint(0, raw)['completion']['wait']['call']['corr'] == 388
        else:
            with pytest.raises(ValueError, match='unexplained wait'):
                profile.endpoint(0, raw)


@pytest.mark.parametrize('instance,at,activity_times,admits', [
    (11, 305, None, False), (12, 305, None, True), (11, 392, None, True),
    (11, 0, (0, 0), False), (11, 0, (392, 393), True), (11, 305, (0, 0), False),
    (11, 392, (305, 306), False),
])
def test_consumed_instance_without_producer(instance, at, activity_times, admits):
    from cp_p2p_profile import Profile
    from late_peer_profile import Missing

    pid = 100 << 24
    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, rank=0, raw_only=True, nccl_pairs=True)
        sync = 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
        for column in ('eventSyncId', 'start', 'end'):
            db.execute(f'alter table {sync} add column {column}')
        db.execute(f'update {sync} set eventSyncId=11 where correlationId=388')
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,9001,3,0)', (at, at+bool(at), pid+101))
        db.execute(f'insert into {sync} values(1,2,99,?,9001,?,?,?)', (pid, instance, *(activity_times or (None, None))))
        profile = Profile(db, dict(rank=0, pid=100, tid=100, resolution_ns=1))
        if admits:
            assert profile.endpoint(0, raw)['completion']['record']['call']['corr'] == 310
        else:
            with pytest.raises(Missing, match='already consumed or of unresolved age'):
                profile.endpoint(0, raw)


@pytest.mark.parametrize('later,admitted', [(11, False), (12, True)])
def test_distinct_work_records_require_fresh_consumed_instance(tmp_path, monkeypatch, later, admitted):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True)
    f = tmp_path / 'rank3.sqlite'
    with sqlite3.connect(f) as db:
        db.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column cudaEventSyncId')
        db.executemany('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set cudaEventSyncId=? where correlationId=?',
                       [(11, 388), (later, 10388)])
    rehash(tmp_path, f.name)
    result = analyze(tmp_path, digest)
    assert 'rows' in result['waves'][0] and ('rows' in result['waves'][1]) is admitted
    assert result['complete'] is admitted


@pytest.mark.parametrize('api,table', [('cudaWaitExternalSemaphoresAsync', 'RUNTIME'),
                                      ('cuWaitExternalSemaphoresAsync', 'DRIVER'),
                                      ('cudaLaunchHostFunc', 'RUNTIME'), ('cuLaunchHostFunc', 'DRIVER'),
                                      ('cudaStreamAddCallback', 'RUNTIME'), ('cuStreamAddCallback', 'DRIVER')])
@pytest.mark.parametrize('stream,admits', [(22, False), (None, False), (99, True)])
def test_stream_ordered_api_without_activity(api, table, stream, admits):
    from cp_p2p_profile import Profile

    pid = 100 << 24
    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, rank=0, raw_only=True, nccl_pairs=True)
        db.execute('update CUPTI_ACTIVITY_KIND_KERNEL set start=4200 where correlationId=270')
        table = 'CUPTI_ACTIVITY_KIND_' + table
        if table.endswith('DRIVER'):
            db.execute(f'create table {table} as select * from CUPTI_ACTIVITY_KIND_RUNTIME where 0')
        db.execute(f'alter table {table} add column streamId')
        db.execute('insert into StringIds values(99,?)', (api,))
        db.execute(f'insert into {table} values(266,267,?,9001,99,0,?)', (pid+101, stream))
        profile = Profile(db, dict(rank=0, pid=100, tid=100, resolution_ns=1))
        if admits:
            ep = profile.endpoint(0, raw)
            assert ep['post'][1] < ep['post_upper_witness_ns']['device']
        else:
            with pytest.raises(ValueError, match='unexplained wait'):
                profile.endpoint(0, raw)


@pytest.mark.parametrize('context,reported,api_ctx,admits', [
    (1, 0, None, True), (2, 0, None, False), (1, 4, None, False),
    (None, None, 2, False), (None, None, 1, True), (1, 0, 2, False), (2, 0, 1, False),
])
def test_device_fence_drains_measured_context(context, reported, api_ctx, admits):
    from cp_p2p_profile import Profile

    pid = 103 << 24
    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, rank=3, raw_only=True, nccl_pairs=True)
        db.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(103,2,4)')
        for col in ('deviceId', 'syncType', 'start', 'end'):
            db.execute(f'alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column {col}')
        db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(1,999,22,?,9001,0,2,12,13)', (pid,))
        if context is not None:
            db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,4294967295,4294967295,?,20,?,4,20,98)',
                       (context, pid, reported))
        if api_ctx is not None:
            db.execute('alter table CUPTI_ACTIVITY_KIND_RUNTIME add column contextId')
            db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set contextId=? where correlationId=20', (api_ctx,))
        profile = Profile(db, dict(rank=3, pid=103, tid=103, resolution_ns=1))
        if admits:
            assert profile.endpoint(0, raw)['calibration']['cal0']['fence_ns'] == [20, 98]
        else:
            with pytest.raises(ValueError, match='calibration fence on foreign context/device'):
                profile.endpoint(0, raw)


@pytest.mark.parametrize('activity,admits', [(None, False), ((0, 0), False), ((382, 383), False), ((397, 398), True)])
def test_zero_time_competing_event_record(activity, admits):
    from cp_p2p_profile import Profile
    from late_peer_profile import Missing

    pid = 100 << 24
    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, rank=0, raw_only=True, nccl_pairs=True)
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(0,0,?,9001,2,0)', (pid+101,))
        for col in ('eventId', 'start', 'end'):
            db.execute(f'alter table CUPTI_ACTIVITY_KIND_CUDA_EVENT add column {col}')
        db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,0,99,?,9001,2,?,?)',
                   (pid, *(activity or (None, None))))
        profile = Profile(db, dict(rank=0, pid=100, tid=100, resolution_ns=1))
        if admits:
            assert profile.endpoint(0, raw)['completion']['wait']['event'] == 2
        else:
            with pytest.raises(Missing, match='ambiguous event recording'):
                profile.endpoint(0, raw)


def schedule_kernel(rank, corr, start, end):
    return dict(kind='kernel', kernel='ncclDevKernel_SendRecv', device=rank, context=1, stream=22, corr=corr,
                api_start=start-20, api_end=start-15, start_ns=start, end_ns=end)


def export_kernel_clock(ep, origin=0):
    # Four resolved host anchors and three marker brackets, with a known
    # trace-to-RAW offset; use the actual map to build split-kernel fixtures.
    anchors = [(t, t, origin+t) for t in (0, 100, 5000, 5500)]
    cal = {name: dict(gpu_ns=[t, t+1], raw_ns=[origin+t-1, origin+t+2])
           for name, t in (('cal0', 50), ('held', 5100), ('cal1', 5400))}
    clock = p.ClockMap(anchors, 1)
    clock.calibrate([cal['cal0'], cal['cal1']], [cal['held']])
    ep.update(host_anchors=clock.anchors, raw_resolution_ns=1, calibration=cal)
    return clock


def hardware_schedule_report():
    from analyze_cp_p2p_benchmark import wave_outcome, completeness, probe_qualification

    waves = []
    for spec in p.schedule():
        slot, regime = spec['wave_id'], spec['stratum']
        start = (slot + 1) * 10_000_000
        profile_start = start + 1_000_000_000  # independent launch origin
        eps, controls = {}, {}
        for group in spec['groups']:
            for r in group:
                delta = 350_000 if regime in (p.B, p.D) and r in (6, 7) and spec['trial'] >= 8 else 0
                issue = profile_start + delta
                eps[r] = dict(incomplete=False, post=[issue + 2, issue + 100],
                              gather_start_ns=[issue + 300_000, issue + 300_100],
                              release=[issue + 300_000, issue + 300_100], device=[[issue + 110, issue + 290_000]])
                src = r^1 if regime in (p.C, p.D) or r%2 != spec['orientation'] else r
                controls[r] = dict(shift_control(control(slot, src, spec['trial']), start), incomplete=False)
                ht = shift_control(control(slot, src, spec['trial'], mode='profile', after=301_000), issue)
                ht['batch_return_ns'] = issue + 150
                creation = profile_start - p.DEADLINE_LEAD_NS
                ht['clock_bounds_ns'] = [creation - 1, creation, profile_start + 1_000_010, profile_start + 1_000_100]
                eps[r]['host_timing'] = ht
                eps[r]['calibration'] = {'cal0': {'raw_ns': ht['clock_bounds_ns'][:2]}}
                eps[r]['kernels'] = [schedule_kernel(r, slot+1, issue+100, issue+290_010)]
                # Mirror the identities exported by Profile._work_chain: the PG
                # records the Work and a separate consuming stream waits on it.
                ready = dict(context=1, device=r, stream=7, corr=10001+5*slot)
                use = dict(ready, stream=13, corr=ready['corr']+1)
                record_call = dict(name='cudaEventRecordWithFlags', result=0, corr=ready['corr']+2,
                                   tid=r+1, start=issue+120, end=issue+125)
                wait_call = dict(name='cudaStreamWaitEvent', result=0, corr=ready['corr']+3,
                                 tid=r+1, start=issue+160, end=issue+165)
                eps[r].update(ready=ready, consumer=use, completion=dict(
                    record=dict(context=1, device=r, stream=22, call=record_call),
                    wait=dict(context=1, device=r, stream=13, event=2, call=wait_call)))
                eps[r]['post_upper_witness_ns'] = dict(host=issue + 100, device=issue + 110,
                                                       eligible=ht['eligible'], submission_fence=issue + 200)
        rdv = {mode: {r: rendezvous_record(deadline) for r in range(8)}
               for mode, deadline in (('minimal', start), ('profile', profile_start))}
        waves.append(dict(wave_outcome(spec, eps, controls), incomplete=False, rendezvous=rdv))
    complete, cells = completeness(waves, p.MIN_SIMULTANEOUS_PER_CELL)
    assert complete and len(waves) == 675 and len(cells) == 9 and all((c['admitted'], c['rejected']) == (8, 2) for c in cells)
    rows = [r for w in waves if w['trial'] >= 0 for r in w.get('rows', [])]
    return dict(case=p.CASE, domain='H800_SXM', complete=True, capture_policy=p.capture_policy(),
                  probe_qualification=probe_qualification(waves), format='t05-p2p-analysis-v1', registration='1'*64, inventory_sha256='2'*64, waves=waves,
                  min_simultaneous_per_cell=8, max_post_spread_ns=250_000, simultaneous_cells=cells, **p.matched_skew_policy(),
                  directed=dict(basis=p.BASIS, accounting=p.DIRECTED, trials=[r for r in rows if r['stratum'] in (p.A, p.B)]),
                  grouped=[r for r in rows if r['stratum'] in (p.C, p.D)])


def test_four_pair_cell_accounting_and_independent_reopen(tmp_path):
    from analyze_cp_p2p_benchmark import completeness
    from target_dense_timing_matrix import write_json

    report = hardware_schedule_report()
    waves = report['waves']
    screen.check_acquisition(report)
    path = tmp_path / 'analysis.json'
    write_json(path, report, exclusive=True)
    saved = json.loads(path.read_bytes())
    screen.check_acquisition(saved)
    for field in p.matched_skew_policy():
        with pytest.raises(screen.MissingBound, match='registered matched-skew policy'):
            screen.check_acquisition(dict(saved, **{field: 'changed'}))
    admitted = next(w for w in saved['waves'] if w['trial'] >= 0 and 'common_device_ns' in w)
    admitted['common_device_ns'][0][1] -= 1
    with pytest.raises(screen.MissingBound, match='reproduced scheduled wave outcome'):
        screen.check_acquisition(saved)
    bad = next(w for w in waves if w['stratum'] == p.D and w['trial'] == 8)
    for reason in p.SIMULTANEITY_REJECTIONS:
        assert completeness([dict(w, rejected=reason) if w is bad else w for w in waves], 8)[0]
    for field in ('endpoints', 'minimal'):
        modified = dict(bad, **{field: {**bad[field], 0: {'rejected': 'unresolved'}}})
        assert not completeness([modified if w is bad else w for w in waves], 8)[0]
    bad['rejected'] = 'unregistered rejection'
    assert not completeness(waves, 8)[0]
    with pytest.raises(screen.MissingBound, match='reproduced scheduled wave'):
        screen.check_acquisition(report)
    bad['rejected'] = p.LATE_RELEASE
    for stratum in (p.A, p.C, p.B, p.D):
        w = next(w for w in waves if w['stratum'] == stratum and w['trial'] == 7)
        rows = w.pop('rows')
        w['rejected'] = p.NO_OVERLAP  # A/C must all admit; a single B/D cell falls to 7/10
        assert not completeness(waves, 8)[0]
        w['rows'] = rows
        del w['rejected']
    warmup = waves[0]
    assert warmup['trial'] < 0
    del warmup['rows']
    warmup['endpoints'][0]['rejected'] = 'unrelated activity in measured device interval'
    warmup['rejected'] = 'r0: unrelated activity in measured device interval'
    assert completeness(waves, 8)[0]
    warmup['incomplete'] = True
    assert not completeness(waves, 8)[0]


@pytest.mark.parametrize('last,accepted', [(250_000, True), (250_001, False)])
def test_spread_limit_is_inclusive_with_device_overlap(last, accepted):
    rows = [r for r in acquisition()['directed']['trials'] if r['stratum'] == p.B][:4]
    rows[-1]['post_bounds_ns'] = [[last - 100, last]] * 2
    if accepted:
        assert p.simultaneous(rows, p.B) == [[last, 299_000]]
    else:
        with pytest.raises(ValueError, match='effective post spread'):
            p.simultaneous(rows, p.B)


def assert_two_wave_outcome(report, refusal):
    first, sibling = report['waves']
    assert report['complete'] is (refusal is None)
    assert len(sibling['rows']) == 4 and all(r['wave_id'] == 1 for r in sibling['rows'])
    if refusal is None:
        assert len(first['rows']) == 4
        retained = first['rows'] if first['trial'] >= 0 else []
        assert report['directed']['trials'] == retained + sibling['rows']
    else:
        assert refusal in first['rejected'] and 'rows' not in first
        assert report['directed']['trials'] == sibling['rows']


@pytest.mark.parametrize('sync_type', [0, 3])
@pytest.mark.parametrize('corr', [0, 388])
def test_work_wait_requires_known_correlation(tmp_path, monkeypatch, corr, sync_type):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True)
    f = tmp_path / 'rank3.sqlite'
    with sqlite3.connect(f) as db:
        for col in ('syncType', 'start', 'end'):
            db.execute(f'alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column {col}')
        db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set correlationId=? where correlationId=388', (corr,))
        # An unjoined activity needs its own timestamps to exclude it from wave 1.
        db.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set correlationId=?, syncType=?, start=?,end=? where correlationId=388',
                   (corr, sync_type, after_barrier(388), after_barrier(390)))
    rehash(tmp_path, f.name)
    assert_two_wave_outcome(analyze(tmp_path, digest), None if corr else 'r3: ambiguous drain wait activity')


@pytest.mark.parametrize('helper_time,helper_inst,helper_event,final_inst,refusal', [
    (305, 11, 2, 11, 'already consumed'),
    (305, 11, 2, None, 'already consumed'),
    (305, 12, 2, None, None),
    (392, 11, 9, 11, 'conflicting event IDs'),
    (392, 11, 2, 11, None),
    (333, 12, 2, None, 'intervening consumption'), (333, 12, 2, 11, 'intervening consumption'),
    (333, 11, 2, None, None), (333, 12, 9, 11, None), (392, 12, 2, 11, 'intervening consumption'),
])
def test_explicit_work_instance_history(tmp_path, monkeypatch, helper_time, helper_inst, helper_event, final_inst, refusal):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True)
    f = tmp_path / 'rank3.sqlite'
    pid = 103 << 24
    helper_time = after_barrier(helper_time)
    with sqlite3.connect(f) as db:
        db.execute('alter table CUPTI_ACTIVITY_KIND_CUDA_EVENT add column eventId')
        for table in ('CUDA_EVENT', 'SYNCHRONIZATION'):
            db.execute(f'alter table CUPTI_ACTIVITY_KIND_{table} add column cudaEventSyncId')
        db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,3,22,?,310,2,11)', (pid,))
        db.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set cudaEventSyncId=? where correlationId=388', (final_inst,))
        if helper_inst != 11:
            # The helper's anonymous record has no event ID. Its successful wait identifies the instance.
            db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,9002,7,0)',
                       (helper_time-2, helper_time-1, pid+104))
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,9001,3,0)', (helper_time, helper_time+1, pid+104))
        db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(1,?,99,?,9001,?)', (helper_event, pid, helper_inst))
    rehash(tmp_path, f.name)
    report = analyze(tmp_path, digest)
    assert_two_wave_outcome(report, refusal)
    if refusal:
        assert refusal in report['waves'][0]['endpoints'][3]['rejected']


@pytest.mark.parametrize('api_times,activity_times,admits', [
    ((12, 14), (266, 267), False), ((265, 268), (266, 267), False),
    ((12, 14), (12, 13), True), ((412, 414), (412, 413), True),
    ((12, 14), (0, 0), True), ((0, 0), (266, 267), False),
])
def test_wait_scan_covers_api_and_activity(api_times, activity_times, admits):
    from cp_p2p_profile import Profile

    pid = 103 << 24
    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, raw_only=True, nccl_pairs=True)
        for col in ('start', 'end', 'syncType'):
            db.execute(f'alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column {col}')
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,9001,3,0)', (*api_times, pid+104))
        db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(1,9,22,?,9001,?,?,3)', (pid, *activity_times))
        profile = Profile(db, dict(rank=3, pid=103, tid=103, resolution_ns=1))
        if admits:
            assert profile.endpoint(0, raw)['calibration']['cal0']['fence_ns'] == [20, 98]
        else:
            with pytest.raises(ValueError, match='unexplained wait on measured stream'):
                profile.endpoint(0, raw)


@pytest.mark.parametrize('stream,confirmed', [(99, False), (99, True), (22, False), (44, False), (7, False),
                                              (13, False), (None, False)])
def test_group_end_wait_destination(stream, confirmed):
    from cp_p2p_profile import Profile
    from late_peer_profile import Missing

    pid = 103 << 24
    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, raw_only=True, nccl_pairs=True)
        db.execute('alter table CUPTI_ACTIVITY_KIND_RUNTIME add column contextId')
        db.execute('alter table CUPTI_ACTIVITY_KIND_RUNTIME add column streamId')
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(266,267,?,9001,3,0,1,?)', (pid+103, stream))
        if confirmed:
            db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(1,9,?,?,9001)', (stream, pid))
        profile = Profile(db, dict(rank=3, pid=103, tid=103, resolution_ns=1))
        if stream == 99:
            assert profile.endpoint(0, raw)['nccl_finish']['waits'][0]['stream'] == 44
        else:
            with pytest.raises(Missing, match='missing group wait activity'):
                profile.endpoint(0, raw)


@pytest.mark.parametrize('mode', ['minimal', 'profile'])
@pytest.mark.parametrize('field', ['eligible', 'query'])
@pytest.mark.parametrize('value', [None, '999', 999.5, True])
def test_control_timestamp_integrity(tmp_path, monkeypatch, mode, field, value):
    from analyze_cp_p2p_benchmark import analyze

    warmup = field == 'eligible' and value is None
    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_trial=-1 if warmup else 0)
    f = tmp_path / f'{mode}-2.json'
    rank = json.loads(f.read_bytes())
    rank['waves']['0'][field] = value
    f.write_text(json.dumps(rank))
    rehash(tmp_path, f.name)
    report = analyze(tmp_path, digest)
    assert_two_wave_outcome(report, 'r2: invalid control query')
    key = 'minimal' if mode == 'minimal' else 'endpoints'
    assert report['waves'][0][key][2]['rejected'].startswith('invalid control query') and report['waves'][0]['incomplete']
    # A second rank's incomplete slot must preserve both reasons.
    if warmup:
        dbfile = tmp_path / 'rank3.sqlite'
        with sqlite3.connect(dbfile) as db:
            db.execute("delete from NVTX_EVENTS where text='t05:3:0:issue.recv'")
        rehash(tmp_path, dbfile.name)
        result = analyze(tmp_path, digest)
        assert_two_wave_outcome(result, 'r2: invalid control query')
        assert result['waves'][0]['incomplete'] and 'r3: wrong NVTX roles' in result['waves'][0]['rejected']


@pytest.fixture
def work_wait_capture(tmp_path, monkeypatch):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True)
    f = tmp_path / 'rank3.sqlite'
    with sqlite3.connect(f) as db:
        def result():
            db.commit()
            rehash(tmp_path, f.name)
            return analyze(tmp_path, digest)
        yield db, result


@pytest.mark.parametrize('times,reason', [
    ((305, 306), 'contradictory wait'), ((420, 421), 'contradictory wait'),
    ((309, 389), 'unordered event record'), ((389, 406), 'unordered event record'),
    ((387, 389), None), ((388, 389), None), ((0, 0), None),
])
def test_owned_work_activity_order(work_wait_capture, times, reason):
    db, result = work_wait_capture
    for col in ('syncType', 'start', 'end'):
        db.execute(f'alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column {col}')
    stamps = times if times == (0, 0) else tuple(map(after_barrier, times))
    db.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set syncType=3,start=?,end=? where correlationId=388', stamps)
    assert_two_wave_outcome(result(), reason)


@pytest.mark.parametrize('stream,stream_only,reason', [
    (22, False, 'unexplained wait'), (None, False, 'unexplained wait'), (0xffffffff, False, 'unexplained wait'),
    (-3, False, 'unexplained wait'), (0x100000000, False, 'unexplained wait'), (99, False, None), (22, True, None),
])
def test_incomplete_type3_destination(work_wait_capture, stream, stream_only, reason):
    db, result = work_wait_capture
    pid = 103 << 24
    db.execute('update CUPTI_ACTIVITY_KIND_KERNEL set start=? where correlationId=270', (after_barrier(4200),))
    for col in ('syncType', 'start', 'end'):
        db.execute(f'alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column {col}')
    if stream_only:
        db.execute("insert into StringIds values(99,'cudaStreamSynchronize')")
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,9001,99,0)', (after_barrier(266), after_barrier(267), pid+104))
    db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(1,?,?,?,?,3,?,?)',
               (0xffffffff if stream_only else 9, stream, pid, 9001 if stream_only else 0, after_barrier(266), after_barrier(267)))
    report = result()
    assert_two_wave_outcome(report, reason)
    if reason is None:
        bound = report['waves'][0]['endpoints'][3]['post_upper_witness_ns']
        assert bound['host'] < bound['device']


@pytest.mark.parametrize('activity', [False, True])
@pytest.mark.parametrize('corr,ctx,dev,stream,reported,reason', [
    (310, 2, 4, 22, 0, 'wrong grouped Work record'), (310, 2, None, 22, 0, 'wrong grouped Work record'),
    (310, 1, 4, 22, 0, 'wrong grouped Work record'), (310, 1, 3, 99, 0, 'wrong grouped Work record'),
    (310, 1, 3, 22, 3, None), (310, None, None, None, 0, None),
    (388, 1, 3, 13, 4, 'synchronization device contradicts'), (388, 2, 3, 13, 3, 'API target contradicts'),
    (388, 1, 4, 13, 3, 'API target contradicts'), (388, 1, 3, 99, 3, 'API target contradicts'),
    (388, 1, 3, 13, 0, None),
])
def test_work_api_and_activity_targets(work_wait_capture, activity, corr, ctx, dev, stream, reported, reason):
    db, result = work_wait_capture
    db.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(103,2,4)')
    if activity:
        db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,0,22,?,310)', (103 << 24,))
    for col in ('contextId', 'deviceId', 'streamId'):
        db.execute(f'alter table CUPTI_ACTIVITY_KIND_RUNTIME add column {col}')
    db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set contextId=?, deviceId=?, streamId=? where correlationId=?',
               (ctx, dev, stream, corr))
    db.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column deviceId')
    db.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set deviceId=? where correlationId=388', (reported,))
    assert_two_wave_outcome(result(), reason)


@pytest.mark.parametrize('grouped,reference,ok', [
    ([0, 150_000], [150_000, 250_000], True), ([0, 150_000], [150_000, 250_001], False),
    ([-130_000, 130_000], [-130_000, 130_000], False), ([0, 10], [11, 12], False),
])
def test_signed_skew_compatibility(grouped, reference, ok):
    assert p.signed_skew([[100, 120], [10, 50]]) == [-110, -50]
    assert p.MATCHED_SKEW_NS == 250_000 and p.compatible_skew(grouped, reference) is ok


def test_joint_witness_envelope():
    # The two inexpensive references match opposite ends; their maximum is not a possible prediction.
    x = (1, [0, 1], [10, 20])
    y = (2, [2, 3], [10, 20])
    assert p.joint_prediction([0, 3], [[x], [y]]) == ([[1], [2]], 0, None)
    assert p.joint_prediction([0, 1], [[x], [y]]) == ([[1], []], 0, None)
    assert p.joint_prediction([0, 3], [[x, (3, [2, 3], [30, 40])], [y, (4, [0, 1], [50, 60])]]) == (
        [[1, 3], [2, 4]], 2, [30, 60])


@pytest.mark.parametrize('regime', [p.C, p.D])
@pytest.mark.parametrize('matched', [8, 7])
def test_matched_skew_cell_floor_and_unbounded_tails(regime, matched):
    from analyze_cp_p2p_benchmark import wave_outcome

    report = acquisition()
    affected = []
    for i, w in enumerate(report['waves']):
        if w['stratum'] != regime or w['repetition'] != 1 or [0, 1] not in w['groups'] or w['trial'] < matched:
            continue
        if regime == p.D and w['trial'] == 9:
            # Two moving endpoints fail the acquisition spread. 7/9 must not meet the 8/10 floor.
            for rank in (0, 1):
                ep = w['endpoints'][rank]
                ep['post'] = [x + 300_000 for x in ep['post']]
                ep['release'] = [x + 300_000 for x in ep['release']]
        else:
            # One unsupported pair suffices, even in an otherwise matched four-pair D wave.
            w['endpoints'][1]['post'] = [1000, 1100]
            if regime == p.D:
                w['endpoints'][3]['release'] = [2_000_000, 2_000_100]
        c = w['minimal'][1]  # first-True: no independent clean lower witness
        c.update(completed=True, query=None, polls=[[c['probe_start_ns'], True]], poll_count=1, stop_reason='completed')
        spec = {k: w[k] for k in ('groups', 'trial', 'repetition', 'orientation', 'wave_id', 'stratum')}
        report['waves'][i] = dict(wave_outcome(spec, w['endpoints'], w['minimal']), incomplete=False)
        affected.append(w['wave_id'])
    report['grouped'] = [r for w in report['waves'] if w['trial'] >= 0 and w['stratum'] in (p.C, p.D)
                         for r in w.get('rows', ())]
    out = screen.evaluate(report, all_bounds(), synthetic_scheduler([]), critical=False)
    assert out['width_verdict'] == 'unknown' and out['width'] is out['conditional_width'] is None
    assert any('approved traffic residual' in m for m in out['missing_bounds'])
    assert any('minimally instrumented grouped release' in m for m in out['missing_bounds'])
    assert any('below cell floor' in m for m in out['missing_bounds']) is (matched == 7)
    cells = out['matched_skew_cells']
    assert len(cells) == 15 and len(out['matched_skew_waves']) == 225
    cell, = [c for c in cells if c['matched'] != 10]
    assert cell == dict(cell=dict(stratum=regime, repetition=1, **({'pair': [0, 1]} if regime == p.C else {})),
                        matched=matched, retained=10, passed=matched == 8)
    bad = [w for w in out['matched_skew_waves'] if not w['matched']]
    assert [w['wave_id'] for w in bad] == affected
    for w in bad:
        pair = w['pairs'][0]
        assert w['reason'] and w['cell'] == cell['cell'] and pair['observations'][0]['release_bounds_ns']
        assert pair['observations'][1]['clean_envelope_ns'][0] == 0
        if regime == p.D and w['trial'] == 9:
            assert w['reason'] in p.SIMULTANEITY_REJECTIONS
        else:
            assert pair['joint_pair_count'] == 0 and pair['predicted_max_ns'] is None
            assert pair['signed_skew_ns'] == [900, 1100] and [d['count'] for d in pair['directions']] == [0, 0]
    if regime == p.D:
        # Another pair's missing reference cannot erase a measured discrepancy on this pair.
        assert screen.transport(report)[p.B]['residual'][3][1] >= 1.7
    if regime == p.C and matched == 8:
        # Only the approved registration, stratum, pair and an interval covering both tails can close this gap.
        exact = ('test registration', p.C, (0, 1), 900, 1100)
        for item in [('other', *exact[1:]), (exact[0], p.D, *exact[2:]), (*exact[:2], (2, 3), 900, 1100),
                     (*exact[:3], 901, 1100), (*exact[:3], 900, 1099)]:
            assert screen.skew_missing(out, exact[0], [item])
        assert not screen.skew_missing(out, exact[0], [exact])


def test_joint_reference_ids_pool_across_repetitions():
    report = acquisition()
    diagnostics = screen.skew_diagnostics(json.loads(json.dumps(report)))
    for w in diagnostics['matched_skew_waves']:
        if w['trial'] != 0 or w['cell']['repetition'] != 1:
            continue
        direct = p.A if w['cell']['stratum'] == p.C else p.B
        for pair in w['pairs']:
            assert pair['joint_pair_count'] == 900
            for d in pair['directions']:
                refs = [report['waves'][i] for i in d['reference_wave_ids']]
                assert d['count'] == len(refs) == 30 and {r['repetition'] for r in refs} == {0, 1, 2}
                assert all(r['stratum'] == direct and r['trial'] >= 0 and pair['pair'] in r['groups'] and
                           r['orientation'] == d['src'] % 2 for r in refs)


def test_unknown_width_cli_keeps_authenticated_diagnostics(tmp_path, monkeypatch):
    report = acquisition()
    path = tmp_path / 'analysis.json'
    path.write_text(json.dumps(report))
    index = tmp_path / 'index.json'
    index.write_text(json.dumps(dict(analysis_sha256=screen.sha256(path))))
    output = tmp_path / 'out.json'
    monkeypatch.setattr(sys, 'argv', ['screen', '--analysis', str(path), '--bounds', str(index),
                                      '--traces', str(tmp_path), '--output', str(output)])
    assert screen.main() == 2
    out = json.loads(output.read_bytes())
    assert out['width_verdict'] == 'unknown' and out['width'] is None and out['missing_bounds']
    assert len(out['matched_skew_waves']) == 225 and all(c['passed'] for c in out['matched_skew_cells'])


@pytest.mark.parametrize('scenario', ['false_false_true', 'first_true', 'count', 'time', 'straddled', 'no_poll', 'no_time'])
def test_work_probe_preserves_only_pre_call_negatives(monkeypatch, scenario):
    import cp_p2p_benchmark as worker
    from analyze_cp_p2p_benchmark import validate_query

    now = 1000
    calls = []
    stamps = []
    sync = []

    def clock():
        nonlocal now
        now += p.PROBE_TIME_NS if scenario == 'no_time' and len(stamps) == 1 else 100
        stamps.append(now)
        return now

    class Work:
        def is_completed(self):
            nonlocal now
            q = now
            now += p.PROBE_TIME_NS if scenario == 'time' else 200
            # In the straddling call the Work finishes *during* the check.
            done = (scenario == 'first_true' or (scenario == 'false_false_true' and len(calls) == 2)
                    or (scenario == 'straddled' and q < 11_350 <= now))
            calls.append([q, now, done])
            return done

    class Consumer:
        def synchronize(self):
            nonlocal now
            sync.append(now)
            now += 7000

    monkeypatch.setattr(worker, 'raw', clock)
    trial = -4 if scenario == 'no_poll' else 0
    obs = worker.probe_then_sync(Work(), Consumer(), p.probe_limit('minimal', trial))
    assert obs['polls'] == [[q, done] for q, end, done in calls]
    negatives = [q for q, end, done in calls if not done]
    assert obs['query'] == (negatives[-1] if negatives else None)
    expected = {'false_false_true': (3, True), 'first_true': (1, True), 'count': (p.PROBE_COUNT, False),
                'time': (1, False), 'straddled': (2, True), 'no_poll': (0, None), 'no_time': (0, None)}
    assert (obs['poll_count'], obs['completed']) == expected[scenario]
    assert obs['stop_reason'] == ('completed' if obs['completed'] else 'no_poll_control' if not p.probe_limit('minimal', trial)
                                  else 'budget_exhausted')
    assert sync == [obs['sync_entry_ns']] and obs['sync_return_ns'] == stamps[-1] > sync[0] + 7000
    row = dict(control(0, 0, trial), **obs)
    row['span_ns'][1] = obs['sync_return_ns']
    validate_query(row, 'minimal', trial)


@pytest.mark.parametrize('regime', [p.B, p.D])
@pytest.mark.parametrize('fault', [None, 'first_true', 'equal', 'spread', 'rank'])
def test_minimal_comparison_predicates(regime, fault):
    from analyze_cp_p2p_benchmark import wave_outcome

    wave = next(w for w in p.schedule() if w['stratum'] == regime and w['trial'] == 0)
    query = p.SPREAD_NS + (1 if fault == 'equal' else 101)
    eps = {r: dict(post=[0, 100], release=[300_000, 300_100], device=[[1000, 290_000]]) for r in range(8)}
    controls = {}
    for r in eps:
        eligible = (query if fault == 'equal' else p.SPREAD_NS + 2 if fault == 'spread' else p.SPREAD_NS + 1) if r == 7 else 300
        src = r ^ 1 if regime == p.D or r % 2 else r
        controls[r] = control(wave['wave_id'], src, 0, eligible=eligible, query=query, after=400_000)
    if fault == 'first_true':
        controls[1].update(query=None, polls=[[query, True]], poll_count=1)
    if fault == 'rank':
        del controls[7]
    out = wave_outcome(wave, eps, controls)
    if fault == 'rank':
        assert 'rows' not in out and 'missing or foreign wave rank' in out['rejected']
        return
    proof = out['minimal_comparison']
    assert all(row['minimal_comparison_resolved'] is (fault is None) for row in out['rows'])
    assert proof['all_negative'] is (fault != 'first_true')
    assert proof['strict_overlap'] is (fault not in ('first_true', 'equal'))
    assert proof['within_spread'] is (fault != 'spread')
    if fault == 'first_true':
        assert next(row for row in out['rows'] if row['dst'] == 1)['minimal_service_ns'] == [0, 400_000]
    elif fault is None:
        assert proof['post_spread_ns'] == p.SPREAD_NS and all(row['minimal_service_ns'][0] > 0 for row in out['rows'])


@pytest.mark.parametrize('fault', ['terminal_as_negative', 'wrong_count', 'after_true', 'batch_return', 'early_sync',
                                    'shortened_upper', 'eligible_before_return', 'bogus_budget', 'late_poll'])
def test_probe_rejects_confused_witness(fault):
    from analyze_cp_p2p_benchmark import MalformedControl, validate_query

    row = control(0, 0, 0)
    first, terminal = row['polls']
    if fault == 'terminal_as_negative':
        row['query'] = terminal[0]
    elif fault == 'after_true':
        first[1] = True
    elif fault == 'wrong_count':
        row['poll_count'] = True
    elif fault == 'batch_return':
        row['batch_entry_ns'] = row['batch_return_ns']
    elif fault == 'early_sync':
        row['sync_entry_ns'] = terminal[0] - 1
    elif fault == 'shortened_upper':
        row['span_ns'][1] -= 1
    elif fault == 'eligible_before_return':
        row['eligible'] = row['batch_return_ns'] - 1
    elif fault == 'bogus_budget':
        row.update(polls=[first], poll_count=1, completed=False, stop_reason='budget_exhausted')
    elif fault == 'late_poll':
        terminal[0] = first[0] + p.PROBE_TIME_NS
        row['span_ns'][1] = row['sync_entry_ns'] = row['sync_return_ns'] = terminal[0] + 1
    with pytest.raises(MalformedControl):
        validate_query(row, 'minimal', 0)


def test_physical_affinity_counts_cores_not_smt_threads():
    # Core IDs repeat on different packages; the allowed mask is sparse and includes SMT siblings.
    cores = [[i // 8, i % 8, [2*i, 100 + 2*i]] for i in range(16)]
    requests = [p.affinity_request(cores, rank) for rank in range(8)]
    assert len({tuple(a['requested']) for a in requests}) == 8
    assert requests[0]['helpers'] and all(a['helpers'] == requests[0]['helpers'] for a in requests)
    for a in requests:
        siblings, = [cpus for _, _, cpus in cores if a['requested'][0] in cpus]
        assert not set(siblings).intersection(a['helpers'])
    with pytest.raises(ValueError, match='helper headroom'):
        p.affinity_request(cores[:8], 0, mock_small_host=True)
    with pytest.raises(ValueError, match='physical issuer cores'):
        p.affinity_request(cores[:4], 7)
    mock = p.affinity_request(cores[:4], 7, mock_small_host=True)
    assert mock['policy'] == 'mock_small_host' and mock['requested'] == sorted(c for _, _, cs in cores[:4] for c in cs)


@pytest.mark.parametrize('mode', ['minimal', 'profile'])
@pytest.mark.parametrize('fault', ['missing_rank', 'late_receipt', 'early_exit', 'different_deadline'])
def test_rendezvous_refusal_preserves_sibling(tmp_path, monkeypatch, mode, fault):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True)
    file = tmp_path / f'{mode}-7.json'
    data = json.loads(file.read_bytes())
    r = data['rendezvous']['0']
    if fault == 'missing_rank':
        del data['rendezvous']['0']
    elif fault == 'late_receipt':
        r.update(receipt_ns=0, receipt_slack_ns=0, deadline_missed=True)
    elif fault == 'early_exit':
        r.update(spin_exit_ns=-1, spin_late_ns=-1)
    else:
        r.update(deadline_ns=-1, receipt_ns=-2, spin_late_ns=1)
    file.write_text(json.dumps(data))
    rehash(tmp_path, file.name)
    report = analyze(tmp_path, digest)
    if fault in ('missing_rank', 'different_deadline'):
        assert all(w['incomplete'] and 'chronology' in w['rejected'] and 'rows' not in w for w in report['waves'])
        assert not report['directed']['trials']
    else:
        assert_two_wave_outcome(report, 'rendezvous:')
    assert report['waves'][0]['incomplete'] and len(report['waves'][1]['rendezvous'][mode]) == 8
    assert 'host_timing' in report['waves'][1]['endpoints'][7]


@pytest.mark.parametrize('fault', ['sibling', 'mode', 'rank_topology'])
def test_affinity_reopen_enforces_registered_placement(tmp_path, monkeypatch, fault):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch)
    for mode in (('minimal', 'profile') if fault == 'rank_topology' else ('profile',)):
        file = tmp_path / f'{mode}-3.json'
        data = json.loads(file.read_bytes())
        a = data['settings']['affinity']
        if fault == 'sibling':
            a['applied'] = a['helpers'][:1]
        else:
            # Self-consistent per record, but a different mapping for this mode or this rank.
            topology = [[package, core, [cpus[0] + 20]] for package, core, cpus in a['topology']]
            req = p.affinity_request(topology, 3)
            masks = {str(data['settings']['tid']): req['requested']}
            data['settings']['affinity'] = dict(req, applied=req['requested'], helpers_applied=req['helpers'],
                                                threads_before=masks, threads_after=masks)
        file.write_text(json.dumps(data))
        rehash(tmp_path, file.name)
    with pytest.raises(ValueError, match='affinity|placement|CPU topology'):
        analyze(tmp_path, digest)


@pytest.mark.parametrize('delta,passes', [(p.PROBE_DELTA_NS, True), (p.PROBE_DELTA_NS + 1, False), (None, False)])
def test_probe_qualification_matched_no_poll_control(delta, passes):
    from analyze_cp_p2p_benchmark import probe_qualification

    waves = acquisition()['waves']
    for w in waves:
        if w['stratum'] != p.D or w['trial'] not in (-3, -2):
            continue
        if delta is None:
            w['minimal'][5] = dict(rejected='missing arm')
        else:
            row = w['minimal'][5]
            row['sync_return_ns'] += delta
            row['span_ns'][1] = row['sync_return_ns']
    q = probe_qualification(waves)
    assert len(q['cells']) == 48 and q['passed'] is passes
    cell, = [c for c in q['cells'] if c['rank'] == 5 and c['stratum'] == p.D]
    assert cell['median_abs_delta_ns'] == delta and cell['passed'] is passes
    assert len(cell['pairs']) == (6 if delta is not None else 0)
    assert all(pair['probe']['wave_id'] != pair['no_poll']['wave_id'] for pair in cell['pairs'])


def test_missing_probe_controls_veto_formal_analysis(tmp_path, monkeypatch):
    import analyze_cp_p2p_benchmark as analyzer

    qualify = analyzer.probe_qualification
    digest = sql_capture(tmp_path, monkeypatch)
    monkeypatch.setattr(analyzer, 'probe_qualification', qualify)
    report = analyzer.analyze(tmp_path, digest)
    assert report['simultaneous_cells'][0]['admitted'] == 1 and not report['probe_qualification']['passed']
    assert not report['complete']
    with pytest.raises(screen.MissingBound, match='complete matched'):
        screen._transport(report)


@pytest.mark.parametrize('stratum', p.REGIMES)
@pytest.mark.parametrize('rank', range(8))
@pytest.mark.parametrize('ready', [True, False])
def test_worker_rendezvous_and_consumer_order(tmp_path, monkeypatch, capsys, ready, rank, stratum):
    """Run the complete worker path, including fixed initialization, without CUDA."""
    from contextlib import contextmanager
    from unittest.mock import MagicMock
    import cp_p2p_benchmark as worker
    from analyze_cp_p2p_benchmark import validate_query
    import late_peer_native

    for name, value in dict(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE='8',
                            NVTE_ALLOW_NONDETERMINISTIC_ALGO='0', TORCH_NCCL_USE_COMM_NONBLOCKING='0').items():
        monkeypatch.setenv(name, value)
    readlink = os.readlink
    monkeypatch.setattr(os, 'readlink', lambda path, **kw: 'time:[fixture]' if path == '/proc/self/ns/time' else readlink(path, **kw))
    cores = [[0, i, [i]] for i in range(16)]
    request = p.affinity_request(cores, rank)
    pair = list(p.PAIRS[rank // 2])
    monkeypatch.setattr(worker, 'local_cores', lambda: cores)
    groups = list(map(list, p.PAIRS)) if stratum in (p.B, p.D) else [pair]
    orientations = range(2) if stratum in (p.A, p.B) else range(1)
    waves = [dict(wave_id=i, stratum=stratum, groups=groups, orientation=o, repetition=0, trial=t)
             for i, (o, t) in enumerate((o, t) for o in orientations for t in (-4, -3, 0))]
    # Idle ranks still rendezvous; a later repetition must never extend initialization.
    waves.append(dict(waves[-1], wave_id=len(waves), groups=[list(p.PAIRS[(rank // 2 + 1) % 4])],
                      repetition=1, trial=-3))
    initialization = [w for w in waves if w['repetition'] == 0 and w['trial'] in p.WARM_PAIRS[0]]
    expected = initialization + waves
    monkeypatch.setattr(worker, 'schedule', lambda: iter(waves))
    monkeypatch.setattr(late_peer_native, 'regime', lambda *args: dict(group=pair, high_priority=False,
                                                                       environment={}, nccl_options_blocking=-2147483648))
    real_rendezvous = worker.rendezvous
    receipts = []
    for mode in ('profile', 'minimal'):
        events, observations, labels = [], [], []
        now = 0
        current = None
        inside_stream = False
        torch = MagicMock()
        cuda, dist = torch.cuda, torch.distributed
        consumer, payload, result = (MagicMock() for _ in range(3))
        work = None

        def clock():
            nonlocal now
            now += 1000
            return now

        @contextmanager
        def consumer_context(stream):
            nonlocal inside_stream
            assert stream is consumer
            inside_stream = True
            yield
            inside_stream = False

        @contextmanager
        def scope(label):
            labels.append(label)
            if label == f't05:{rank}:baseline:clock0':
                assert len(observations) == len(initialization)
                assert all(o['events'][-1] == 'readback' for o in observations)
            yield

        class PG:
            def _end_coalescing(self):
                return work
            def send(self):
                pass
            def recv(self):
                pass

        originals = (PG._end_coalescing, PG.send, PG.recv)
        group = PG()

        def rendezvous(*args):
            nonlocal current
            spec = expected[len(observations)]
            active = pair in spec['groups']
            order = p.operation_order(rank, stratum, spec['orientation'])
            assert (PG._end_coalescing is not originals[0]) is (mode == 'profile' and active)
            for op, original in zip(('send', 'recv'), originals[1:]):
                assert (getattr(PG, op) is not original) is (mode == 'profile' and active and op in order)
            current = dict(spec=spec, events=[])
            observations.append(current)
            return real_rendezvous(*args)

        def barrier():
            if current is None:
                assert events[-1] == 'warm wait'
                events.append('warm barrier')
            else:
                events.append('barrier')

        def register(t):
            if current is not None:
                assert t == now + p.DEADLINE_LEAD_NS
            else:
                assert t == 0 and events[-1] == 'warm barrier'
                events.append('warm fill')
            payload.item.return_value = t

        def broadcast(tensor, src):
            nonlocal now
            assert src == 0 and tensor is payload
            if current is None:
                assert events[-1] == ('warm fill' if rank == 0 else 'warm barrier')
                events.append('warm broadcast')
            else:
                # Nonzero ranks receive the same mocked future deadline from rank zero.
                if rank != 0:
                    payload.item.return_value = now + p.DEADLINE_LEAD_NS
                now = payload.item() - 3500

        def warm_wait():
            assert not inside_stream and events[-1] == 'warm batch'
            events.append('warm wait')

        def issue(ops):
            nonlocal work
            if current is None:
                assert events[-1] == 'reduce'
                assert [op[0] for op in ops] == [dist.isend if op == 'send' else dist.irecv
                                               for op in p.operation_order(rank, p.C, 0)]
                assert all(op[2:] == (rank ^ 1, group) for op in ops)
                events.append('warm batch')
                warm_work = MagicMock()
                warm_work.wait.side_effect = warm_wait
                return [warm_work]
            spec = current['spec']
            order = p.operation_order(rank, stratum, spec['orientation'])
            assert [op[0] for op in ops] == [dist.isend if op == 'send' else dist.irecv for op in order]
            assert all(op[2:] == (rank ^ 1, group) for op in ops)
            assert now >= payload.item()
            work = MagicMock()
            current.update(work=work)
            current['events'].append('batch')
            work.wait.side_effect = wait
            work.is_completed.side_effect = poll
            for op in order:
                getattr(group, op)()
            return [group._end_coalescing()]

        def wait():
            assert inside_stream and current['work'] is work
            current['events'].append('wait')

        def gather(source, axis, offsets, *, out):
            assert inside_stream and out is result and axis == 0 and current['events'][-1] == 'wait'
            order = p.operation_order(rank, stratum, current['spec']['orientation'])
            buffer = torch.empty_like.return_value if 'recv' in order else torch.zeros.return_value
            assert source is buffer.view.return_value
            current['events'].append('gather')

        def poll():
            assert not inside_stream and 'gather' in current['events'] and 'sync' not in current['events']
            current['events'].append('poll')
            return current['events'].count('poll') == 2

        def readback():
            assert current['events'][-1] == 'sync' and events[-1] == 'barrier'
            current['events'].append('readback')
            spec = current['spec']
            source_rank = rank ^ 1 if 'recv' in p.operation_order(rank, stratum, spec['orientation']) else rank
            return p.tokens(spec['wave_id'], source_rank)

        monkeypatch.setitem(sys.modules, 'torch', torch)
        monkeypatch.setattr(worker, 'raw', clock)
        monkeypatch.setattr(worker, 'rendezvous', rendezvous)
        monkeypatch.setattr(worker, 'pin_all_threads', lambda cpus: events.append(('pin all', cpus)))
        monkeypatch.setattr(worker.os, 'sched_getaffinity', lambda tid: request['helpers'])
        monkeypatch.setattr(worker, 'thread_affinities', lambda: {str(worker.get_native_id()): request['requested']})
        monkeypatch.setattr(worker, 'pin', lambda cpus: events.append(('pin', cpus)) or cpus)
        monkeypatch.setattr(worker, 'native_nccl_environment', lambda: dict(
            p.TARGET_TRANSPORT['environment'], NCCL_DEBUG_FILE=str(tmp_path / f'{mode}.nccl.%h.%p.log')))
        torch.empty.side_effect = lambda *a, device, **kw: payload if device == 'cpu' else result
        dist.P2POp.side_effect = lambda *args: args
        dist.all_reduce.side_effect = lambda *args, **kw: events.append('reduce')
        dist.ProcessGroup = PG
        dist.new_group.return_value = group
        dist.barrier.side_effect = barrier
        dist.broadcast.side_effect = broadcast
        payload.fill_.side_effect = register
        dist.batch_isend_irecv.side_effect = issue
        cuda.Stream.return_value = consumer
        cuda.stream.side_effect = consumer_context
        cuda.nvtx.range.side_effect = scope
        cuda.current_stream.return_value.query.return_value = ready
        torch.index_select.side_effect = gather
        consumer.synchronize.side_effect = lambda: current['events'].append('sync')
        result.tolist.side_effect = readback
        worker.capture(tmp_path, mode, 'fixture')
        assert [o['spec'] for o in observations] == expected
        rec = json.loads((tmp_path / f'{mode}-{rank}.json').read_bytes())
        initialization_log, = capsys.readouterr().out.splitlines()
        prefix = 'T05 initialization: '
        assert initialization_log.startswith(prefix)
        initial = json.loads(initialization_log.removeprefix(prefix))
        assert initial['rank'] == rank and initial['mode'] == mode
        assert set(initial) == {'rank', 'mode', 'waves', 'rendezvous'}
        assert set(initial['rendezvous']) == {str(w['wave_id']) for w in initialization}
        assert set(rec['rendezvous']) == {str(w['wave_id']) for w in waves}
        assert set(rec['waves']) == {str(w['wave_id']) for w in waves if pair in w['groups']}
        assert set(rec) == {'mode', 'registration', 'settings', 'waves', 'rendezvous'} | (
            {'baseline_calibration'} if mode == 'profile' else set())
        if mode == 'profile':
            assert list(rec['baseline_calibration']['anchors']) == ['clock0', 'clock1', 'clock2', 'clock3']
            assert list(rec['baseline_calibration']['probes']) == ['cal0', 'held', 'cal1']
            init_labels = [x for x in labels if x.startswith(f't05-init:{rank}:')]
            assert init_labels and all(x in labels for x in (
                f't05:{rank}:baseline:clock0', f't05:{rank}:0:consume'))
            assert max(labels.index(x) for x in init_labels) < labels.index(f't05:{rank}:baseline:clock0')
        assert (PG._end_coalescing, PG.send, PG.recv) == originals
        helpers = ('pin all', request['helpers'])
        bootstrap = [helpers, 'reduce', 'warm batch', 'warm wait', 'warm barrier',
                     *(['warm fill'] if rank == 0 else []), 'warm broadcast', helpers,
                     ('pin', request['requested'])]
        assert events[:len(bootstrap)] == bootstrap
        for i, obs in enumerate(observations):
            spec = obs['spec']
            if pair not in spec['groups']:
                assert not obs['events']
                continue
            stored = initial if i < len(initialization) else rec
            row = stored['waves'][str(spec['wave_id'])]
            source_rank = rank ^ 1 if 'recv' in p.operation_order(rank, stratum, spec['orientation']) else rank
            assert row['token'] == p.tokens(spec['wave_id'], source_rank)
            validate_query(row, mode, spec['trial'])
            limit = p.probe_limit(mode, spec['trial'])
            assert obs['events'] == ['batch', 'wait', 'gather', *(['poll'] * min(limit, 2)), 'sync', 'readback']
            assert row['poll_count'] == min(limit, 2)
            assert row['eligibility_path'] == ('profile_synchronize' if mode == 'profile' else
                                               'query_true' if ready else 'query_false_synchronize')
            rdv = stored['rendezvous'][str(spec['wave_id'])]
            assert rdv['receipt_ns'] < rdv['deadline_ns'] <= rdv['spin_exit_ns'] <= row['span_ns'][0]
            assert rdv['receipt_slack_ns'] > 0 and not rdv['deadline_missed']
        receipts.append(rec['settings']['affinity'])
    assert receipts[0] == receipts[1]


def test_probe_evaluator_end_to_end_five_missing_bounds():
    from analyze_cp_p2p_benchmark import wave_outcome

    report = acquisition()
    data = all_bounds()
    run = synthetic_scheduler([])
    healthy = screen.evaluate(report, data, run, critical=False)
    assert not healthy['missing_bounds'] and len(healthy['matched_skew_cells']) == 15
    assert all(c['retained'] == 10 and c['matched'] == 10 for c in healthy['matched_skew_cells'])
    assert not screen.skew_missing(healthy, 'fixture', ())
    for direct in (p.A, p.B):
        prices = healthy['directed_service'][direct]
        assert len(prices) == 8
        assert all(c['comparison_resolved'] and c['clean_envelope_ns'][0] > 0 for c in healthy['group_checks'][direct])
    for i, wave in enumerate(report['waves']):
        if wave['trial'] != 0 or [0, 1] not in wave['groups'] or wave['orientation']:
            continue
        c = wave['minimal'][1]
        c.update(query=None, polls=[[c['probe_start_ns'], True]], poll_count=1)
        spec = {k: wave[k] for k in ('groups', 'trial', 'repetition', 'orientation', 'wave_id', 'stratum')}
        report['waves'][i] = dict(wave_outcome(spec, wave['endpoints'], wave['minimal']), incomplete=False)
    rows = [r for w in report['waves'] if w['trial'] >= 0 for r in w['rows']]
    report['directed']['trials'] = [r for r in rows if r['stratum'] in (p.A, p.B)]
    report['grouped'] = [r for r in rows if r['stratum'] in (p.C, p.D)]
    refused = screen.evaluate(report, data, run, critical=False)
    assert refused['width'] is None and refused['width_verdict'] == 'unknown'
    assert set(refused['missing_bounds']) == {
        f'{regime} positive minimally instrumented {what} lower bound'
        for regime in (p.A, p.B) for what in ('service', 'grouped release')
    } | {f'{p.B} minimally instrumented concurrency comparison'}


@pytest.mark.parametrize('initial', [frozenset(), frozenset({'a' * 64})], ids=['empty', 'populated'])
def test_approvals_advance_without_rebinding_frozen_originals(tmp_path, monkeypatch, initial):
    import runpy
    import shutil
    import submit_cp_p2p_benchmark as submit
    from analyze_cp_p2p_benchmark import analyze
    from t05_spending_evidence import AXES, approved_axes

    # Exercise the real recursive source walk and digest computation on editable copies.
    src, capture = tmp_path / 'sources', tmp_path / 'capture'
    src.mkdir()
    capture.mkdir()
    for path in H.glob('*.py'):
        shutil.copyfile(path, src / path.name)
    monkeypatch.setattr(submit, 'HERE', src)
    original_root = submit.timing.ROOT
    original_trace_parser = submit.timing.TRACE_PARSER
    monkeypatch.setattr(submit.timing, '__file__', str(src / 'target_dense_timing_matrix.py'))
    harness = Path(__file__).resolve().relative_to(original_root)
    for rel in (harness, Path('tests/performance/analyze_nsys_cmd_kernel_breakdown.py')):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original_root / rel, tmp_path / rel)
    relocated_trace_parser = tmp_path / original_trace_parser.relative_to(original_root)
    relocated_trace_parser.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(original_trace_parser, relocated_trace_parser)
    monkeypatch.setattr(submit.timing, 'ROOT', tmp_path)
    monkeypatch.setattr(submit.timing, 'TRACE_PARSER', relocated_trace_parser)
    registry = src / 't05_spending_approvals.py'

    def install_registry(bounds):
        registry.write_text(f'CAPTURE_RELEASES = {approvals.CAPTURE_RELEASES!r}\nBOUNDS_APPROVALS = {bounds!r}\n')
        loaded = runpy.run_path(str(registry))
        assert loaded['CAPTURE_RELEASES'] == approvals.CAPTURE_RELEASES and loaded['BOUNDS_APPROVALS'] == bounds
        monkeypatch.setattr(approvals, 'BOUNDS_APPROVALS', loaded['BOUNDS_APPROVALS'])

    install_registry(initial)
    real_plan = submit.plan
    frozen_bytes = json.dumps(real_plan('sql-fixture'), sort_keys=True).encode()
    digest = sql_capture(capture, monkeypatch, source_plan=real_plan)
    report = json.loads(json.dumps(analyze(capture, digest)))
    reference = dict(path=capture.name, inventory_sha256=report['inventory_sha256'], plan_sha256=digest)
    manifest = put(tmp_path, 'approval.json', dict(format='t05-approved-bounds-v1', domain='H800_SXM',
                                                  case=p.CASE, axes=dict.fromkeys(AXES)))
    index = dict(bounds_approval=manifest)
    with pytest.raises(ValueError, match='no independently approved'):
        approved_axes(tmp_path, index)
    install_registry(approvals.BOUNDS_APPROVALS | {manifest['sha256']})
    assert json.dumps(real_plan('sql-fixture'), sort_keys=True).encode() == frozen_bytes
    screen.reopen_analysis(tmp_path, reference, report)
    assert approved_axes(tmp_path, index)[1].keys() == AXES.keys()
    for path in (src / 't05_spending_evidence.py', src / 'evaluate_t05_transport_sensitivity.py',
                 src / 'cp_p2p_benchmark.py', tmp_path / harness):
        original = path.read_bytes()
        path.write_bytes(original + b'\n# changed source\n')
        with pytest.raises(ValueError, match='foreign registration or instrument source'):
            screen.reopen_analysis(tmp_path, reference, report)
        path.write_bytes(original)
    for pins in (frozenset(['b' * 64]), [manifest['sha256']], manifest['sha256']):
        monkeypatch.setattr(approvals, 'BOUNDS_APPROVALS', pins)
        with pytest.raises(ValueError, match='no independently approved'):
            approved_axes(tmp_path, index)


def exhaust_probe(row):
    start = max(row['eligible'], row['gather_enqueued_ns']) + 100
    polls = [[start + i * p.PROBE_SPACING_NS, False] for i in range(p.PROBE_COUNT)]
    last = polls[-1][0]
    row.update(probe_start_ns=start, polls=polls, query=last, completed=False, poll_count=len(polls),
               stop_reason='budget_exhausted', sync_entry_ns=last, sync_return_ns=max(row['sync_return_ns'], last + 1))
    row['span_ns'][1] = row['sync_return_ns']


def test_warm_probe_must_cover_retained_exposure():
    from analyze_cp_p2p_benchmark import probe_qualification

    waves = acquisition()['waves']
    for w in waves:
        for row in w['minimal'].values():
            if w['trial'] in (-3, -2):
                row.update(polls=[[row['probe_start_ns'], True]], query=None, poll_count=1)
            elif w['trial'] >= 0:
                exhaust_probe(row)
    q = probe_qualification(waves)
    assert not q['passed'] and len(q['cells']) == 48
    for cell in q['cells']:
        assert len(cell['pairs']) == 6 and cell['median_abs_delta_ns'] == 0 and not cell['passed']
        assert cell['retained_count'] == len(cell['uncovered_retained']) == 30 and cell['qualified_retained_count'] == 0
        assert all(ret['poll_count'] == ret['negative_count'] == 16 and ret['covering_pair_count'] == 0
                   for ret in cell['uncovered_retained'])
        assert {ret['trial'] for ret in cell['uncovered_retained']} == set(range(10))


def test_warm_pairs_require_comparable_peer_arrivals():
    from analyze_cp_p2p_benchmark import clean_comparison, probe_qualification

    waves = acquisition()['waves']
    for w in waves:
        if w['stratum'] == p.B and w['trial'] in (-4, -1):
            for rank, row in w['minimal'].items():
                if rank % 2:
                    shift_control(row, 80_000)
            assert clean_comparison(w['minimal'])['post_spread_ns'] == 80_099
        elif w['stratum'] == p.B:
            assert clean_comparison(w['minimal'])['post_spread_ns'] == 99
    q = probe_qualification(waves)
    assert not q['passed'] and all(not c['pairs'] for c in q['cells'] if c['stratum'] == p.B)
    # Equal wave spreads do not imply equal lag at each endpoint: swap the late ranks.
    for w in waves:
        if w['stratum'] == p.B and w['trial'] in (-3, -2):
            for rank, row in w['minimal'].items():
                if not rank % 2:
                    shift_control(row, 80_000)
    q = probe_qualification(waves)
    assert not q['passed'] and all(not c['pairs'] for c in q['cells'] if c['stratum'] == p.B)


@pytest.mark.parametrize('stratum', [p.A, p.B])
@pytest.mark.parametrize('delta,passes', [(80_000, False), (25_000, True), (25_001, False)])
def test_warm_partner_swap_at_equal_wave_spread(stratum, delta, passes):
    from analyze_cp_p2p_benchmark import clean_comparison, probe_qualification, wave_outcome

    report = hardware_schedule_report()
    for spec, w in zip(p.schedule(), report['waves']):
        trial = spec['trial']
        if spec['stratum'] != stratum or trial not in (-4, -3, -2, -1):
            continue
        probed = bool(p.probe_limit('minimal', trial))
        for a, b in spec['groups']:
            for r, late in ((a, probed), (b, not probed)):
                # Swap the last endpoint in each pair while leaving every batch entry at origin + 1.
                origin = w['minimal'][r]['span_ns'][0]
                row = control(spec['wave_id'], (a, b)[spec['orientation']], trial,
                              eligible=100 + (delta if late else 0), query=100_000, after=200_000)
                w['minimal'][r] = dict(shift_control(row, origin), incomplete=False)
        assert clean_comparison(w['minimal'])['post_spread_ns'] == 99 + delta
        w.update(wave_outcome(spec, w['endpoints'], w['minimal']))
        assert 'rows' in w and 'rejected' not in w
    q = report['probe_qualification'] = probe_qualification(report['waves'])
    cells = [c for c in q['cells'] if c['stratum'] == stratum]
    assert len(cells) == 16 and q['passed'] is passes
    assert all(c['passed'] is passes and len(c['pairs']) == (6 if passes else 0) for c in cells)
    if passes:
        assert all(pair['arrival_lag_diff_ns'] == delta and pair['spread_diff_ns'] == 0
                   for c in cells for pair in c['pairs'])
        screen.check_acquisition(report)
        assert len(screen.transport(report)[stratum]['prices']['lower']) == 8
    else:
        for reader in (screen.check_acquisition, screen.transport):
            with pytest.raises(screen.MissingBound, match='reproduced probe qualification'):
                reader(report)


def test_qualification_requires_covering_path_and_median():
    from analyze_cp_p2p_benchmark import probe_qualification

    waves = acquisition()['waves']
    warm = next(w for w in waves if w['stratum'] == p.D and w['trial'] == -3)
    ret = next(w for w in waves if w['stratum'] == p.D and w['trial'] == 0)
    row = warm['minimal'][0]
    exhaust_probe(row)
    row['sync_return_ns'] += 80_000
    row['span_ns'][1] = row['sync_return_ns']
    q = probe_qualification(waves)
    assert q['passed']
    ret['minimal'][0]['eligibility_path'] = 'query_false_synchronize'
    q = probe_qualification(waves)
    cell = next(c for c in q['cells'] if c['stratum'] == p.D and c['rank'] == 0)
    miss, = cell['uncovered_retained']
    assert not q['passed'] and miss['wave_id'] == ret['wave_id'] and miss['covering_pair_count'] == 0
    ret['minimal'][0]['eligibility_path'] = 'query_true'
    exhaust_probe(ret['minimal'][0])
    q = probe_qualification(waves)
    cell = next(c for c in q['cells'] if c['stratum'] == p.D and c['rank'] == 0)
    miss, = cell['uncovered_retained']
    assert not q['passed'] and not cell['passed'] and len(cell['pairs']) == 6 and cell['median_abs_delta_ns'] == 0
    assert miss['covering_pair_count'] == 1 and miss['covering_median_abs_delta_ns'] == 80_000
    assert cell['qualified_retained_count'] + 1 == cell['retained_count'] == 30


@pytest.mark.parametrize('field,value', [('launch', '1'), ('launch', None), ('blocking', 0), ('blocking', None),
                                         ('blocking', True), ('blocking', '1')])
def test_conflicting_communicator_mode_refused(tmp_path, monkeypatch, field, value):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch)
    file = tmp_path / 'minimal-0.json'
    data = json.loads(file.read_bytes())
    if field == 'launch':
        data['settings']['environment']['TORCH_NCCL_USE_COMM_NONBLOCKING'] = value
    else:
        data['settings']['nccl_options_blocking'] = value
    file.write_text(json.dumps(data))
    rehash(tmp_path, file.name)
    with pytest.raises(ValueError, match='foreign rank, trial inventory or runtime'):
        analyze(tmp_path, digest)


def test_linux_preexisting_and_late_thread_affinities():
    from cp_p2p_benchmark import local_cores

    if len(local_cores()) < 2:
        pytest.skip('need two physical cores for disjoint issuer and helper masks')
    # Isolate real affinity syscalls from pytest and the numerical libraries it already loaded.
    code = '''import os, threading
from cp_p2p_benchmark import local_cores, pin, pin_all_threads, thread_affinities, validate_thread_affinities
from cp_p2p_protocol import affinity_request
cores = local_cores()
if len(cores) > 8:
    a = affinity_request(cores, 0)
else:
    a = dict(policy='test_single_issuer', topology=cores, requested=cores[0][2][:1],
             helpers=sorted(cpu for _, _, cpus in cores[1:] for cpu in cpus))
issuer = threading.get_native_id()
stop = threading.Event()
early = threading.Thread(target=stop.wait)
early.start()
try:
    # Model an existing helper left on a reserved core; include its SMT siblings when available.
    os.sched_setaffinity(early.native_id, cores[0][2])
    early_mask = thread_affinities()[str(early.native_id)]
    pin_all_threads(a['helpers'])
    assert os.sched_getaffinity(early.native_id) == set(a['helpers'])
    pin(a['requested'])
    clean = thread_affinities()
    validate_thread_affinities(dict(a, threads_before=clean, threads_after=clean), issuer)
    late = threading.Thread(target=stop.wait)
    late.start()
    try:
        after = thread_affinities()
        assert after[str(late.native_id)] == a['requested']
        preexisting = {**clean, str(early.native_id): early_mask}
        for before, end in ((preexisting, clean), (clean, preexisting), (clean, after)):
            try:
                validate_thread_affinities(dict(a, threads_before=before, threads_after=end), issuer)
            except ValueError as exc:
                assert 'invalid issuer/helper thread affinity' in str(exc)
            else:
                raise AssertionError('accepted helper on issuer')
    finally:
        stop.set()
        late.join()
finally:
    stop.set()
    early.join()
'''
    subprocess.run([sys.executable, '-B', '-c', code], cwd=H, check=True)


@pytest.mark.parametrize('snapshot,late', [('threads_before', False), ('threads_after', False), ('threads_after', True)])
def test_sql_reopen_rejects_misplaced_helpers(tmp_path, monkeypatch, snapshot, late):
    from analyze_cp_p2p_benchmark import analyze

    # The archive reader always requires the eight-issuer capture topology, even on small test hosts.
    digest = sql_capture(tmp_path, monkeypatch)
    file = tmp_path / 'minimal-0.json'
    data = json.loads(file.read_bytes())
    settings = data['settings']
    affinity = settings['affinity']
    helper = str(settings['tid'] + (2000 if late else 1000))
    assert (helper not in affinity['threads_before']) is late
    affinity[snapshot][helper] = affinity['requested']
    file.write_text(json.dumps(data))
    rehash(tmp_path, file.name)
    with pytest.raises(ValueError, match='invalid issuer/helper thread affinity'):
        analyze(tmp_path, digest)


@pytest.mark.parametrize('next_deadline,reason', [(1_010_000_000, None), (0, 'deadline did not advance'),
                                                (1_001_000_000, 'spin overlaps next deadline creation'),
                                                (1_005_010_000, 'active endpoint overlaps next deadline creation')])
def test_minimal_wave_chronology_is_independent_of_profile(tmp_path, monkeypatch, next_deadline, reason):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True)
    for file in tmp_path.glob('minimal-*.json'):
        data = json.loads(file.read_bytes())
        for slot, deadline in enumerate((1_000_000_000, next_deadline)):
            shift_control(data['waves'][str(slot)], deadline - slot * 10_000_000)
            data['rendezvous'][str(slot)] = rendezvous_record(deadline)
        file.write_text(json.dumps(data))
        rehash(tmp_path, file.name)
    report = analyze(tmp_path, digest)
    assert report['waves'][0]['minimal'][0]['sync_return_ns'] == 1_000_016_999
    assert report['complete'] is (reason is None)
    if reason:
        assert all(reason in w['rejected'] and 'minimal chronology' in w['rejected'] and w['incomplete'] and 'rows' not in w
                   and 'common_device_ns' not in w for w in report['waves'])
        assert not report['directed']['trials']
    else:
        assert len(report['directed']['trials']) == 8 and all(not w['incomplete'] for w in report['waves'])


@pytest.mark.parametrize('fault', ['span', 'ready', 'post', 'consume', 'calibration', 'receipt'])
def test_profile_host_chronology(tmp_path, monkeypatch, fault):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch)
    file = tmp_path / 'profile-1.json'
    data = json.loads(file.read_bytes())
    row = data['waves']['0']
    if fault == 'span':
        shift_control(row, 2_000_000_000 - row['span_ns'][0])
    elif fault == 'ready':
        row['span_ns'][0] = after_barrier(320)
    elif fault == 'post':
        row['batch_return_ns'] = after_barrier(490)
    elif fault == 'consume':
        row['gather_enqueued_ns'] = after_barrier(490)
    elif fault == 'calibration':
        row['probes']['held'][0] = row['anchors']['clock2'] - 1
    else:
        data['rendezvous']['0'].update(receipt_ns=210, receipt_slack_ns=after_barrier(40))
    file.write_text(json.dumps(data))
    rehash(tmp_path, file.name)
    report = analyze(tmp_path, digest)
    wave, = report['waves']
    assert wave['incomplete'] and 'rows' not in wave and not report['directed']['trials'] and not report['complete']
    assert wave['endpoints'][1]['host_timing']['clock_bounds_ns'] == [10_101, 10_211, after_barrier(5301), after_barrier(5511)]
    if fault != 'receipt':
        assert wave['endpoints'][1]['incomplete']


@pytest.mark.parametrize('entry,returned,sync_end,reason', [
    (345, 475, 1000, 'consumer sync return precedes gather completion or release'),
    (450, 455, 5250, 'batch entry follows first nested issue'),
    (345, 455, 5250, 'batch return precedes group end'),
    (348, 467, 5159, 'consumer sync return precedes gather completion or release'),
    (348, 467, 5160, None),
], ids=['early-sync', 'late-entry-early-return', 'early-return', 'before-gather-only', 'inclusive-bounds'])
def test_profile_nested_calls_and_gather_reopen(tmp_path, monkeypatch, entry, returned, sync_end, reason):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True)
    file = tmp_path / 'profile-1.json'
    data = json.loads(file.read_bytes())
    row = data['waves']['0']
    # Set the calibration brackets for this counterexample. Relative to the barrier offset,
    # first issue is [342, 348], group end [467, 473], release [5040, 5290] and gather end [5160, 5290].
    row['anchors']['clock2'] += 2
    row['anchors']['clock3'] -= 2
    row['probes']['cal1'][0] -= 4
    row['probes']['cal1'][1] += 4
    row.update(batch_entry_ns=after_barrier(entry), batch_return_ns=after_barrier(returned),
               sync_return_ns=after_barrier(sync_end))
    row['span_ns'][1] = row['sync_return_ns']
    set_profile_poll(row, after_barrier(999), False, after_barrier(999))
    align_sql_tail(tmp_path, row)
    # The blocking consumer fence starts just after the query and ends at the sampled return.
    dbfile = tmp_path / 'rank1.sqlite'
    with sqlite3.connect(dbfile) as db:
        db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set end=? where correlationId=5114', (row['sync_return_ns'] - 101,))
    rehash(tmp_path, dbfile.name)
    file.write_text(json.dumps(data))
    rehash(tmp_path, file.name)
    report = analyze(tmp_path, digest)
    assert_two_wave_outcome(report, 'r1: ' + reason if reason else None)
    first, sibling = report['waves']
    assert first['incomplete'] is bool(reason) and first['endpoints'][1]['incomplete'] is bool(reason)
    assert not sibling['incomplete']
    if reason is None:
        assert first['endpoints'][1]['release'] == list(map(after_barrier, (5040, 5290)))


@pytest.mark.parametrize('creation_offset', [0, -1])
def test_profile_pre_barrier_clock1_by_deadline_creation(tmp_path, monkeypatch, creation_offset):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True)
    for file in tmp_path.glob('profile-*.json'):
        data = json.loads(file.read_bytes())
        c1 = data['waves']['1']['anchors']['clock1']
        data['rendezvous']['1'] = rendezvous_record(c1 + creation_offset + p.DEADLINE_LEAD_NS,
                                                   data['rendezvous']['1']['measure_barrier_exit_ns'])
        file.write_text(json.dumps(data))
        rehash(tmp_path, file.name)
    report = analyze(tmp_path, digest)
    if creation_offset == 0:
        assert_two_wave_outcome(report, None)
    else:
        assert not report['complete'] and not report['directed']['trials']
        assert 'rendezvous:' in report['waves'][1]['rejected']
        assert all(w['incomplete'] and 'calibration overlaps deadline creation' in w['rejected'] and 'rows' not in w
                   for w in report['waves'])


def test_profile_same_issuer_clock3_before_next_clock0(tmp_path, monkeypatch):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True)
    dbfile = tmp_path / 'rank1.sqlite'
    # Keep clock0 consistent with its RAW anchor, but start 10 ns before this issuer's prior clock3.
    with sqlite3.connect(dbfile) as db:
        db.execute("update NVTX_EVENTS set start=?,end=? where text='t05:1:1:clock0'",
                   (after_barrier(5400), after_barrier(5402)))
    rehash(tmp_path, dbfile.name)
    file = tmp_path / 'profile-1.json'
    data = json.loads(file.read_bytes())
    data['waves']['1']['anchors']['clock0'] = after_barrier(5501)
    file.write_text(json.dumps(data))
    rehash(tmp_path, file.name)
    report = analyze(tmp_path, digest)
    assert not report['complete'] and not report['directed']['trials']
    for w in report['waves']:
        assert w['incomplete'] and 'rows' not in w and 'common_device_ns' not in w
        assert 'r1 clock3 overlaps next clock0' in w['rejected'] and 'rejected' not in w['endpoints'][1]


@pytest.mark.parametrize('forged', [True, False])
def test_direct_hardware_reader_refuses_missing_warm_arms_and_rendezvous(forged):
    from analyze_cp_p2p_benchmark import probe_qualification

    report = hardware_schedule_report()
    for w in report['waves']:
        if w['trial'] == -3:
            w['minimal'] = {}
        del w['rendezvous']
    qualification = probe_qualification(report['waves'])
    assert not qualification['passed']
    report['probe_qualification'] = dict(qualification, passed=forged)
    assert report['complete'] is True
    for reader in (screen.check_acquisition, screen.transport):
        with pytest.raises(screen.MissingBound):
            reader(report)


@pytest.mark.parametrize('fault', ['warm_query', 'profile_query', 'qualification', 'policy', 'receipt', 'chronology'])
def test_direct_hardware_reader_rechecks_individual_evidence(fault):
    report = hardware_schedule_report()
    w = report['waves'][0]
    if fault == 'warm_query':
        w['minimal'][0]['poll_count'] += 1
    elif fault == 'profile_query':
        w['endpoints'][0]['host_timing']['stop_reason'] = 'no_poll_control'
    elif fault == 'qualification':
        report['probe_qualification']['cells'][0]['qualified_retained_count'] -= 1
    elif fault == 'policy':
        report['capture_policy']['warm_pair_match_eligibility_path'] = False
    elif fault == 'receipt':
        w['endpoints'][0]['host_timing']['clock_bounds_ns'][1] = w['rendezvous']['profile'][0]['receipt_ns'] + 1
    else:
        # The local spin and span are valid, but one rank's final calibration overlaps wave 1.
        w['endpoints'][0]['host_timing']['clock_bounds_ns'][3] = report['waves'][1]['rendezvous']['profile'][0]['receipt_ns'] + 1
    with pytest.raises(screen.MissingBound):
        screen.check_acquisition(report)


@pytest.mark.parametrize('mutation,reason', [
    ('intact', None), ('first-touch', None), ('missing-clocks', 'profile clock bounds'),
    ('missing-span', 'span_ns'), ('incomplete-first-touch', 'complete trace slots'),
    ('stale-warm-outcome', 'reproduced scheduled wave outcome'),
])
def test_direct_hardware_readers_require_warm_evidence(mutation, reason):
    from analyze_cp_p2p_benchmark import rank_records, wave_outcome

    report = json.loads(json.dumps(hardware_schedule_report()))
    spec = next(p.schedule())
    w = report['waves'][0]
    assert w['trial'] == spec['trial'] == -5 and w['incomplete'] is False
    if mutation == 'missing-clocks':
        for wave in report['waves']:
            for ep in wave['endpoints'].values():
                del ep['host_timing']['clock_bounds_ns']
    elif mutation == 'missing-span':
        del w['endpoints']['0']['host_timing']['span_ns']
    elif mutation in ('first-touch', 'incomplete-first-touch', 'stale-warm-outcome'):
        incomplete = mutation == 'incomplete-first-touch'
        w['endpoints']['0'].update(incomplete=incomplete,
                                   rejected='missing SQLite scope slot' if incomplete else 'unrelated activity in measured device interval')
        if mutation != 'stale-warm-outcome':
            outcome = wave_outcome(spec, rank_records(w['endpoints']), rank_records(w['minimal']))
            w['rejected'] = outcome['rejected']
            del w['rows']
    for reader in (screen.check_acquisition, screen.transport):
        if reason:
            with pytest.raises(screen.MissingBound, match=reason):
                reader(report)
        else:
            result = reader(report)
            if reader is screen.transport:
                assert all(len(result[k]['prices']['lower']) == 8 for k in (p.A, p.B))


@pytest.mark.parametrize('field', ['endpoints', 'minimal'])
@pytest.mark.parametrize('invalid', ['missing-flag', 'falsey-integer', 'non-record'])
def test_warm_slots_need_explicit_boolean_verdicts(field, invalid):
    from analyze_cp_p2p_benchmark import completeness, probe_qualification

    report = hardware_schedule_report()
    w = next(w for w in report['waves'] if w['trial'] == -3)
    if invalid == 'missing-flag':
        del w[field][0]['incomplete']
    elif invalid == 'falsey-integer':
        w[field][0]['incomplete'] = 0
    else:
        w[field][0] = None
    assert w['incomplete'] is False and not completeness(report['waves'], 8)[0]
    q = probe_qualification(report['waves'])
    cell = next(c for c in q['cells'] if (c['stratum'], c['orientation'], c['rank']) == (w['stratum'], 0, 0))
    assert not q['passed'] and not cell['passed'] and len(cell['pairs']) == 5
    with pytest.raises(screen.MissingBound, match='complete trace slots'):
        screen.check_acquisition(report)


def test_documented_query_examples():
    import re
    from analyze_cp_p2p_benchmark import validate_query

    guide = (H / 'CP_P2P_BENCHMARK.md').read_text()
    examples = [row for block in re.findall(r'^```json\n(.*?)\n```', guide, re.M | re.S) for row in json.loads(block)]
    assert [row['example'] for row in examples] == ['first true', 'false then true', 'no-poll control',
                                                   'exhausted before first poll']
    for row in examples:
        validate_query(row, 'minimal', row['trial'])


def set_profile_poll(row, q, done, sync_entry):
    row.update(probe_start_ns=q, polls=[[q, done]], poll_count=1, query=None if done else q, completed=done,
               stop_reason='completed' if done else 'budget_exhausted', sync_entry_ns=sync_entry)
    row['span_ns'][1] = row['sync_return_ns'] = max(row['sync_return_ns'], sync_entry + 1)


def align_sql_tail(directory, row, rank=1):
    """Move the fixture's actual CUDA calls when changing a RAW poll/sync boundary."""
    file = directory / f'rank{rank}.sqlite'
    with sqlite3.connect(file) as db:
        (q, done), = row['polls']
        db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set start=?,end=?,returnValue=? where correlationId=5092',
                   (q - 101, q - 100, 0 if done else 600))
        sync = row['sync_entry_ns']
        db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set start=?,end=? where correlationId=5114',
                   (sync - 100, sync - 99))
    rehash(directory, file.name)


@pytest.mark.parametrize('activity,timing', [('memcpy', None), (None, 'sync'), ('memcpy', 'sync'), ('memcpy', 'batch'),
                                          ('wait', None), ('wait', 'poll'), ('memcpy', 'post')])
def test_warm_activity_cannot_mask_profile_timing(tmp_path, monkeypatch, activity, timing):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_trial=-5)
    path = tmp_path / 'rank1.sqlite'
    expected = []
    with sqlite3.connect(path) as db:
        if activity == 'memcpy':
            db.execute('create table CUPTI_ACTIVITY_KIND_MEMCPY(start,end,streamId,globalPid,correlationId,deviceId,contextId,bytes)')
            db.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(?,?,?,?,?,?,?,?)',
                       (after_barrier(410), after_barrier(415), 44, 101 << 24, 9876, 1, 1, 152))
            expected.append('unrelated activity in measured device interval')
        elif activity == 'wait':
            for col in ('start', 'end'):
                db.execute(f'alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column {col}')
            db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(1,3,22,?,9876,?,?)',
                       (101 << 24, after_barrier(266), after_barrier(267)))
            expected.append('unexplained wait on measured stream')
        if timing == 'post':
            db.execute('update CUPTI_ACTIVITY_KIND_KERNEL set end=? where correlationId=210', (after_barrier(4500),))
            expected = ['no ordered local PG prerequisite', *expected, 'contradictory effective-post witnesses',
                        'submission fence API returned before readiness marker completion']
    rehash(tmp_path, path.name)
    file = tmp_path / 'profile-1.json'
    data = json.loads(file.read_bytes())
    row = data['waves']['0']
    if timing == 'sync':
        row['sync_return_ns'] = row['span_ns'][1] = after_barrier(1000)
        set_profile_poll(row, after_barrier(999), False, after_barrier(999))
        align_sql_tail(tmp_path, row)
        expected.extend(['consumer sync return precedes gather completion or release',
                         'consumer fence API returned before gather completion or release'])
    elif timing == 'batch':
        row.update(batch_entry_ns=after_barrier(450), batch_return_ns=after_barrier(455))
        expected.extend(['batch entry follows first nested issue', 'batch return precedes group end'])
    elif timing == 'poll':
        set_profile_poll(row, after_barrier(999), True, after_barrier(999))
        align_sql_tail(tmp_path, row)
        expected.extend(['successful profile poll returned before Work completion',
                         'successful profile poll API returned before Work completion',
                         'consumer fence API returned before gather completion or release'])
    file.write_text(json.dumps(data))
    rehash(tmp_path, file.name)
    report = analyze(tmp_path, digest)
    first, sibling = report['waves']
    ep = first['endpoints'][1]
    assert ep['rejected'] == '; '.join(expected) and 'rows' not in first
    assert ep['incomplete'] is first['incomplete'] is (timing is not None)
    assert report['complete'] is (timing is None)
    assert not sibling['incomplete'] and len(sibling['rows']) == 4 and report['directed']['trials'] == sibling['rows']


@pytest.mark.parametrize('left,right', [('clock0', 'cal0'), ('cal0', 'clock1'), ('clock1', 'ready'), ('ready', 'post'),
                                       ('post', 'wait'), ('wait', 'consume'), ('consume', 'clock2'), ('clock2', 'held'),
                                       ('held', 'cal1'), ('cal1', 'clock3')])
def test_issuer_scope_order(left, right):
    from cp_p2p_profile import Profile, ProfileSlotError

    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, rank=1, raw_only=True, nccl_pairs=True)
        db.execute('update NVTX_EVENTS set end=(select start+1 from NVTX_EVENTS where text=?) where text=?',
                   ('t05:1:0:' + right, 't05:1:0:' + left))
        with pytest.raises(ProfileSlotError, match=f'{left} overlaps {right}'):
            Profile(db, dict(rank=1, pid=101, tid=101, resolution_ns=1)).endpoint(0, raw)


@pytest.mark.parametrize('probe', ['cal0', 'held', 'cal1'])
@pytest.mark.parametrize('side', ['start', 'end'])
def test_probe_raw_bracket_uncertainty(probe, side):
    from cp_p2p_profile import Profile, ProfileSlotError

    with sqlite3.connect(':memory:') as db:
        raw = trace_endpoint(db, rank=1, raw_only=True, nccl_pairs=True)
        prof = Profile(db, dict(rank=1, pid=101, tid=101, resolution_ns=1))
        scopes = prof.scopes[0]
        clock = p.ClockMap([(scopes[n]['start'], scopes[n]['end'], t) for n, t in raw['anchors'].items()], 1)
        # RAW-before may reach the latest possible scope entry, RAW-after the earliest possible return.
        index = 0 if side == 'start' else 1
        raw['probes'][probe][index] = clock.host(scopes[probe][side])[1 - index]
        assert prof.endpoint(0, raw)['calibration'][probe]['raw_ns'] == raw['probes'][probe]
        raw['probes'][probe][index] += 1 if side == 'start' else -1
        with pytest.raises(ProfileSlotError, match=probe + ' scope or synchronization fence outside RAW probe bracket'):
            prof.endpoint(0, raw)


def test_calibration_fence_before_clock1_reopen(tmp_path, monkeypatch):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True)
    path = tmp_path / 'rank1.sqlite'
    with sqlite3.connect(path) as db:
        db.execute("update NVTX_EVENTS set end=10191 where text='t05:1:0:cal0'")
        db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set end=10190 where correlationId=20')
    rehash(tmp_path, path.name)
    report = analyze(tmp_path, digest)
    assert_two_wave_outcome(report, 'cal0 overlaps clock1')
    assert report['waves'][0]['endpoints'][1]['incomplete'] and not report['waves'][1]['incomplete']


@pytest.mark.parametrize('done,offset', [(True, -1), (True, 0), (False, 0), (False, 1)])
def test_profile_poll_completion_reopen(tmp_path, monkeypatch, done, offset):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True)
    file = tmp_path / 'profile-1.json'
    data = json.loads(file.read_bytes())
    ep = analyze(tmp_path, digest)['waves'][0]['endpoints'][1]
    assert ep['gather_start_ns'][1] < ep['release'][1]
    bound = (ep['release'][0] if done else ep['gather_start_ns'][1]) + offset
    # A true poll may *start* before Work completion and return within uncertainty.
    set_profile_poll(data['waves']['0'], after_barrier(999) if done else bound, done, bound)
    align_sql_tail(tmp_path, data['waves']['0'])
    if done:
        # The successful API can straddle completion; the subsequent fence returns after the gather.
        dbfile = tmp_path / 'rank1.sqlite'
        with sqlite3.connect(dbfile) as db:
            db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set end=? where correlationId=5092', (bound - 101,))
            db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set end=? where correlationId=5114', (after_barrier(5140),))
        rehash(tmp_path, dbfile.name)
    file.write_text(json.dumps(data))
    rehash(tmp_path, file.name)
    report = analyze(tmp_path, digest)
    reason = 'successful profile poll' if done else 'negative profile poll'
    assert_two_wave_outcome(report, reason if offset else None)
    assert report['waves'][0]['endpoints'][1]['incomplete'] is bool(offset)


def test_idle_spin_before_new_profile_clock_reopen(tmp_path, monkeypatch):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_pair_only=True)
    file = tmp_path / 'profile-2.json'
    data = json.loads(file.read_bytes())
    assert '0' not in data['waves']
    c0 = data['waves']['1']['anchors']['clock0']
    prev = data['rendezvous']['0']
    for offset in (0, 1):
        prev.update(spin_exit_ns=c0 + offset, spin_late_ns=c0 + offset - prev['deadline_ns'])
        file.write_text(json.dumps(data))
        rehash(tmp_path, file.name)
        report = analyze(tmp_path, digest)
        assert not report['complete']  # The delayed idle rank had not reached the measure barrier.
        if offset:
            assert all(w['incomplete'] and 'rows' not in w and 'common_device_ns' not in w and
                       'r2 previous spin overlaps next clock0' in w['rejected'] for w in report['waves'])
            assert not report['directed']['trials']
        else:
            assert 'barrier exited before all ranks' in report['waves'][0]['rejected']
            assert len(report['waves'][1]['rows']) == 4


def check_direct_readers(report, reason=None):
    for reader in (screen.check_acquisition, screen.transport):
        if reason:
            with pytest.raises(screen.MissingBound, match=reason):
                reader(report)
        elif reader is screen.transport:
            result = reader(report)
            assert all(len(result[k]['prices']['lower']) == 8 for k in (p.A, p.B))
        else:
            reader(report)


def rebuild_wave_diagnostics(spec, wave):
    from analyze_cp_p2p_benchmark import rank_records, wave_outcome

    rebuilt = wave_outcome(spec, rank_records(wave['endpoints']), rank_records(wave['minimal']))
    for field in ('rejected', 'rows', 'common_device_ns', 'minimal_comparison'):
        if field in rebuilt:
            wave[field] = rebuilt[field]
        else:
            wave.pop(field, None)


def test_idle_spin_before_new_profile_clock_direct():
    report = json.loads(json.dumps(hardware_schedule_report()))
    left, right = report['waves'][29:31]
    assert '2' not in left['endpoints']
    c0 = right['endpoints']['2']['host_timing']['clock_bounds_ns'][0]
    rdv = left['rendezvous']['profile']['2']
    for offset in (0, 1):
        rdv.update(spin_exit_ns=c0 + offset, spin_late_ns=c0 + offset - rdv['deadline_ns'])
        check_direct_readers(report, 'barrier exited before all ranks')


@pytest.mark.parametrize('fault,reason', [('missing-token', 'token'), ('wrong-token', 'sentinel token mismatch'),
                                         ('bad-post-type', 'invalid effective post'), ('missing-post', 'post'),
                                         ('missing-token-on-first-touch', 'token'), ('no-device', 'device intervals'),
                                         ('bad-release', 'invalid usable release'), ('empty-rejection', 'endpoint rejection'),
                                         ('retained-rejection', 'endpoint rejection'), ('unexcused', 'unexcused wave rejection')])
def test_direct_warm_evidence_precedes_rejection(fault, reason):
    report = json.loads(json.dumps(hardware_schedule_report()))
    affected = 0
    for spec, w in zip(p.schedule(), report['waves']):
        if fault == 'missing-post':
            if spec['trial'] != -3:
                continue
        elif spec['wave_id'] != {'missing-token-on-first-touch': 0, 'retained-rejection': 5}.get(fault, 2):
            continue
        rank = next(iter(w['endpoints']))
        ep = w['endpoints'][rank]
        control = w['minimal'][rank]
        if fault in ('missing-token', 'missing-token-on-first-touch'):
            del control['token']
            if fault == 'missing-token-on-first-touch':
                ep['rejected'] = 'unrelated activity in measured device interval'
        elif fault == 'wrong-token':
            control['token'].reverse()
        elif fault == 'bad-post-type':
            ep['post'] = None
        elif fault == 'missing-post':
            del ep['post']
        elif fault == 'no-device':
            del ep['device']
        elif fault == 'bad-release':
            ep['release'] = None
        elif fault == 'unexcused':
            # Both endpoints are locally feasible; the sender's post precludes positive pair service.
            ep['post'][1] = w['endpoints']['1']['release'][0]
            ht = ep['host_timing']
            ht['eligible'] = ep['post'][1]
            ep['post_upper_witness_ns'] = dict.fromkeys(ep['post_upper_witness_ns'], ht['eligible'])
            # Calibrate a short raw kernel whose start upper is the delayed post.
            t = 1000
            upper = export_kernel_clock(ep).gpu(t)[1]
            export_kernel_clock(ep, ht['eligible'] - upper)
            ep['kernels'][0].update(api_start=t-5, api_end=t-2, start_ns=t, end_ns=t+1)
            ep['device'] = []
            set_profile_poll(ht, ht['eligible'], False, ht['eligible'])
        else:
            ep['rejected'] = ' ' if fault == 'empty-rejection' else 'unrelated activity in measured device interval'
        rebuild_wave_diagnostics(spec, w)
        affected += 1
    assert affected == (45 if fault == 'missing-post' else 1)
    check_direct_readers(report, reason)


@pytest.mark.parametrize('fault,reason', [('early-sync', 'release outside'), ('detached-host', 'batch entry follows'),
                                         ('early-release', 'release precedes'), ('release-lower', 'release outside'),
                                         ('early-interior', 'kernel interior outside'), ('late-interior', 'kernel interior outside'),
                                         ('empty-interior', 'kernel interior outside'), ('inclusive', None),
                                         ('true-before', 'successful profile poll'), ('true-equal', None),
                                         ('false-after', 'negative profile poll'), ('false-equal', None)])
def test_direct_profile_service_clock(fault, reason):
    report = json.loads(json.dumps(hardware_schedule_report()))
    spec = next(s for s in p.schedule() if s['stratum'] == p.A and s['trial'] == (0 if fault == 'early-sync' else -3))
    w = report['waves'][spec['wave_id']]
    ep = w['endpoints']['1']
    ht = ep['host_timing']
    lo, hi = ep['release']
    if fault == 'detached-host':
        for wave in report['waves']:
            for endpoint in wave['endpoints'].values():
                h = endpoint['host_timing']
                shift_control(h, 2_000_000_000)
                h['clock_bounds_ns'] = [v + 2_000_000_000 for v in h['clock_bounds_ns']]
            for rdv in wave['rendezvous']['profile'].values():
                for field in ('deadline_ns', 'receipt_ns', 'spin_exit_ns', 'measure_barrier_exit_ns'):
                    rdv[field] += 2_000_000_000
    elif fault == 'early-sync':
        ht['sync_return_ns'] = ht['span_ns'][1] = w['rendezvous']['profile']['1']['deadline_ns'] + 16_999
    elif fault == 'early-release':
        ep['release'] = [ep['post'][0] - 1] * 2
    elif fault == 'release-lower':
        ep['release'][0] = ep['post'][0] - 1
    elif fault == 'early-interior':
        ep['device'][0][0] = ht['batch_entry_ns'] - 1
    elif fault == 'late-interior':
        ep['device'][0][1] = lo + 1
    elif fault == 'empty-interior':
        ep['device'][0][1] = ep['device'][0][0]
    elif fault == 'inclusive':
        ep['post'] = [ht['batch_entry_ns']] * 2
        ep['post_upper_witness_ns']['device'] = ep['post'][1]
        ep['device'] = [[ht['batch_entry_ns'], lo]]
        ht['span_ns'][1] = ht['sync_return_ns'] = lo
    elif fault.startswith('true'):
        set_profile_poll(ht, lo - 100, True, lo - (fault == 'true-before'))
    else:
        q = hi + (fault == 'false-after')
        set_profile_poll(ht, q, False, q)
    if fault not in ('early-sync', 'detached-host'):
        rebuild_wave_diagnostics(spec, w)
    check_direct_readers(report, reason)


@pytest.mark.parametrize('mutation', ['changed', 'missing'])
def test_direct_minimal_comparison_diagnostic(mutation):
    report = json.loads(json.dumps(hardware_schedule_report()))
    wave = next(w for w in report['waves'] if w['stratum'] == p.B and w['trial'] == 0)
    if mutation == 'changed':
        wave['minimal_comparison']['max_eligible_ns'] = -4
    else:
        del wave['minimal_comparison']
    check_direct_readers(report, 'reproduced scheduled wave outcome')


@pytest.mark.parametrize('shift,reason', [(0, None), (2502, None), (2503, 'drift'), (3_500_000, 'drift'),
                                          (10_000_000, 'owned by blocks 0 and 1')])
def test_same_trace_chronology_and_ownership(tmp_path, monkeypatch, shift, reason):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True)
    file = tmp_path / 'rank1.sqlite'
    with sqlite3.connect(file) as db:
        db.execute("update NVTX_EVENTS set start=start-?,end=end-? where text like 't05:1:1:%'", (shift, shift))
        if shift == 10_000_000:
            for table in ('RUNTIME', 'KERNEL', 'SYNCHRONIZATION', 'CUDA_EVENT'):
                db.execute(f'delete from CUPTI_ACTIVITY_KIND_{table} where correlationId>=10000')
        else:
            for table in ('RUNTIME', 'KERNEL'):
                db.execute(f'update CUPTI_ACTIVITY_KIND_{table} set start=start-?,end=end-? where correlationId>=10000',
                           (shift, shift))
    rehash(tmp_path, file.name)
    report = analyze(tmp_path, digest)
    assert report['complete'] is (reason is None)
    for w in report['waves']:
        if reason:
            assert w['incomplete'] and reason in w['rejected'] and 'rows' not in w and 'common_device_ns' not in w
            if shift == 10_000_000:
                assert all(kind + ' owned by' in w['rejected'] for kind in ('activity', 'CUDA call'))
        else:
            assert len(w['rows']) == 4 and not w['incomplete']


def test_owned_cuda_evidence_includes_calibration_and_tail(tmp_path, monkeypatch):
    from cp_p2p_profile import Profile

    sql_capture(tmp_path, monkeypatch, bidirectional=True)
    rec = json.loads((tmp_path / 'profile-1.json').read_bytes())
    with sqlite3.connect(tmp_path / 'rank1.sqlite') as db:
        prof = Profile(db, rec['settings'])
        baseline = prof.baseline_block(rec['baseline_calibration'])
        prof.endpoint(0, rec['waves']['0'], p.D, measure_barrier_exit_ns=rec['rendezvous']['0']['measure_barrier_exit_ns'])
        block = prof.blocks[0]
        assert len(baseline.activities) == 3 and len(baseline.calls) == 6
        assert {key[1] for key in block.calls} == {
            15, 20, 5225, 5230, 5325, 5330, 210, 246, 250, 254, 258, 261, 264, 270, 291, 294,
            310, 388, 405, 5050, 5092, 5114,
        }
        assert {key[5] for key in block.activities} == {15, 5225, 5325, 210, 270, 405}
        assert baseline.calls.isdisjoint(block.calls) and baseline.activities.isdisjoint(block.activities)


@pytest.mark.parametrize('bidirectional', [False, True], ids=['A', 'C'])
@pytest.mark.parametrize('case', ['quiet', 'helper-kernel', 'memcpy', 'outside', 'no-baseline', 'bad-baseline',
                                  'late-baseline', 'baseline-equal', 'baseline-plus-one', 'missing-right'])
def test_isolation_with_idle_baseline(tmp_path, monkeypatch, bidirectional, case):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_pair_only=True, bidirectional=bidirectional)
    rank, pid = 2, 102 << 24
    file = tmp_path / 'rank2.sqlite'
    if case == 'no-baseline':
        file = tmp_path / 'profile-2.json'
        rec = json.loads(file.read_bytes())
        del rec['baseline_calibration']
        file.write_text(json.dumps(rec))
    else:
        with sqlite3.connect(file) as db:
            if case in ('helper-kernel', 'outside'):
                a = after_barrier(300 + (80_000 if case == 'outside' else 0))
                db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,0,0)', (a-10, a-8, pid+500, 7999))
                db.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,22,?,7999,4,?,1)', (a, a+400, pid, rank))
            elif case == 'memcpy':
                db.execute('create table CUPTI_ACTIVITY_KIND_MEMCPY(start,end,streamId,globalPid,correlationId,deviceId,contextId)')
                db.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(?,?,90,?,0,2,7)',
                           (after_barrier(220), after_barrier(230), pid))
            elif case == 'bad-baseline':
                db.execute('delete from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=8020')
            elif case == 'missing-right':
                db.execute('delete from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=10020')
            elif case in ('late-baseline', 'baseline-equal', 'baseline-plus-one'):
                jf = tmp_path / 'profile-2.json'
                rec = json.loads(jf.read_bytes())
                baseline = rec['baseline_calibration']
                first = json.loads((tmp_path / 'profile-0.json').read_bytes())['waves']['0']['anchors']['clock0']
                shift = 10_000 if case == 'late-baseline' else first - baseline['anchors']['clock3'] + (case == 'baseline-plus-one')
                for table, where in [('NVTX_EVENTS', "text like 't05:2:baseline:%'"),
                                     ('CUPTI_ACTIVITY_KIND_KERNEL', 'correlationId between 8000 and 8999'),
                                     ('CUPTI_ACTIVITY_KIND_RUNTIME', 'correlationId between 8000 and 8999')]:
                    db.execute(f'update {table} set start=start+?,end=end+? where {where}', (shift, shift))
                for k in baseline['anchors']:
                    baseline['anchors'][k] += shift
                for v in baseline['probes'].values():
                    v[:] = [t + shift for t in v]
                jf.write_text(json.dumps(rec))
                rehash(tmp_path, jf.name)
    rehash(tmp_path, file.name)
    report = analyze(tmp_path, digest)
    w, sibling = report['waves']
    if case in ('quiet', 'outside', 'baseline-equal'):
        assert report['complete'] and len(w['rows']) == (2 if bidirectional else 1)
    else:
        assert not report['complete'] and w['incomplete'] and 'rows' not in w
        assert ('activity on idle r2' if case in ('helper-kernel', 'memcpy') else
                'first deadline creation' if case == 'late-baseline' else 'first clock0' if case == 'baseline-plus-one' else
                'r2 lacks bracketing' if case == 'missing-right' else 'r2 baseline') in w['rejected']
    assert sibling['incomplete'] is (case in ('missing-right', 'memcpy'))
    if case == 'memcpy':
        assert 'does not resolve to reported device' in sibling['rejected']


@pytest.mark.parametrize('fault,reason', [('drift', 'drift'), ('cal0', 'proven completion'),
                                         ('c10d', 'c10d record'), ('sync-and-token', 'consumer sync return'),
                                         ('minimal-token', 'sentinel'), ('profile-token', 'sentinel')])
def test_mandatory_warm_evidence(tmp_path, monkeypatch, fault, reason):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_trial=-5)
    if fault in ('cal0', 'c10d'):
        path = tmp_path / 'rank1.sqlite'
        with sqlite3.connect(path) as db:
            db.execute('delete from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=?', (20 if fault == 'cal0' else 246,))
    else:
        path = tmp_path / ('minimal-1.json' if fault == 'minimal-token' else 'profile-1.json')
        rec = json.loads(path.read_bytes())
        row = rec['waves']['0']
        if fault == 'drift':
            row['anchors']['clock0'] -= 50
        else:
            row['token'][0] = p.POISON
            if fault == 'sync-and-token':
                row['span_ns'][1] = row['sync_return_ns'] = after_barrier(1000)
        path.write_text(json.dumps(rec))
    rehash(tmp_path, path.name)
    report = analyze(tmp_path, digest)
    assert_two_wave_outcome(report, reason)
    assert report['waves'][0]['incomplete'] and not report['waves'][1]['incomplete']
    if fault == 'sync-and-token':
        assert 'sentinel token mismatch' in report['waves'][0]['rejected']


@pytest.mark.parametrize('field', ['rejected', 'incomplete'])
@pytest.mark.parametrize('mode', ['minimal', 'profile'])
def test_worker_cannot_supply_verdict(tmp_path, monkeypatch, field, mode):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_trial=-5)
    path = tmp_path / f'{mode}-1.json'
    record = json.loads(path.read_bytes())
    row = record['waves']['0']
    row[field] = False
    del row['token']
    path.write_text(json.dumps(record))
    rehash(tmp_path, path.name)
    report = analyze(tmp_path, digest)
    assert_two_wave_outcome(report, 'worker record contains analyzer-owned field')
    assert report['waves'][0]['incomplete']
    assert f"missing {mode} field: 'token'" in report['waves'][0]['rejected']


@pytest.mark.parametrize('witness', ['submission_fence', 'eligible', 'late-ready'])
def test_post_eligibility_upper_witness(tmp_path, monkeypatch, witness):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True)
    path = tmp_path / 'rank1.sqlite'
    with sqlite3.connect(path) as db:
        end = after_barrier(1800 if witness == 'late-ready' else 500)
        db.execute('update CUPTI_ACTIVITY_KIND_KERNEL set end=? where correlationId=210', (end,))
        db.execute('update CUPTI_ACTIVITY_KIND_KERNEL set start=? where correlationId=270', (end+100,))
    rehash(tmp_path, path.name)
    if witness == 'eligible':
        rowfile = tmp_path / 'profile-1.json'
        rec = json.loads(rowfile.read_bytes())
        rec['waves']['0']['eligible'] = after_barrier(581)  # Inside the calibrated fence-return interval.
        rowfile.write_text(json.dumps(rec))
        rehash(tmp_path, rowfile.name)
    report = analyze(tmp_path, digest)
    assert_two_wave_outcome(report, 'contradictory effective-post witnesses' if witness == 'late-ready' else None)
    if witness != 'late-ready':
        ep = report['waves'][0]['endpoints'][1]
        hi = ep['post_upper_witness_ns']
        assert ep['post'][0] < ep['post'][1] == hi[witness] <= ep['host_timing']['eligible']
        assert (hi['submission_fence'] < hi['eligible']) is (witness == 'submission_fence')


@pytest.mark.parametrize('case,reason', [
    ('intact', None), ('no-query-activity', None), ('trailing-tolist', None), ('zero-polls', None),
    ('result', 'EventQuery'), ('event-id', 'EventQuery target'), ('instance', 'recording instance'),
    ('api-event', 'EventQuery target'), ('submission-stream', 'StreamSynchronize target'),
    ('consumer-stream', 'StreamSynchronize target'), ('late-sync', 'StreamSynchronize'),
    ('early-query', 'EventQuery'), ('missing-tail', 'polls or fences'), ('extra-query', 'polls or fences'),
    ('extra-fence', 'polls or fences'), ('overlap', 'unordered post-gather'), ('cross-clock2', 'crosses clock2'),
])
def test_post_gather_issuer_tail(tmp_path, monkeypatch, case, reason):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_trial=-5)
    path = tmp_path / 'rank1.sqlite'
    pid, origin = 101 << 24, after_barrier(0)
    with sqlite3.connect(path) as db:
        if case == 'no-query-activity':
            db.execute('delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=5092')
        elif case in ('trailing-tolist', 'extra-query', 'extra-fence', 'cross-clock2'):
            stamp = origin + (5195 if case == 'trailing-tolist' else 5160 if case == 'cross-clock2' else 5108)
            api = 9 if case == 'extra-query' else 8
            db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?,?)',
                       (stamp, origin+5201 if case == 'cross-clock2' else stamp+1, pid+101, 7998, api, 0))
        elif case == 'missing-tail':
            for table in ('RUNTIME', 'SYNCHRONIZATION'):
                db.execute(f'delete from CUPTI_ACTIVITY_KIND_{table} where correlationId in (5050,5092,5114)')
        elif case == 'result':
            db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set returnValue=0 where correlationId=5092')
        elif case == 'instance':
            for table, corr, instance in (('CUDA_EVENT', 310, 12), ('SYNCHRONIZATION', 5092, 13)):
                db.execute(f'alter table CUPTI_ACTIVITY_KIND_{table} add column cudaEventSyncId')
                if table == 'CUDA_EVENT':
                    db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,1,22,?,310,12)', (pid,))
                else:
                    db.execute(f'update CUPTI_ACTIVITY_KIND_{table} set cudaEventSyncId=? where correlationId=?',
                               (instance, corr))
        elif case == 'api-event':
            db.execute('alter table CUPTI_ACTIVITY_KIND_RUNTIME add column eventId')
            db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set eventId=7 where correlationId=5092')
        elif case == 'event-id':
            db.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set eventId=7 where correlationId=5092')
        elif case in ('submission-stream', 'consumer-stream'):
            db.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set streamId=44 where correlationId=?',
                       (5050 if case == 'submission-stream' else 5114,))
        elif case == 'late-sync':
            db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set end=? where correlationId=5114', (origin+5180,))
        elif case == 'early-query':
            db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set start=? where correlationId=5092', (origin+4800,))
        elif case == 'overlap':
            db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set end=? where correlationId=5092', (origin+5115,))
        elif case == 'zero-polls':
            # One preempted poll delays every rank's barrier and post-measure calibration.
            delay = p.PROBE_TIME_NS
            for rank in range(8):
                jf = tmp_path / f'profile-{rank}.json'
                rec = json.loads(jf.read_bytes())
                row = rec['waves']['0']
                if rank == 1:
                    row.update(completed=None, query=None, polls=[], poll_count=0)
                    row['sync_entry_ns'] += delay
                    row['sync_return_ns'] += delay
                    row['span_ns'][1] += delay
                rec['rendezvous']['0']['measure_barrier_exit_ns'] += delay
                for key in ('clock2', 'clock3'):
                    row['anchors'][key] += delay
                for key in ('held', 'cal1'):
                    row['probes'][key] = [t + delay for t in row['probes'][key]]
                jf.write_text(json.dumps(rec))
                rehash(tmp_path, jf.name)
                trace = tmp_path / f'rank{rank}.sqlite'
                with sqlite3.connect(trace) as other:
                    for table, where in [('NVTX_EVENTS', f"text like 't05:{rank}:0:%'"),
                                         ('CUPTI_ACTIVITY_KIND_KERNEL', 'correlationId<8000'),
                                         ('CUPTI_ACTIVITY_KIND_RUNTIME', 'correlationId<8000')]:
                        other.execute(f'update {table} set start=start+?,end=end+? where {where} and start>=?',
                                      (delay, delay, origin+5200))
                rehash(tmp_path, trace.name)
            for table in ('RUNTIME', 'SYNCHRONIZATION'):
                db.execute(f'delete from CUPTI_ACTIVITY_KIND_{table} where correlationId=5092')
            db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set start=start+?,end=end+? where correlationId=5114',
                       (delay, delay))
    rehash(tmp_path, path.name)
    report = analyze(tmp_path, digest)
    w, sibling = report['waves']
    assert len(sibling['rows']) == 4 and not sibling['incomplete']
    assert report['complete'] is (reason is None) and w['incomplete'] is (reason is not None)
    if reason:
        assert reason in w['rejected'] and 'rows' not in w
    else:
        assert len(w['rows']) == 4


@pytest.mark.parametrize('regime,orientation,src', [(p.A, 0, 0), (p.A, 1, 1), (p.B, 1, 7), (p.C, 0, 1), (p.D, 0, 6)])
@pytest.mark.parametrize('state,offset', [('positive', 0), ('positive', 1), ('blocking', 0), ('blocking', 1),
                                         ('no-poll', 0), ('no-poll', 1)])
def test_minimal_peer_completion_bound(regime, orientation, src, state, offset):
    groups = list(map(list, p.PAIRS)) if regime in (p.B, p.D) else [[0, 1]]
    w = dict(groups=groups, orientation=orientation, stratum=regime, wave_id=42, trial=-4 if state == 'no-poll' else 0)
    eps, clean = {}, {}
    for pair in groups:
        for r in pair:
            data_from = r ^ 1 if regime in (p.C, p.D) or r % 2 != orientation else r
            eps[r] = dict(post=[0, 100], release=[300_000, 300_100], device=[[1000, 290_000]])
            clean[r] = control(42, data_from, w['trial'])
    receiver = clean[src ^ 1]
    if state == 'blocking':
        start = receiver['probe_start_ns']
        receiver.update(polls=[[start, False]], query=start, completed=False, poll_count=1, stop_reason='budget_exhausted',
                        sync_entry_ns=start+p.PROBE_TIME_NS, sync_return_ns=start+p.PROBE_TIME_NS+1000)
        receiver['span_ns'][1] = receiver['sync_return_ns']
    bound = receiver['sync_entry_ns'] if state == 'positive' else receiver['sync_return_ns']
    shift_control(clean[src], bound + offset - clean[src]['batch_entry_ns'])
    clean[src]['span_ns'][0] = 0  # delayed entry after the sender's local span began
    if offset:
        with pytest.raises(ValueError, match='minimal .* before sender batch entry'):
            assemble(w, eps, clean)
    else:
        assert assemble(w, eps, clean)
        if state != 'positive':
            assert receiver['sync_entry_ns'] < clean[src]['batch_entry_ns']


def test_minimal_warm_peer_failure_reopens_incomplete(tmp_path, monkeypatch):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_trial=-5)
    path = tmp_path / 'minimal-0.json'
    rec = json.loads(path.read_bytes())
    row = rec['waves']['0']
    shift_control(row, 12_000)
    row['span_ns'][0] = 0
    path.write_text(json.dumps(rec))
    rehash(tmp_path, path.name)
    report = analyze(tmp_path, digest)
    assert_two_wave_outcome(report, 'minimal positive poll completed before sender batch entry')
    assert report['waves'][0]['incomplete']


@pytest.mark.parametrize('reason', ['first-touch memcpy', 'missing cal0 fence', False,
                                    'unexplained wait on measured stream; missing cal0 fence'])
def test_direct_refuses_unknown_warm_dispositions(reason):
    from analyze_cp_p2p_benchmark import completeness

    report = hardware_schedule_report()
    w = report['waves'][0]
    w['endpoints'][0]['rejected'] = reason
    rebuild_wave_diagnostics(next(p.schedule()), w)
    assert not completeness([w], 8)[0]
    check_direct_readers(report, 'invalid profile endpoint rejection')


@pytest.mark.parametrize('case', ['minimal-verdict', 'post-after-eligible', 'true-to-one', 'false-to-zero'])
def test_direct_rejects_forged_evidence(case):
    report = json.loads(json.dumps(hardware_schedule_report()))
    if case in ('true-to-one', 'false-to-zero'):
        trial = -4 if case == 'false-to-zero' else 0
        wave = next(w for w in report['waves'] if w['stratum'] == p.B and w['trial'] == trial)
        diagnostic = wave['minimal_comparison']
        assert diagnostic['strict_overlap'] is (trial == 0)
        diagnostic['strict_overlap'] = int(diagnostic['strict_overlap'])
        reason = 'reproduced scheduled wave outcome'
    else:
        wave = report['waves'][0]
        if case == 'minimal-verdict':
            del wave['minimal']['1']['token']
            wave['minimal']['1']['rejected'] = False
            reason = 'analyzer-owned field'
        else:
            ep = wave['endpoints']['1']
            ep['post'][1] = ep['host_timing']['eligible'] + 1
            reason = 'effective post follows profile eligibility'
        rebuild_wave_diagnostics(next(p.schedule()), wave)
    check_direct_readers(report, reason)


@pytest.mark.parametrize('offset', [0, 1])
def test_direct_negative_poll_uses_gather_start(offset):
    ht = control(0, 0, 0, mode='profile', after=30_000)
    ep = dict(post=[2, ht['eligible']], release=[10_000, 11_000], gather_start_ns=[10_000, 10_100],
              post_upper_witness_ns=dict.fromkeys(('host', 'device', 'eligible', 'submission_fence'), ht['eligible']),
              host_timing=ht, device=[[ht['eligible'], 9000]], kernels=[schedule_kernel(0, 1, ht['eligible']-10, 9010)])
    q = ep['gather_start_ns'][1] + offset
    set_profile_poll(ht, q, False, q)
    if offset:
        with pytest.raises(ValueError, match='negative profile poll'):
            screen.validate_profile_service(ep, 0, stratum=p.A)
    else:
        screen.validate_profile_service(ep, 0, stratum=p.A)


def _run_pair_transition(rank, directory, mode, prepared, prep_start):
    from contextlib import nullcontext
    from unittest.mock import MagicMock, patch
    import cp_p2p_benchmark as worker
    import late_peer_native

    from datetime import timedelta
    import torch as real_torch
    from torch import distributed as gloo

    torch = MagicMock()
    dist = torch.distributed
    dist.init_process_group.side_effect = lambda backend: gloo.init_process_group(
        backend, init_method=(directory / 'gloo').as_uri(), rank=rank, world_size=8, timeout=timedelta(seconds=20))
    work = MagicMock()
    work.is_completed.return_value = True

    class Group:
        def send(self):
            pass

        def recv(self):
            pass

        def _end_coalescing(self):
            return work

    group = Group()
    dist.ProcessGroup = Group
    dist.new_group.return_value = group
    dist.P2POp.side_effect = lambda *args: args
    dist.barrier.side_effect = gloo.barrier
    dist.broadcast.side_effect = gloo.broadcast
    cpu = real_torch.empty((), dtype=real_torch.int64)
    result = MagicMock()

    def readback():
        (directory / f'readback-{rank}').write_text(str(worker.raw()))
        return []

    result.tolist.side_effect = readback
    torch.empty.side_effect = lambda *args, device, **kw: cpu if device == 'cpu' else result
    torch.cuda.stream.side_effect = torch.cuda.nvtx.range.side_effect = lambda _: nullcontext()

    def tensor(values, **kw):
        if rank == 2 and values == p.tokens(30, 2):
            prep_start.value = worker.raw()
            prepared.set()
        return MagicMock()

    def issue(ops):
        for op, *_ in ops:
            (group.send if op == dist.isend else group.recv)()
        return [group._end_coalescing()]

    torch.tensor.side_effect = tensor
    dist.batch_isend_irecv.side_effect = issue
    if rank == 0:
        # Give the next pair a chance to enter setup if the completion barrier is missing.
        torch.index_select.side_effect = lambda *args, **kw: prepared.wait(0.25)
    cores = [[0, i, [i]] for i in range(16)]
    affinity = p.affinity_request(cores, rank)
    waves = list(p.schedule())[29:31]
    assert [(w['wave_id'], w['groups']) for w in waves] == [(29, [[0, 1]]), (30, [[2, 3]])]
    regime = dict(group=list(p.PAIRS[rank // 2]), high_priority=False, environment={}, nccl_options_blocking=1)
    with (patch.dict(os.environ, RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE='8', NVTE_ALLOW_NONDETERMINISTIC_ALGO='0'),
          patch.dict(sys.modules, torch=torch), patch.object(late_peer_native, 'regime', return_value=regime),
          patch.object(os, 'readlink', return_value='time:[fixture]'),
          patch.object(os, 'sched_getaffinity', return_value=set(affinity['helpers'])),
          patch.multiple(worker, schedule=lambda: waves, local_cores=lambda: cores, pin_all_threads=lambda _: None,
                         pin=lambda cpus: cpus, thread_affinities=lambda: {str(worker.get_native_id()): affinity['requested']},
                         checked_launch_environment=lambda: {}, native_nccl_environment=lambda: dict(
                             p.TARGET_TRANSPORT['environment'], NCCL_DEBUG_FILE=str(directory / f'{mode}.nccl.%h.%p.log')))):
        try:
            worker.capture(directory, mode, 'fixture')
        finally:
            if gloo.is_initialized():
                gloo.destroy_process_group()


@pytest.mark.parametrize('mode', ['profile', 'minimal'])
def test_registered_pair_transition(tmp_path, mode):
    import multiprocessing

    ctx = multiprocessing.get_context('fork')
    prepared, prep_start = ctx.Event(), ctx.Value('q')
    workers = [ctx.Process(target=_run_pair_transition, args=(r, tmp_path, mode, prepared, prep_start))
               for r in range(8)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(20)
        assert [worker.exitcode for worker in workers] == [0] * 8
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()
    records = [json.loads((tmp_path / f'{mode}-{r}.json').read_bytes()) for r in range(8)]
    exits = [rec['rendezvous']['29']['measure_barrier_exit_ns'] for rec in records]
    assert max(rec['waves']['29']['sync_return_ns'] for rec in records[:2]) <= min(exits)
    assert all(exits[r] <= int((tmp_path / f'readback-{r}').read_text()) for r in (0, 1))
    prev = records[0]['waves']['29']
    assert prep_start.value >= prev['span_ns'][1]
    if mode == 'profile':
        nxt = json.loads((tmp_path / 'profile-2.json').read_bytes())['waves']['30']
        assert nxt['probes']['cal0'][0] >= prep_start.value >= prev['anchors']['clock3'] > prev['span_ns'][1]


@pytest.mark.parametrize('trial', [-5, 0], ids=['warm', 'retained'])
@pytest.mark.parametrize('case,reason', [
    ('positive-before-work', 'successful profile poll API returned before Work completion'),
    ('submission-before-ready', 'submission fence API returned before readiness marker completion'),
    ('negative-after-gather', 'negative profile poll API started after dependent gather start'),
    ('consumer-before-gather', 'consumer fence API returned before gather completion or release'),
])
@pytest.mark.parametrize('equality', [False, True], ids=['disjoint', 'touching'])
def test_calibrated_tail_bounds(tmp_path, monkeypatch, trial, case, reason, equality):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_trial=trial)
    ep = analyze(tmp_path, digest)['waves'][0]['endpoints'][1]
    clock = p.ClockMap([(a, b, b + offset) for a, b, offset, _ in ep['host_anchors']], ep['raw_resolution_ns'])
    clock.calibrate([ep['calibration'][k] for k in ('cal0', 'cal1')], [ep['calibration']['held']])
    origin = after_barrier(0)
    path = tmp_path / 'profile-1.json'
    rec = json.loads(path.read_bytes())
    row = rec['waves']['0']
    dbfile = tmp_path / 'rank1.sqlite'
    with sqlite3.connect(dbfile) as db:
        def move(corr, a, b):
            db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set start=?,end=? where correlationId=?',
                       (origin + a, origin + b, corr))

        def stamp(bound, side):
            return next(t for t in range(420, 5190) if clock.host(origin + t)[side] == bound)

        if case == 'submission-before-ready':
            end = origin + (500 if equality else 710)
            db.execute('update CUPTI_ACTIVITY_KIND_KERNEL set end=? where correlationId=210', (end,))
            db.execute('update CUPTI_ACTIVITY_KIND_KERNEL set start=? where correlationId=270', (end + 100,))
            row['eligible'] = origin + 1100
            if equality:
                move(5050, 430, stamp(clock.gpu(end)[0], 1))
        elif case == 'positive-before-work':
            set_profile_poll(row, origin + 900, True, origin + 5210)
            move(5092, 900, stamp(ep['release'][0], 1) if equality else 910)
            db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set returnValue=0 where correlationId=5092')
        elif case == 'negative-after-gather':
            move(5092, stamp(ep['gather_start_ns'][1], 0) if equality else 5180, 5183)
            move(5114, 5185, 5188)
            set_profile_poll(row, origin + 5190, False, origin + 5285)
            row['span_ns'][1] = row['sync_return_ns'] = origin + 5295
        else:
            set_profile_poll(row, origin + 900, False, origin + 1020)
            move(5092, 910, 913)
            bound = max(clock.gpu(ep['consumer']['end_ns'])[0], ep['release'][0])
            move(5114, 925, stamp(bound, 1) if equality else 930)
    path.write_text(json.dumps(rec))
    for f in (path, dbfile):
        rehash(tmp_path, f.name)
    report = analyze(tmp_path, digest)
    assert_two_wave_outcome(report, None if equality else reason)
    assert report['waves'][0]['incomplete'] is not equality


@pytest.mark.parametrize('late,touch', [(False, None), (False, 0), (True, None), (True, 0), (True, 2)])
def test_warm_profile_peer_originals(tmp_path, monkeypatch, late, touch):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_trial=-5)
    if late:
        f = tmp_path / 'profile-2.json'
        rec = json.loads(f.read_bytes())
        row = shift_control(rec['waves']['0'], 9000)
        for key in ('clock2', 'clock3'):
            row['anchors'][key] += 9000
        for key in ('held', 'cal1'):
            row['probes'][key] = [v + 9000 for v in row['probes'][key]]
        f.write_text(json.dumps(rec))
        rehash(tmp_path, f.name)
        f = tmp_path / 'rank2.sqlite'
        with sqlite3.connect(f) as db:
            for table, rows in [('NVTX_EVENTS', "text like 't05:2:0:%'"), ('CUPTI_ACTIVITY_KIND_RUNTIME', 'correlationId<8000'),
                                ('CUPTI_ACTIVITY_KIND_KERNEL', 'correlationId<8000')]:
                db.execute(f'update {table} set start=start+9000,end=end+9000 where {rows} and start>=?', (after_barrier(0),))
        rehash(tmp_path, f.name)
    if touch is not None:
        f = tmp_path / f'rank{touch}.sqlite'
        start = after_barrier(410 + (9000 if touch == 2 else 0))
        with sqlite3.connect(f) as db:
            db.execute('create table CUPTI_ACTIVITY_KIND_MEMCPY(start,end,streamId,globalPid,correlationId,deviceId,contextId,bytes)')
            db.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(?,?,44,?,9348,?,1,152)',
                       (start, start + 5, (100 + touch) << 24, touch))
        rehash(tmp_path, f.name)
    report = analyze(tmp_path, digest)
    w, sibling = report['waves']
    assert report['complete'] is not late and w['incomplete'] is late and len(sibling['rows']) == 4
    assert ('rows' in w) is (not late and touch is None)
    if touch is not None:
        assert w['endpoints'][touch]['rejected'] == 'unrelated activity in measured device interval'
    if late:
        assert 'profile receive sync returned before sender batch entry' in w['rejected']


@pytest.mark.parametrize('late,touch', [(False, None), (False, 0), (True, None), (True, 0), (True, 2)])
def test_warm_profile_peer_direct(late, touch):
    report = hardware_schedule_report()
    spec = next(s for s in p.schedule() if s['stratum'] == p.B and s['trial'] == -5 and s['orientation'] == 0)
    wave = report['waves'][spec['wave_id']]
    if late:
        ep = wave['endpoints'][2]
        delta = 500_000
        clocks = shift_control(ep['host_timing'], delta)['clock_bounds_ns']
        clocks[-2:] = [t + delta for t in clocks[-2:]]
        for field in ('post', 'release', 'gather_start_ns'):
            ep[field] = [t + delta for t in ep[field]]
        ep['device'] = [[a + delta, b + delta] for a, b in ep['device']]
        ep['post_upper_witness_ns'] = {k: t + delta for k, t in ep['post_upper_witness_ns'].items()}
    if touch is not None:
        wave['endpoints'][touch] = dict(incomplete=False, rejected='unrelated activity in measured device interval',
                                        host_timing=wave['endpoints'][touch]['host_timing'])
    rebuild_wave_diagnostics(spec, wave)
    check_direct_readers(json.loads(json.dumps(report)), 'profile receive sync returned before sender batch entry' if late else None)


@pytest.mark.parametrize('case,accepted', [
    ('absent-sync', True), ('different-event', True), ('after-query', True), ('after-wait', False),
    ('exact-intervening', False), ('exact-concurrent', True), ('unknown-concurrent', False),
    ('query-only-other-producer', False), ('different-consumption', False),
])
def test_work_record_survives_until_query(tmp_path, monkeypatch, case, accepted):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_trial=-5)
    path = tmp_path / 'rank1.sqlite'
    pid, origin = 101 << 24, after_barrier(0)
    with sqlite3.connect(path) as db:
        db.execute('alter table CUPTI_ACTIVITY_KIND_CUDA_EVENT add column eventId')
        db.execute('alter table CUPTI_ACTIVITY_KIND_CUDA_EVENT add column cudaEventSyncId')
        db.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column cudaEventSyncId')
        src = 12 if case.startswith('exact') or case == 'different-consumption' else None
        query = 12 if src or case == 'query-only-other-producer' else None
        db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,1,22,?,310,2,?)', (pid, src))
        db.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set cudaEventSyncId=? where correlationId=5092', (query,))
        if case == 'absent-sync':
            db.execute('delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=5092')
        elif case == 'different-consumption':
            db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,9,0)', (origin+5050, origin+5051, pid+999, 7800))
            db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(1,2,4294967295,?,7800,13)', (pid,))
        else:
            x = origin + (5144 if case in ('after-query', 'query-only-other-producer') else 5095 if 'concurrent' in case else 5050)
            db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,2,0)', (x, x+1, pid+999, 7800))
            db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,1,44,?,7800,?,?)',
                       (pid, 7 if case == 'different-event' else 2, 12 if case == 'query-only-other-producer' else None))
    rehash(tmp_path, path.name)
    report = analyze(tmp_path, digest)
    assert_two_wave_outcome(report, None if accepted else 'recording')
    assert report['waves'][0]['incomplete'] is not accepted


@pytest.mark.parametrize('bounds,accepted', [(None, True), ((0, 0), True), ((5117, 5139), True), ((5140, 5147), True),
                                            ((5149, 5181), False), ((5136, 5117), False), ((0, 5136), False)])
def test_tail_sync_timestamps(tmp_path, monkeypatch, bounds, accepted):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_trial=-5)
    if bounds is not None:
        path = tmp_path / 'rank1.sqlite'
        with sqlite3.connect(path) as db:
            for col in ('start', 'end'):
                db.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column ' + col)
            stamps = tuple(t and after_barrier(t) for t in bounds)
            db.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set start=?,end=? where correlationId=5114', stamps)
        rehash(tmp_path, path.name)
    report = analyze(tmp_path, digest)
    assert_two_wave_outcome(report, None if accepted else 'StreamSynchronize timestamps')
    assert report['waves'][0]['incomplete'] is not accepted


@pytest.mark.parametrize('case', ['reversed', 'unresolved', 'contradiction', 'ambiguous', 'proven-foreign', 'outside'])
def test_idle_and_unowned_activity_identity(tmp_path, monkeypatch, case):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_pair_only=True)
    dbfile = tmp_path / 'rank2.sqlite'
    with sqlite3.connect(dbfile) as db:
        a, b = (1500, 1200) if case == 'reversed' else (81200, 81500) if case == 'outside' else (1200, 1500)
        ctx = 5 if case in ('unresolved', 'ambiguous', 'proven-foreign') else 1
        dev = 2 if case in ('reversed', 'outside') else 3
        if case in ('proven-foreign', 'ambiguous'):
            db.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(102,5,3)')
        if case == 'ambiguous':
            db.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(102,5,2)')
        db.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,22,?,7998,4,?,?)',
                   (after_barrier(a), after_barrier(b), 102 << 24, dev, ctx))
    rehash(tmp_path, dbfile.name)
    report = analyze(tmp_path, digest)
    idle, active = report['waves']
    if case in ('outside', 'proven-foreign'):
        assert report['complete'] and [len(w['rows']) for w in (idle, active)] == [1, 4]
    else:
        assert not report['complete'] and all(w['incomplete'] and 'rows' not in w for w in (idle, active))
        for w, role in ((idle, 'idle'), (active, 'unowned')):
            assert (f'invalid {role} activity timestamps' if case == 'reversed' else 'does not resolve') in w['rejected']


@pytest.mark.parametrize('fault,reason', [('service', 'nonpositive lower service'), ('profile-positive', 'profile positive poll'),
                                         ('minimal-peer', 'minimal receive sync'), ('token', 'sentinel token'),
                                         ('rank', 'missing or foreign wave rank')])
def test_partial_wave_checks_remaining_evidence(fault, reason):
    from analyze_cp_p2p_benchmark import wave_outcome

    spec = dict(wave_id=120, stratum=p.B, groups=list(map(list, p.PAIRS)), orientation=0, trial=-5)
    eps = {r: dict(post=[0, 100], release=[300_000, 300_100], device=[[1000, 290_000]]) for r in range(8)}
    clean = {r: control(120, r - r % 2, -5) for r in range(8)}
    eps[0] = dict(rejected='unrelated activity in measured device interval')
    if fault == 'service':
        eps[2]['post'] = [299_999, 300_000]
    elif fault == 'profile-positive':
        eps[0]['host_timing'] = dict(batch_entry_ns=999)
        eps[1]['host_timing'] = dict(sync_entry_ns=998, sync_return_ns=999, completed=True)
    elif fault == 'minimal-peer':
        clean[0] = dict(rejected='missing minimal rank record')
        shift_control(clean[2], clean[3]['sync_return_ns'])
    elif fault == 'token':
        clean[1]['token'][0] = p.POISON
    else:
        del eps[3]
    outcome = wave_outcome(spec, eps, clean)
    assert outcome['incomplete'] and reason in outcome['rejected'] and 'rows' not in outcome


@pytest.mark.parametrize('emitter,device,offset,defect,reason', [
    (0, 1, 1200, None, 'measured GPU'), (1, 0, 1200, None, 'measured GPU'),
    (2, 0, 1200, None, 'idle r2'), (2, 1, 1200, None, 'idle r2'),
    (0, 3, 1200, None, None), (2, 3, 1200, None, None),
    (0, 1, 81_200, None, None), (2, 1, 81_200, None, None),
    (0, 1, 81_200, 'ambiguous-launch', 'launch or completion fence'),
    (0, 1, 81_200, 'wrong-fence', 'launch or completion fence'),
    (0, 1, 81_200, 'missing-fence', 'launch or completion fence'),
    (2, 0, 81_200, 'missing-launch', 'launch or completion fence'),
    (2, 3, 1200, 'duplicate-ordinal', 'TARGET_INFO_GPU'),
    (2, 3, 1200, 'swapped-uuid', 'TARGET_INFO_GPU'),
    *[(2, dev, 1200, None, 'does not resolve') for dev in (None, -1, 99, 0xffffffff, 'unknown')],
])
def test_cross_emitter_isolation(tmp_path, monkeypatch, emitter, device, offset, defect, reason):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, first_pair_only=True, two_waves=True, nvml_map=H800_0196_NVML)
    path = tmp_path / f'rank{emitter}.sqlite'
    pid, stamp = 100 + emitter, after_barrier(offset)
    tid = (pid << 24) + 999
    with sqlite3.connect(path) as db:
        db.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(?,5,?)', (pid, device))
        for column in ('contextId', 'deviceId'):
            db.execute('alter table CUPTI_ACTIVITY_KIND_RUNTIME add column ' + column)
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,0,0,5,?)',
                   (stamp - 50, stamp - 10, tid, 7998, device))
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,1,0,?,?)',
                   (stamp + 10, stamp + 340, tid, 7999, 1 if defect == 'wrong-fence' else 5, device))
        # Device stamps deliberately look like in-wave work even in the outside-window controls.
        db.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,51,?,7998,4,?,5)',
                   (after_barrier(1200), after_barrier(1500), pid << 24, device))
        if defect in ('missing-launch', 'missing-fence'):
            db.execute('delete from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=?',
                       (7998 if defect == 'missing-launch' else 7999,))
        elif defect == 'ambiguous-launch':
            db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME select * from CUPTI_ACTIVITY_KIND_RUNTIME '
                       'where correlationId=7998')
        elif defect == 'duplicate-ordinal':
            db.execute('update TARGET_INFO_GPU set cuDevice=3 where cuDevice=7')
        elif defect == 'swapped-uuid':
            db.execute('update TARGET_INFO_GPU set cuDevice=10-cuDevice where cuDevice in (3,7)')
    rehash(tmp_path, path.name)
    report = analyze(tmp_path, digest)
    first, sibling = report['waves']
    if reason:
        assert not report['complete'] and 'rows' not in first and reason in first['rejected']
    else:
        assert report['complete'] and len(first['rows']) == 1
    if reason not in ('does not resolve', 'TARGET_INFO_GPU'):
        assert len(sibling['rows']) == 4


@pytest.mark.parametrize('case,reason', [
    ('record', 'API event'), ('wait', 'API event'), ('helper', 'recording'),
    ('helper-activity', 'recording'), ('helper-split', 'recording'), ('after', None), ('different', None), ('failed', None),
    ('absent-query-activity', None),
])
def test_process_api_event_operands(tmp_path, monkeypatch, case, reason):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_trial=-5)
    path = tmp_path / 'rank1.sqlite'
    with sqlite3.connect(path) as db:
        for column in ('contextId', 'eventId'):
            db.execute('alter table CUPTI_ACTIVITY_KIND_RUNTIME add column ' + column)
        db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set contextId=1,eventId=2 where correlationId in (310,388,5092)')
        if case in ('record', 'wait'):
            db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set eventId=7 where correlationId=?',
                       (310 if case == 'record' else 388,))
        elif case == 'absent-query-activity':
            db.execute('delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=5092')
        else:
            stamp = after_barrier(5144 if case == 'after' else 5050)
            db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?,?,1,?)',
                       (stamp, stamp + 1, (101 << 24) + 999, 7800, 7 if case == 'helper' else 2,
                        int(case == 'failed'), 7 if case == 'different' else 2))
            if case in ('helper-activity', 'helper-split'):
                db.execute('alter table CUPTI_ACTIVITY_KIND_CUDA_EVENT add column eventId')
                db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,1,44,?,7800,?)',
                           (101 << 24, None if case == 'helper-split' else 2))
                if case == 'helper-split':
                    db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set contextId=null where correlationId=7800')
    rehash(tmp_path, path.name)
    assert_two_wave_outcome(analyze(tmp_path, digest), reason)


@pytest.mark.parametrize('corr,typ,accepted', [(5050, 3, True), (5114, 3, True), (5092, 2, True),
                                               (5114, 4, False), (5092, 4, False), (5050, 2, False),
                                               (5092, 3, False), (5114, None, True), (5092, 0, True)])
def test_post_gather_sync_type(tmp_path, monkeypatch, corr, typ, accepted):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True)
    path = tmp_path / 'rank1.sqlite'
    with sqlite3.connect(path) as db:
        db.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column syncType')
        db.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set syncType=? where correlationId=?', (typ, corr))
    rehash(tmp_path, path.name)
    assert_two_wave_outcome(analyze(tmp_path, digest), None if accepted else 'synchronization type')


@pytest.mark.parametrize('offset', [-300, -100, 0, 100])
@pytest.mark.parametrize('move_calibration', [False, True])
def test_cross_rank_handoff_sqlite(tmp_path, monkeypatch, offset, move_calibration):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_pair_only=True)
    end = json.loads((tmp_path / 'profile-0.json').read_bytes())['waves']['0']['anchors']['clock3']
    path = tmp_path / 'profile-2.json'
    rec = json.loads(path.read_bytes())
    row = rec['waves']['1']
    shift = end + offset - row['anchors']['clock0']
    row['anchors']['clock0'] += shift
    if move_calibration:
        row['anchors']['clock1'] += shift
        row['probes']['cal0'] = [v + shift for v in row['probes']['cal0']]
    path.write_text(json.dumps(rec))
    rehash(tmp_path, path.name)
    path = tmp_path / 'rank2.sqlite'
    with sqlite3.connect(path) as db:
        db.execute("update NVTX_EVENTS set start=start+?,end=end+? where text='t05:2:1:clock0'", (shift, shift))
        if move_calibration:
            db.execute("update NVTX_EVENTS set start=start+?,end=end+? where text in ('t05:2:1:cal0','t05:2:1:clock1')",
                       (shift, shift))
            for table in ('RUNTIME', 'KERNEL'):
                db.execute(f'update CUPTI_ACTIVITY_KIND_{table} set start=start+?,end=end+? where correlationId in (10015,10020)',
                           (shift, shift))
    rehash(tmp_path, path.name)
    report = analyze(tmp_path, digest)
    assert report['complete'] is (offset >= 0)
    if offset < 0:
        assert all(w['incomplete'] and 'chronology' in w['rejected'] and 'rows' not in w for w in report['waves'])
    else:
        assert [len(w['rows']) for w in report['waves']] == [1, 4]


@pytest.mark.parametrize('offset', [-200, -100, 0, 100])
def test_cross_rank_handoff_full_schedule(offset):
    report = json.loads(json.dumps(hardware_schedule_report()))
    left, right = report['waves'][29:31]
    prev = left['endpoints']['0']['host_timing']['clock_bounds_ns'][3]
    right['endpoints']['2']['host_timing']['clock_bounds_ns'][0] = prev + offset
    check_direct_readers(report, 'chronology' if offset < 0 else None)


@pytest.mark.parametrize('case,reason', [('fence', None), ('eligible', None), ('above', 'minimum witness'),
    ('below', 'minimum witness'), ('missing', 'invalid effective-post witnesses'), ('extra', 'invalid effective-post witnesses'),
    ('boolean', 'invalid effective-post witnesses'), ('float', 'invalid effective-post witnesses'),
    ('wrong-eligible', 'differs from RAW eligibility')])
def test_full_schedule_post_witnesses(case, reason):
    report = json.loads(json.dumps(hardware_schedule_report()))
    spec = list(p.schedule())[5]
    wave = report['waves'][5]
    ep = wave['endpoints']['0']
    hi, eligible = ep['post'][1], ep['host_timing']['eligible']
    witnesses = ep['post_upper_witness_ns'] = dict(host=eligible + 10, device=eligible + 20, eligible=eligible,
                                                  submission_fence=eligible + 30 if case == 'eligible' else hi)
    ep['device'][0][0] = witnesses['device']
    ep['post'][1] = min(witnesses.values()) + {'above': 1, 'below': -1}.get(case, 0)
    if case in ('boolean', 'float'):
        witnesses['device'] = True if case == 'boolean' else float(witnesses['device'])
    elif case == 'missing':
        del witnesses['host']
    elif case == 'extra':
        witnesses['other'] = hi
    elif case == 'wrong-eligible':
        witnesses['eligible'] += 1
    rebuild_wave_diagnostics(spec, wave)
    report['directed']['trials'] = [r for w in report['waves'] if w['trial'] >= 0 and w['stratum'] in (p.A, p.B)
                                    for r in w.get('rows', [])]
    check_direct_readers(report, reason)


@pytest.mark.parametrize('case,reason', [('idle-exit', 'barrier exited before all ranks'), ('cal0', 'cal0 outside')])
def test_cross_rank_handoff_observations(case, reason):
    report = json.loads(json.dumps(hardware_schedule_report()))
    left, right = report['waves'][29:31]
    ep = right['endpoints']['2']
    c0 = ep['host_timing']['clock_bounds_ns'][0]
    if case == 'idle-exit':
        rdv = left['rendezvous']['profile']['7']
        rdv.update(spin_exit_ns=c0 + 1, spin_late_ns=c0 + 1 - rdv['deadline_ns'])
    else:
        end = left['endpoints']['0']['host_timing']['clock_bounds_ns'][-1]
        ep['calibration'] = {'cal0': {'raw_ns': [end - 1, end]}}
    check_direct_readers(report, reason)


@pytest.mark.parametrize('api,defect,accepted', [
    ('cudaMemcpyAsync', None, True), ('cuMemcpyDtoHAsync', None, True),
    ('cudaMemcpyAsync', 'duplicate', False), ('cudaMemcpyAsync', 'failed', False),
    ('cudaMemcpyAsync', 'late-api', False), ('cudaMemcpyAsync', 'early', False),
    ('cudaGraphAddMemcpyNode', None, False), ('cuMemcpyHtoDAsync', None, False),
    ('cudaMemcpyPeerAsync', None, False), ('cudaMemcpyAsync', 'float-correlation', False),
])
def test_copy_submission_lower_bound(tmp_path, monkeypatch, api, defect, accepted):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_pair_only=True)
    file = tmp_path / 'rank0.sqlite'
    with sqlite3.connect(file) as db:
        db.execute('create table CUPTI_ACTIVITY_KIND_MEMCPY(start,end,streamId,globalPid,correlationId,deviceId,contextId,copyKind)')
        db.execute('insert into StringIds values(42,?)', (api,))
        t = after_barrier(5195)
        pid = 100 << 24
        db.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(?,?,7,?,7900,0,1,2)', (t+3, t+8, pid))
        a = t + (5 if defect == 'late-api' else -50 if defect == 'early' else 0)
        table = 'CUPTI_ACTIVITY_KIND_RUNTIME'
        if api.startswith('cuMemcpy'):
            db.execute(f'create table CUPTI_ACTIVITY_KIND_DRIVER as select * from {table} where 0')
            table = 'CUPTI_ACTIVITY_KIND_DRIVER'
        db.execute(f'insert into {table} values(?,?,?,7900,42,?)',
                   (a, a+1, pid+999, int(defect == 'failed')))
        if defect == 'float-correlation':
            db.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY select start,end,streamId,globalPid,7900.0,deviceId,'
                       'contextId,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY')
        if defect == 'duplicate':
            db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME select * from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=7900')
    rehash(tmp_path, file.name)
    report = analyze(tmp_path, digest)
    assert report['complete'] is accepted
    assert [len(w.get('rows', [])) for w in report['waves']] == [int(accepted), 4]


@pytest.mark.parametrize('owner,src,dst,defect,accepted', [
    (0, 0, 1, None, False), (3, 3, 1, None, False), (3, 0, 3, None, False),
    (3, 3, 4, None, True), (3, 3, 1, 'late', True), (3, 3, 4, 'contexts-only', True),
    (3, 3, 4, 'deprecated', True), (3, 3, 4, 'conflicting-deprecated', False),
    (3, None, 4, None, False), (3, 3, None, None, False), (3, 3, 4, 'bad-context', False),
    (3, 3, None, 'no-kind', False), (3, 3, 1, 'no-kind', False), (3, 3, 4, 'no-kind', True),
    (3, 1, 3, 'no-kind', False), (3, 3, None, 'dtod', False), (3, 3, None, 'htod', False),
    (3, 3, 4, 'mismatch', False), (3, 3, 0xffffffff, None, False), (0, 0, 0, 'unknown', False),
])
def test_peer_copy_physical_endpoints(tmp_path, monkeypatch, owner, src, dst, defect, accepted):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_pair_only=True)
    path = tmp_path / 'rank0.sqlite'
    with sqlite3.connect(path) as db:
        db.execute('create table CUPTI_ACTIVITY_KIND_MEMCPY(start,end,streamId,globalPid,correlationId,deviceId,contextId,'
                   'copyKind,srcDeviceId,dstDeviceId,srcContextId,dstContextId,deprecatedSrcId)')
        for column in ('contextId', 'deviceId'):
            db.execute('alter table CUPTI_ACTIVITY_KIND_RUNTIME add column ' + column)
        for dev in {owner, src, dst} - {None}:
            db.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(100,?,?)', (10+dev, dev))
        db.execute("insert into StringIds values(42,'cudaMemcpyPeerAsync_v4000')")
        a = after_barrier(81_200 if defect == 'late' else 1200)
        pid = 100 << 24
        for i, (name, lo, hi) in enumerate([(42, a-12, a-2), (1, a+20, a+300)]):
            db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?,0,?,?)',
                       (lo, hi, pid+999, 7800+i, name, 10+owner, owner))
        db.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(?,?,51,?,7800,?,?,?,?,?,?,?,?)',
                   (a, a+250, pid, owner, 10+owner, {'unknown': 0, 'dtod': 8, 'htod': 1}.get(defect, 10),
                    None if defect in ('deprecated', 'contexts-only') else src, None if defect == 'contexts-only' else dst,
                    None if src is None else 10+src, 90 if defect == 'bad-context' else 10+src if defect == 'mismatch'
                    else None if dst is None else 10+dst, src if defect == 'deprecated' else 7 if defect == 'conflicting-deprecated' else None))
        if defect == 'no-kind':
            db.execute('alter table CUPTI_ACTIVITY_KIND_MEMCPY drop column copyKind')
    rehash(tmp_path, path.name)
    report = analyze(tmp_path, digest)
    assert report['complete'] is accepted
    assert bool(report['waves'][0].get('rows')) is accepted
    if defect in ('no-kind', 'dtod', 'htod'):
        assert len(report['waves'][1]['rows']) == 4


@pytest.mark.parametrize('record,wait,event', [(246, 250, 1), (310, 388, 2), (261, 264, 3), (291, 294, 3)])
@pytest.mark.parametrize('case,accepted', [('split', True), ('split-context', True), ('conflict', False),
                                         ('wait-event', False), ('instance', False), ('record-stream', False)])
def test_owned_event_operands(work_wait_capture, record, wait, event, case, accepted):
    db, analyze = work_wait_capture
    runtime, events, sync = ('CUPTI_ACTIVITY_KIND_' + s for s in ('RUNTIME', 'CUDA_EVENT', 'SYNCHRONIZATION'))
    for field in ('eventId', 'contextId', 'streamId', 'eventSyncId'):
        db.execute(f'alter table {runtime} add column {field}')
    for field in ('eventId', 'eventSyncId'):
        db.execute(f'alter table {events} add column {field}')
    db.execute(f'alter table {sync} add column eventSyncId')
    if record == 310:
        db.execute(f'insert into {events}(contextId,deviceId,streamId,globalPid,correlationId) values(1,3,22,?,310)', (103<<24,))
    db.execute(f'update {runtime} set eventId=?,contextId=1,eventSyncId=12 where correlationId=?', (event, record))
    db.execute(f'update {events} set contextId=?,eventId=?,eventSyncId=? where correlationId=?',
               (None if case == 'split-context' else 1, 8 if case == 'conflict' else None, None, record))
    db.execute(f'update {runtime} set eventId=?,eventSyncId=? where correlationId=?',
               (7 if case == 'wait-event' else event, 13 if case == 'instance' else 12, wait))
    if case == 'record-stream':
        db.execute(f'update {runtime} set streamId=99 where correlationId=?', (record,))
    report = analyze()
    assert report['complete'] is accepted and len(report['waves'][1]['rows']) == 4
    assert bool(report['waves'][0].get('rows')) is accepted


@pytest.mark.parametrize('mode', ['minimal', 'profile'])
@pytest.mark.parametrize('value,reason', [(None, 'measure_barrier_exit_ns'), (False, 'invalid post-measure'),
                                         (-1, 'before all ranks'), (0, None)])
def test_all_rank_barrier_evidence(tmp_path, monkeypatch, mode, value, reason):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_pair_only=True)
    path = tmp_path / f'{mode}-7.json'
    doc = json.loads(path.read_bytes())
    rec = doc['rendezvous']['0']
    sync = json.loads((tmp_path / f'{mode}-0.json').read_bytes())['waves']['0']['sync_return_ns']
    if value is None:
        del rec['measure_barrier_exit_ns']
    else:
        rec['measure_barrier_exit_ns'] = value if value is False else sync+value
    path.write_text(json.dumps(doc)); rehash(tmp_path, path.name)
    first, sibling = analyze(tmp_path, digest)['waves']
    if reason:
        assert reason in first['rejected'] and not first.get('rows')
    else:
        assert len(first['rows']) == 1
    assert len(sibling['rows']) == 4


@pytest.mark.parametrize('event,instance,ctx,stamp,result,accepted', [
    (2, None, 1, 5050, 0, False), (None, 12, 1, 5050, 0, False), (7, 12, 1, 5050, 0, False),
    (7, 13, 1, 5050, 0, True), (2, 12, 2, 5050, 0, True), (2, 12, 1, 5144, 0, True),
    (2, 12, 1, 5050, 1, True),
])
def test_work_event_destroy_before_query(work_wait_capture, event, instance, ctx, stamp, result, accepted):
    db, analyze = work_wait_capture
    runtime = 'CUPTI_ACTIVITY_KIND_RUNTIME'
    for field in ('eventId', 'eventSyncId', 'contextId'):
        db.execute(f'alter table {runtime} add column {field}')
    db.execute(f'update {runtime} set eventId=2, eventSyncId=12, contextId=1 where correlationId=310')
    db.execute("insert into StringIds values(42,'cudaEventDestroy')")
    a = after_barrier(stamp)
    db.execute(f'insert into {runtime} values(?,?,?,?,42,?,?,?,?)',
               (a, a+1, (103 << 24)+999, 7800, result, event, instance, ctx))
    assert_two_wave_outcome(analyze(), None if accepted else 'event destroyed before observation')


@pytest.mark.parametrize('op', ['cudaMemcpyAsync', 'cudaStreamSynchronize'])
def test_post_sync_api_requires_measure_barrier(work_wait_capture, op):
    db, analyze = work_wait_capture
    db.execute('insert into StringIds values(42,?)', (op,))
    a = after_barrier(5170)  # After local sync, before this rank's barrier exit.
    db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,7900,42,0)', (a, a+1, (103<<24)+103))
    assert_two_wave_outcome(analyze(), 'post-measure CUDA call precedes barrier exit')


@pytest.mark.parametrize('stratum', p.REGIMES)
@pytest.mark.parametrize('count,interiors,delta', [(1, 1, 0), (1, 1, -20), (1, 1, 20), (2, 1, 0),
                                                  (2, 1, 20), (2, 1, -20), (2, 2, 0), (3, 3, 0)])
def test_device_witness_matches_stratum(stratum, count, interiors, delta):
    ht = control(0, 0, 0, mode='profile', after=30_000)
    spans = [[1000+i*100, 1050+i*100] for i in range(interiors)]
    kernels = [schedule_kernel(0, i+1, a-10, b+10) for i, (a, b) in enumerate(spans)]
    if count > interiors:
        # With a narrow first interior, the second launch can have no guaranteed interior.
        start = kernels[0]['end_ns']+1 if delta > 0 else kernels[0]['start_ns']-2
        kernels.append(schedule_kernel(0, count, start, start+1))
    ep = dict(post=[2, ht['eligible']], release=[10_000, 11_000], gather_start_ns=[10_000, 10_100],
              post_upper_witness_ns=dict(host=400, eligible=ht['eligible'], submission_fence=500,
                                         device=spans[-1][0]+delta), host_timing=ht, device=spans, kernels=kernels)
    if count > 1:
        clock = export_kernel_clock(ep)
        mapped = [[clock.gpu(k['start_ns'])[1], clock.gpu(k['end_ns'])[0]] for k in kernels]
        ep['device'] = [s for s in mapped if s[0] < s[1]]
        assert len(ep['device']) == interiors
        ep['post_upper_witness_ns']['device'] = max(s[0] for s in mapped)
        if delta < 0 or delta > 0 and count == interiors:
            ep['post_upper_witness_ns']['device'] += delta
    allowed_count = 2 if stratum in (p.C, p.D) else 1
    if count <= allowed_count and (delta == 0 or count > interiors and delta > 0):
        screen.validate_profile_service(ep, 0, stratum=stratum)
    else:
        with pytest.raises(ValueError, match='kernel'):
            screen.validate_profile_service(ep, 0, stratum=stratum)


@pytest.mark.parametrize('slot', [0, 5])
@pytest.mark.parametrize('case', ['absent', 'no-cal0', 'no-bracket', 'early', 'late', 'boundary'])
def test_cal0_local_chronology_indices(slot, case):
    from analyze_cp_p2p_benchmark import validate_mode_chronology

    report = hardware_schedule_report()
    ep = report['waves'][slot]['endpoints'][0]
    c0, c1 = ep['host_timing']['clock_bounds_ns'][:2]
    if case == 'absent':
        del ep['calibration']
    else:
        ep['calibration'] = {'no-cal0': {}, 'no-bracket': {'cal0': {}}, 'early': {'cal0': {'raw_ns': [c0-1, c0]}},
                             'late': {'cal0': {'raw_ns': [c1, c1+1]}}, 'boundary': {'cal0': {'raw_ns': [c0, c1]}}}[case]
    errors = validate_mode_chronology(report['waves'], 'profile')
    assert [indices for indices, _ in errors] == ([] if case == 'boundary' else [(slot,)])
    check_direct_readers(report, None if case == 'boundary' else f'profile chronology {slot}:')


@pytest.mark.parametrize('placement', ['activity', 'api', 'split'])
@pytest.mark.parametrize('at,instance,event,status,reason', [
    (305, 11, 2, 0, 'already consumed'), (333, 12, 2, 0, 'intervening consumption'),
    (333, 11, 2, 0, None), (333, 12, 7, 0, None), (333, 12, 2, 1, None),
    (392, 12, 2, 0, 'intervening consumption of another Work'), (5144, 12, 2, 0, None),
    (253, 22, 1, 0, None),  # Immediately after the final wait on the c10d prerequisite.
])
def test_helper_wait_consumption(work_wait_capture, placement, at, instance, event, status, reason):
    db, analyze = work_wait_capture
    runtime, events, sync = ('CUPTI_ACTIVITY_KIND_' + s for s in ('RUNTIME', 'CUDA_EVENT', 'SYNCHRONIZATION'))
    for table, fields in ((events, ('eventId', 'eventSyncId')), (sync, ('eventSyncId',)),
                          (runtime, ('eventSyncId', 'contextId', 'eventId', 'streamId'))):
        for field in fields:
            db.execute(f'alter table {table} add column {field}')
    pid = 103 << 24
    db.execute(f'insert into {events} values(1,3,22,?,310,2,11)', (pid,))
    db.execute(f'update {sync} set eventSyncId=11 where correlationId=388')
    db.execute(f'update {events} set eventId=1,eventSyncId=21 where correlationId=246')
    db.execute(f'update {sync} set eventSyncId=21 where correlationId=250')
    a = after_barrier(at)
    db.execute(f'insert into {runtime} values(?,?,?,9001,3,?,?,?,?,99)',
               (a, a+1, pid+999, status, instance if placement == 'api' else None,
                None if placement == 'activity' else 1, None if placement == 'activity' else event))
    db.execute(f'insert into {sync} values(?,?,99,?,9001,?)',
               (None if placement == 'split' else 1, None if placement == 'split' else event,
                pid, None if placement == 'api' else instance))
    assert_two_wave_outcome(analyze(), reason)


@pytest.mark.parametrize('api_table', ['RUNTIME', 'DRIVER'])
@pytest.mark.parametrize('other,name_id,accepted', [(False, None, True), (False, 7, False), (False, 9876, False),
                                                   (True, 9876, True)])
def test_record_join_counts_unresolved_names(work_wait_capture, api_table, other, name_id, accepted):
    db, analyze = work_wait_capture
    rt = 'CUPTI_ACTIVITY_KIND_RUNTIME'
    db.execute(f'alter table {rt} add column eventId')
    db.execute('alter table CUPTI_ACTIVITY_KIND_CUDA_EVENT add column eventId')
    db.execute(f'update {rt} set eventId=3 where correlationId=261')
    table = 'CUPTI_ACTIVITY_KIND_' + api_table
    if table != rt:
        db.execute(f'create table {table} as select * from {rt} where 0')
    if name_id is not None:
        a = after_barrier(258)
        db.execute(f'insert into {table} values(?,?,?,261,?,0,null)',
                   (a, a+1, ((150 if other else 103) << 24)+999, name_id))
    assert_two_wave_outcome(analyze(), None if accepted else 'conflicting event record identity')


@pytest.mark.parametrize('corr,stream', [(246, 7), (310, 22), (261, 44), (291, 22),
                                       (250, 22), (388, 13), (264, 22), (294, 44)])
@pytest.mark.parametrize('field,value', [('streamId', -7), ('streamId', 99), ('streamId', None),
                                        ('streamId', 0xffffffff), ('streamId', 'matching'),
                                        ('contextId', -7), ('deviceId', -7), ('eventId', -7)])
def test_owned_api_raw_target(work_wait_capture, corr, stream, field, value):
    db, analyze = work_wait_capture
    rt = 'CUPTI_ACTIVITY_KIND_RUNTIME'
    db.execute(f'alter table {rt} add column {field}')
    db.execute(f'update {rt} set {field}=? where correlationId=?', (stream if value == 'matching' else value, corr))
    report = analyze()
    accepted = value not in (-7, 99)
    assert report['complete'] is accepted
    assert [len(w.get('rows', ())) for w in report['waves']] == [4 if accepted else 0, 4]


@pytest.mark.parametrize('eid,accepted', [(None, True), (0xffffffff, True), (2, True), (7, False), (-7, False)])
def test_work_record_unavailable_event(work_wait_capture, eid, accepted):
    db, analyze = work_wait_capture
    db.execute('alter table CUPTI_ACTIVITY_KIND_CUDA_EVENT add column eventId')
    db.execute('alter table CUPTI_ACTIVITY_KIND_RUNTIME add column eventId')
    db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set eventId=2 where correlationId=310')
    db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,3,22,?,310,?)', (103 << 24, eid))
    report = analyze()
    assert report['complete'] is accepted
    assert [len(w.get('rows', ())) for w in report['waves']] == [4 if accepted else 0, 4]


@pytest.mark.parametrize('mutation', ['absent', 'empty', 'duplicate', 'not-kernel', 'reversed', 'extra-span', 'other-stream'])
def test_grouped_kernel_evidence(mutation):
    wave = hardware_schedule_report()['waves'][155]
    ep = wave['endpoints'][0]
    if mutation == 'absent':
        del ep['kernels']
    elif mutation == 'empty':
        ep['kernels'] = []
    elif mutation == 'duplicate':
        ep['kernels'] *= 2
    elif mutation == 'other-stream':
        ep['kernels'].append(dict(ep['kernels'][0], corr=9876, stream=99))
    elif mutation == 'not-kernel':
        ep['kernels'][0]['kind'] = 'memcpy'
    elif mutation == 'reversed':
        ep['kernels'][0]['end_ns'] = ep['kernels'][0]['start_ns']
    else:
        ep['device'] *= 2
    with pytest.raises(ValueError, match='kernel'):
        screen.validate_profile_service(ep, wave['trial'], stratum=wave['stratum'])


@pytest.mark.parametrize('stratum', [p.C, p.D])
@pytest.mark.parametrize('delta', [-20, 0, 20])
def test_fused_price_rebuilt_from_changed_witness(stratum, delta):
    report = hardware_schedule_report()
    spec = next(s for s in p.schedule() if s['stratum'] == stratum and s['trial'] == 0)
    wave = report['waves'][spec['wave_id']]
    for rank, ep in wave['endpoints'].items():
        issue = ep['post'][0]-2
        start = issue + (70 if rank == 0 else 40)
        ep['kernels'][0]['start_ns'] = start-10
        ep['kernels'][0].update(api_start=issue+10, api_end=issue+15)
        ep['device'][0][0] = start
        ep['post_upper_witness_ns'].update(device=start+(delta if rank == 0 else 0), host=issue+150)
        ep['post'][1] = min(ep['post_upper_witness_ns'].values())
    rebuild_wave_diagnostics(spec, wave)
    report['grouped'] = [row for w in report['waves'] if w['trial'] >= 0 and w['stratum'] in (p.C, p.D)
                         for row in w.get('rows', ())]
    check_direct_readers(report, 'device witness contradicts kernel interior' if delta else None)


@pytest.mark.parametrize('isolated', [False, True])
def test_split_group_with_one_surviving_interior(tmp_path, monkeypatch, isolated):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, bidirectional=True, first_pair_only=isolated, two_waves=True)
    path = tmp_path / 'rank0.sqlite'
    with sqlite3.connect(path) as db:
        # Two ordered PG kernels; the second is shorter than the calibrated clock uncertainty.
        db.execute('update CUPTI_ACTIVITY_KIND_KERNEL set end=? where correlationId=270', (after_barrier(4800),))
        db.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL select ?,?,streamId,globalPid,285,shortName,deviceId,contextId '
                   'from CUPTI_ACTIVITY_KIND_KERNEL where correlationId=270', (after_barrier(4801), after_barrier(4802)))
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME select ?,?,globalTid,285,nameId,0 '
                   'from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=270', (after_barrier(285), after_barrier(287)))
    rehash(tmp_path, path.name)
    report = analyze(tmp_path, digest)
    assert report['complete']
    w = report['waves'][0]
    ep = w['endpoints'][0]
    assert len(ep['kernels']) == 2 and len(ep['device']) == 1
    assert ep['post_upper_witness_ns']['device'] > ep['device'][0][0]
    screen.validate_profile_service(ep, w['trial'], stratum=w['stratum'])
    # A distinct correlation alone proves neither which interiors survived nor
    # the hidden upper bound on the collapsed kernel's start.
    ep['post_upper_witness_ns']['device'] += 1
    with pytest.raises(ValueError, match='device witness contradicts kernel interior'):
        screen.validate_profile_service(ep, w['trial'], stratum=w['stratum'])
    ep['post_upper_witness_ns']['device'] -= 1
    ep['device'].clear()
    with pytest.raises(ValueError, match='device witness contradicts kernel interior'):
        screen.validate_profile_service(ep, w['trial'], stratum=w['stratum'])


@pytest.mark.parametrize('name,dst,accepted', [(42, None, False), (9876, None, False), (None, None, False),
                                               (None, 1, False), (None, 4, True)])
def test_unknown_copy_destination(tmp_path, monkeypatch, name, dst, accepted):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_pair_only=True)
    path = tmp_path / 'rank0.sqlite'
    with sqlite3.connect(path) as db:
        pid, t = 100 << 24, after_barrier(1200)
        db.execute('create table CUPTI_ACTIVITY_KIND_MEMCPY(start,end,streamId,globalPid,correlationId,deviceId,'
                   'contextId,srcDeviceId,dstDeviceId,srcKind,dstKind)')
        db.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(100,5,3)')
        db.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(?,?,51,?,7998,3,5,3,?,2,2)', (t, t+300, pid, dst))
        db.execute("insert into StringIds values(42, 'cudaMemcpyPeerAsync')")
        if name is not None:
            db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,7998,?,0)', (t-50, t-10, pid+999, name))
    rehash(tmp_path, path.name)
    report = analyze(tmp_path, digest)
    assert report['complete'] is accepted and [len(w.get('rows', [])) for w in report['waves']] == [int(accepted), 4]


@pytest.mark.parametrize('kind,src,dst,stream,api_stream,accepted', [
    (2, 2, 0, 7, None, True), (None, 2, 1, 7, 7, True), (None, None, None, 7, None, True),
    (None, 0, 2, 7, None, False), (2, 0, 2, 7, None, False), (1, 0, 2, 7, None, False),
    (2, 2, 0, -7, -7, False), (2, 2, 0, 0xffffffff, 0xffffffff, False), (2, 2, 0, 7.0, 7.0, False),
    (2, 2, 0, 7, 7.0, False), (2, 2, 0, 7, 0xffffffff, True),
])
def test_copy_memory_and_stream_bound(tmp_path, monkeypatch, kind, src, dst, stream, api_stream, accepted):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, first_pair_only=True)
    path = tmp_path / 'rank0.sqlite'
    with sqlite3.connect(path) as db:
        pid, t = 100 << 24, after_barrier(5195)
        db.execute('create table CUPTI_ACTIVITY_KIND_MEMCPY(start,end,streamId,globalPid,correlationId,deviceId,'
                   'contextId,copyKind,srcKind,dstKind)')
        db.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(?,?,?,?,7900,0,1,?,?,?)',
                   (t+3, t+8, stream, pid, kind, src, dst))
        db.execute('create table CUPTI_ACTIVITY_KIND_DRIVER as select *, null as streamId from CUPTI_ACTIVITY_KIND_RUNTIME where 0')
        db.execute("insert into StringIds values(42,'cuMemcpyDtoHAsync_v2')")
        db.execute('insert into CUPTI_ACTIVITY_KIND_DRIVER values(?,?,?,7900,42,0,?)', (t, t+1, pid+999, api_stream))
    rehash(tmp_path, path.name)
    report = analyze(tmp_path, digest)
    assert report['complete'] is accepted and [len(w.get('rows', [])) for w in report['waves']] == [int(accepted), 4]


@pytest.mark.parametrize('op', ['StreamWaitEvent', 'EventQuery', 'EventSynchronize'])
@pytest.mark.parametrize('api,activity', [(11, 11), (12, None), (None, 12), (11, 12), (12, 11), (12, 12)])
@pytest.mark.parametrize('at', [500, 5200])
def test_helper_observer_instances(work_wait_capture, op, api, activity, at):
    db, analyze = work_wait_capture
    events, sync, rt = ('CUPTI_ACTIVITY_KIND_' + k for k in ('CUDA_EVENT', 'SYNCHRONIZATION', 'RUNTIME'))
    for table, cols in ((events, 'eventId eventSyncId'), (sync, 'eventSyncId'), (rt, 'contextId eventId eventSyncId streamId')):
        for col in cols.split():
            db.execute(f'alter table {table} add column {col}')
    pid, t = 103 << 24, after_barrier(at)
    db.execute(f'insert into {events} values(1,3,22,?,310,2,11)', (pid,))
    db.execute(f'update {sync} set eventSyncId=11 where correlationId=388')
    db.execute('insert into StringIds values(42,?)', ('cuda'+op,))
    stream = 99 if op == 'StreamWaitEvent' else None
    db.execute(f'insert into {rt} values(?,?,?,9001,42,0,1,2,?,?)', (t, t+1, pid+999, api, stream))
    db.execute(f'insert into {sync} values(1,2,?,?,9001,?)', (stream, pid, activity))
    assert_two_wave_outcome(analyze(), 'intervening consumption of another Work' if at == 500 and 12 in (api, activity) else None)


@pytest.mark.parametrize('corr,st', [(310, 22), (261, 44)])
@pytest.mark.parametrize('act,api,ok', [(None, 'match', True), (0xffffffff, 'match', True), ('match', None, True),
                                       ('match', 'match', True), ('match', 99, False), (-7, 'match', False), (None, -7, False)])
def test_record_complementary_stream(work_wait_capture, corr, st, act, api, ok):
    db, analyze = work_wait_capture
    events, rt = 'CUPTI_ACTIVITY_KIND_CUDA_EVENT', 'CUPTI_ACTIVITY_KIND_RUNTIME'
    db.execute(f'alter table {rt} add column streamId')
    db.execute(f'update {rt} set streamId=? where correlationId=?', (st if api == 'match' else api, corr))
    if corr == 310:
        db.execute(f'insert into {events} values(1,3,22,?,310)', (103 << 24,))
    db.execute(f'update {events} set streamId=? where correlationId=?', (st if act == 'match' else act, corr))
    report = analyze()
    assert report['complete'] is ok and [len(w.get('rows', [])) for w in report['waves']] == [4 if ok else 0, 4]


@pytest.mark.parametrize('corr,field,expected', [(5092, 'contextId', 1), (5092, 'deviceId', 3), (5092, 'streamId', None),
                                                (5092, 'eventSyncId', 11), (5050, 'streamId', 7), (5114, 'streamId', 13)])
@pytest.mark.parametrize('table', ['RUNTIME', 'SYNCHRONIZATION'])
@pytest.mark.parametrize('value', ['match', -7, 99, None, 0xffffffff])
def test_tail_operands(work_wait_capture, table, corr, field, expected, value):
    db, analyze = work_wait_capture
    tab = 'CUPTI_ACTIVITY_KIND_' + table
    if field not in {r[1] for r in db.execute(f'pragma table_info({tab})')}:
        db.execute(f'alter table {tab} add column {field}')
    if field == 'eventSyncId':
        db.execute('alter table CUPTI_ACTIVITY_KIND_CUDA_EVENT add column eventSyncId')
        db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,3,22,?,310,11)', (103 << 24,))
    db.execute(f'update {tab} set {field}=? where correlationId=?', (expected if value == 'match' else value, corr))
    ok = value == 'match' or value in (None, 0xffffffff) and (
        table == 'RUNTIME' or field in ('deviceId', 'eventSyncId') or expected is None)
    report = analyze()
    assert report['complete'] is ok and [len(w.get('rows', [])) for w in report['waves']] == [4 if ok else 0, 4]


@pytest.mark.parametrize('fault', ['matched', 'optional', 'peer', 'nonexistent', 'record-stream', 'api-stream', 'api-device',
                                  'wait-stream', 'wait-event', 'wait-instance', 'partial', 'missing', 'reused', 'duplicate-interval'])
def test_direct_work_binding(fault):
    report = hardware_schedule_report()
    wave = report['waves'][155]
    ep = wave['endpoints'][0]
    kernel = ep['kernels'][0]
    rec, wait = ep['completion']['record'], ep['completion']['wait']
    for obj in (rec, wait):
        obj['call'].update({k: obj[k] for k in ('stream', 'device', 'context')})
        obj['call'].update(instance=11, event=wait['event'])
    if fault == 'optional':
        rec['call'].update(stream=None, event=0xffffffff)
        del wait['call']['instance']
    elif fault in ('peer', 'nonexistent'):
        kernel['device'] = 1 if fault == 'peer' else 99
    elif fault == 'record-stream':
        rec['stream'] = 99
    elif fault == 'api-stream':
        rec['call']['stream'] = 99
    elif fault == 'api-device':
        wait['call']['device'] = False
    elif fault == 'wait-stream':
        wait['stream'] = kernel['stream']
    elif fault == 'wait-event':
        wait['event'] += 1
    elif fault == 'wait-instance':
        rec['call']['instance'] += 1
    elif fault == 'partial':
        ep['completion'] = {'record': {'call': {}}}
    elif fault == 'missing':
        del ep['completion']
    elif fault == 'reused':
        rec['call']['corr'] = kernel['corr']
    elif fault == 'duplicate-interval':
        ep['kernels'].append(dict(kernel, corr=912345))
        ep['post_upper_witness_ns']['device'] += 20
    check_direct_readers(report, None if fault in ('matched', 'optional') else 'wave 155 evidence')


def test_split_kernel_calibration_replay(tmp_path, monkeypatch):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, bidirectional=True, two_waves=True)
    path = tmp_path / 'rank0.sqlite'
    with sqlite3.connect(path) as db:
        db.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL select start,end,streamId,globalPid,285,shortName,deviceId,contextId '
                   'from CUPTI_ACTIVITY_KIND_KERNEL where correlationId=270')
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME select ?,?,globalTid,285,nameId,0 '
                   'from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=270', (after_barrier(285), after_barrier(287)))
    rehash(tmp_path, path.name)
    wave, sibling = analyze(tmp_path, digest)['waves']
    assert 'duplicate SendRecv kernel interval' in wave['rejected'] and sibling['rows']
