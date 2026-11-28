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
from analyze_cp_p2p_benchmark import assemble
from context_readiness import transport_statistics, transport_trials
import evaluate_t05_transport_sensitivity as screen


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
                eps[r] = dict(post=[0, 100], release=[duration, duration + 100], device=[[1000, duration - 1000]])
                controls[r] = dict(token=p.tokens(slot, src), span_ns=[0, duration + 100], query=duration - 50,
                                   eligible=100, completed=False)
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
    assert p.matched_skew_policy().items() <= plan.items()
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
        raw['probes']['held'] = [9000, 9030]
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
        r: dict(token=p.tokens(12, r - r % 2), span_ns=[0, 300000], query=1000, eligible=300, completed=False)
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


def sql_capture(tmp_path, monkeypatch, bad_token=False, two_waves=False, *, warmup=False, nvml_map=tuple(range(8)),
                channels=2):
    from contextlib import closing
    from target_dense_timing_matrix import sha256
    import submit_cp_p2p_benchmark as submit

    wave = dict(wave_id=0, groups=list(map(list, p.PAIRS)), stratum=p.B, repetition=0, orientation=0, trial=-1 if warmup else 0)
    plan = dict(
        waves=[wave, dict(wave, wave_id=1, trial=1)] if two_waves else [wave],
        marker='sql-fixture',
        **p.matched_skew_policy(),
        min_simultaneous_per_cell=1,  # the mocked registration has only one or two waves
        transport_policy=p.TARGET_TRANSPORT,
        nccl_library='fixture.so',
        source_sha256={'fixture.so': 'a' * 64},
        modes=['minimal', 'profile'],
    )
    monkeypatch.setattr(submit, 'plan', lambda marker: plan)

    def save(name, value):
        (tmp_path / name).write_text(json.dumps(value))

    save('plan.json', plan)
    digest = sha256(tmp_path / 'plan.json')
    for rank in range(8):
        with closing(sqlite3.connect(tmp_path / f'rank{rank}.sqlite')) as db:
            raw = trace_endpoint(db, rank=rank, raw_only=True, nccl_pairs=True)
            if two_waves:
                for table, fields in {
                    'NVTX_EVENTS': f"start+10000,end+10000,globalTid,replace(text,'t05:{rank}:0:','t05:{rank}:1:')",
                    'CUPTI_ACTIVITY_KIND_RUNTIME': 'start+10000,end+10000,globalTid,correlationId+10000,nameId,returnValue',
                    'CUPTI_ACTIVITY_KIND_KERNEL': 'start+10000,end+10000,streamId,globalPid,correlationId+10000,shortName,deviceId,contextId',
                    'CUPTI_ACTIVITY_KIND_CUDA_EVENT': 'contextId,deviceId,streamId,globalPid,correlationId+10000',
                    'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION': 'contextId,eventId,streamId,globalPid,correlationId+10000',
                }.items():
                    db.execute(f'insert into {table} select {fields} from {table}')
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
                },
                blocking_wait=False,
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
                affinity=[1],
            )
            control = dict(
                raw,
                span_ns=[0, 6999],
                eligible=300,
                query=999,
                completed=False,
                token=p.tokens(0, rank - rank % 2),
            )
            if bad_token and rank == 3 and mode == 'profile':
                control['token'][2] = p.POISON
            waves = {'0': control}
            if two_waves:
                waves['1'] = dict(
                    control,
                    token=p.tokens(1, rank - rank % 2),
                    anchors={n: t + 10000 for n, t in raw['anchors'].items()},
                    probes={n: [t + 10000 for t in v] for n, v in raw['probes'].items()},
                )
            save(
                f'{mode}-{rank}.json',
                dict(mode=mode, registration=digest, settings=setting, waves=waves),
            )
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
    ("insert into TARGET_INFO_GPU values (99,'H800',' gpu-id2 ','0000:f7:00.0')", 'duplicate'),
    ("insert into TARGET_INFO_GPU values (99,'H800','other','0000:4e:00.0')", 'duplicate'),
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
    assert not out['complete'] and good == before['waves'][1] and out['directed']['trials'] == good['rows']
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
        monkeypatch.setattr(ev, 'BOUNDS_APPROVALS', {ref['sha256']})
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
from cp_p2p_benchmark import native_nccl_environment
ctypes.CDLL(None).setenv(b'NCCL_P2P_DISABLE', b'1', 1)
assert 'NCCL_P2P_DISABLE' not in os.environ
assert native_nccl_environment()['NCCL_P2P_DISABLE'] == '1'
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
    monkeypatch.setattr(ev, 'CAPTURE_RELEASES', frozenset([release['sha256']]))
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
    (2, 397, 398, False, False),  # strictly after wait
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
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,9001,2,0)', (start, end, pid+104))
        db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,3,99,?,9001,?)', (pid, eid))
    rehash(tmp_path, f.name)
    report = analyze(tmp_path, plan)
    bad, good = report['waves']
    assert report['complete'] is not refuses and good == baseline['waves'][1]
    if refuses:
        assert 'r3: overwritten or ambiguous event recording' in bad['rejected']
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

    plan = sql_capture(tmp_path, monkeypatch, two_waves=True, warmup=warmup)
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


def test_four_pair_cell_accounting_and_independent_reopen(tmp_path):
    from analyze_cp_p2p_benchmark import wave_outcome, completeness
    from target_dense_timing_matrix import write_json

    waves = []
    for spec in p.schedule():
        slot, regime = spec['wave_id'], spec['stratum']
        eps, controls = {}, {}
        for group in spec['groups']:
            for r in group:
                delta = 350_000 if regime in (p.B, p.D) and r in (6, 7) and spec['trial'] >= 8 else 0
                eps[r] = dict(post=[delta, delta+100], release=[delta+300_000, delta+300_100],
                              device=[[delta+1_000, delta+290_000]])
                src = r^1 if regime in (p.C, p.D) or r%2 != spec['orientation'] else r
                controls[r] = dict(token=p.tokens(slot, src), span_ns=[0, 6999], eligible=300, query=999, completed=False)
        waves.append(dict(wave_outcome(spec, eps, controls), incomplete=False))
    complete, cells = completeness(waves, p.MIN_SIMULTANEOUS_PER_CELL)
    assert complete and len(waves) == 675 and len(cells) == 9 and all((c['admitted'], c['rejected']) == (8, 2) for c in cells)
    rows = [r for w in waves if w['trial'] >= 0 for r in w.get('rows', [])]
    report = dict(format='t05-p2p-analysis-v1', registration='1'*64, inventory_sha256='2'*64, waves=waves,
                  min_simultaneous_per_cell=8, max_post_spread_ns=250_000, simultaneous_cells=cells, **p.matched_skew_policy(),
                  directed=dict(trials=[r for r in rows if r['stratum'] in (p.A, p.B)]),
                  grouped=[r for r in rows if r['stratum'] in (p.C, p.D)])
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
    with pytest.raises(screen.MissingBound, match='reproduced retained wave outcome'):
        screen.check_acquisition(saved)
    bad = next(w for w in waves if w['stratum'] == p.D and w['trial'] == 8)
    for reason in p.SIMULTANEITY_REJECTIONS:
        assert completeness([dict(w, rejected=reason) if w is bad else w for w in waves], 8)[0]
    for field in ('endpoints', 'minimal'):
        modified = dict(bad, **{field: {**bad[field], 0: {'rejected': 'unresolved'}}})
        assert not completeness([modified if w is bad else w for w in waves], 8)[0]
    bad['rejected'] = 'unregistered rejection'
    assert not completeness(waves, 8)[0]
    with pytest.raises(screen.MissingBound, match='reproduced retained wave'):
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
    warmup['rejected'] = 'first-touch memcpy'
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
        assert len(first['rows']) == 4 and report['directed']['trials'] == first['rows'] + sibling['rows']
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
        db.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set correlationId=?, syncType=?, start=388,end=390 where correlationId=388',
                   (corr, sync_type))
    rehash(tmp_path, f.name)
    assert_two_wave_outcome(analyze(tmp_path, digest), None if corr else 'r3: ambiguous drain wait activity')


@pytest.mark.parametrize('helper_time,helper_inst,helper_event,final_inst,refusal', [
    (305, 11, 2, 11, 'already consumed'),
    (305, 11, 2, None, 'already consumed'),
    (305, 12, 2, None, None),
    (392, 11, 9, 11, 'conflicting event IDs'),
    (392, 11, 2, 11, None),
    (333, 12, 2, None, 'intervening consumption'), (333, 12, 2, 11, 'intervening consumption'),
    (333, 11, 2, None, None), (333, 12, 9, 11, None), (392, 12, 2, 11, None),
])
def test_explicit_work_instance_history(tmp_path, monkeypatch, helper_time, helper_inst, helper_event, final_inst, refusal):
    from analyze_cp_p2p_benchmark import analyze

    digest = sql_capture(tmp_path, monkeypatch, two_waves=True)
    f = tmp_path / 'rank3.sqlite'
    pid = 103 << 24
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
    digest = sql_capture(tmp_path, monkeypatch, two_waves=True, warmup=warmup)
    f = tmp_path / f'{mode}-2.json'
    rank = json.loads(f.read_bytes())
    rank['waves']['0'][field] = value
    f.write_text(json.dumps(rank))
    rehash(tmp_path, f.name)
    report = analyze(tmp_path, digest)
    assert_two_wave_outcome(report, 'r2: invalid control query')
    key = 'minimal' if mode == 'minimal' else 'endpoints'
    assert report['waves'][0][key][2]['rejected'] == 'invalid control query' and report['waves'][0]['incomplete']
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
    db.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set syncType=3,start=?,end=? where correlationId=388', times)
    assert_two_wave_outcome(result(), reason)


@pytest.mark.parametrize('stream,stream_only,reason', [
    (22, False, 'unexplained wait'), (None, False, 'unexplained wait'), (0xffffffff, False, 'unexplained wait'),
    (-3, False, 'unexplained wait'), (0x100000000, False, 'unexplained wait'), (99, False, None), (22, True, None),
])
def test_incomplete_type3_destination(work_wait_capture, stream, stream_only, reason):
    db, result = work_wait_capture
    pid = 103 << 24
    db.execute('update CUPTI_ACTIVITY_KIND_KERNEL set start=4200 where correlationId=270')
    for col in ('syncType', 'start', 'end'):
        db.execute(f'alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column {col}')
    if stream_only:
        db.execute("insert into StringIds values(99,'cudaStreamSynchronize')")
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(266,267,?,9001,99,0)', (pid+104,))
    db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(1,?,?,?,?,3,266,267)',
               (0xffffffff if stream_only else 9, stream, pid, 9001 if stream_only else 0))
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
        w['minimal'][1]['completed'] = True  # retain the independent clean-run failure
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
