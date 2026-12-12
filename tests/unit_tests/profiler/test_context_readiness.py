"""CPU contract exercise. No native acceptance samples or GPU timing inputs."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256 as sha256_bytes
import json
import os
from pathlib import Path
import re
from threading import Event, Thread
from time import perf_counter_ns

import pytest


@pytest.fixture(autouse=True)
def cpu_scheduler_environment(monkeypatch):
    monkeypatch.setenv('SIMULATOR_HARDWARE_TYPE', 'cpu')
    monkeypatch.setenv('SIMULATOR_CC_BACKEND', 'analytical')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')


def write(path, data):
    path.write_text(json.dumps(data, separators=(',', ':')))
    return path


def local_parent(phase, n, rank, mb, entry):
    # Independent two-lane logical clock. Device durations are the placement example's
    # 4/3/2/1 ms. On CPU these are scripted clock ticks, never H800 observations.
    clock = entry
    intervals = []
    actions = []
    restores = []

    def enqueue(role):
        nonlocal clock
        start = clock
        if role.startswith('post.'):
            clock += (rank + 1) * 100_000
        intervals.append([start, clock])
        return clock

    def work(role, available, ticks=0):
        start = max(enqueue(role), available)
        intervals.append([start, start + ticks])
        return start + ticks

    done = work('before', entry)
    for i in range(n):
        if i:
            done = work('between', done)
        base = work('setup', done)
        post = max(enqueue('post.0'), base)
        a = work('partial.0', post, 4_000_000)
        if phase == 'forward':
            remote = work('partial.1', base, 3_000_000)
            consumer = intervals[-1][0]
            correction = work('correction.0', a, 2_000_000)
            done = work('correction.1', max(remote, correction), 1_000_000)
            done = max(enqueue('join'), done)
            actions.append([post, consumer, consumer, done])
            done = work('finish', done)
        else:
            corrected = work('correction.0', a, 2_000_000)
            first = intervals[-1][0]
            post1 = max(enqueue('post.1'), corrected)
            remote = work('partial.1', post1, 3_000_000)
            done = work('correction.1', remote, 1_000_000)
            second = intervals[-1][0]
            done = max(enqueue('join'), done)
            actions.extend([[post, first, first, done], [post1, second, second, done]])
        for b in range(1 if phase == 'forward' else 2):
            t = entry - 1000 + len(restores) * 2
            restores.append([i, b, t, t + 1])
    end = work('after', done)
    return dict(
        phase=phase, mb=mb, parent_ns=[entry, end], intervals_ns=intervals, actions_ns=actions, restores=restores
    )


def pipe_trial(size):
    """An actual isolated CPU byte transfer with the reader ready before the writer posts."""
    opened = Event()
    ticks = []
    payload = b'x' * size
    rd, wr = os.pipe()

    def receive():
        left = size
        ticks.append(perf_counter_ns())
        opened.set()
        while left:
            data = os.read(rd, left)
            assert data
            left -= len(data)
        ticks.append(perf_counter_ns())

    try:
        thread = Thread(target=receive)
        thread.start()
        opened.wait()
        send = perf_counter_ns()
        assert os.write(wr, payload) == size
        thread.join()
    finally:
        os.close(rd)
        os.close(wr)
    return [send, ticks[0]], ticks[1]


@pytest.fixture(scope='module')
def contract(tmp_path_factory, request):
    paths_patch = pytest.MonkeyPatch()
    request.addfinalizer(paths_patch.undo)
    here = Path(__file__).resolve()
    paths_patch.syspath_prepend(str(here.parent))  # The structural fixture also imports a sibling.
    paths_patch.syspath_prepend(str(here.parents[3] / 'tests/integration/megatron_fidelity'))
    import context_readiness as cr
    from context_operands import rank_binding
    from target_timing_cases import TASK

    case = cr.get_case('dense_te_cp2')
    spec = cr.protocol(case)
    d = tmp_path_factory.mktemp('price')
    qsha = cr.digest(case.evidence()['qualification'])
    identity, q, n, roots = cr.released(case, qsha)
    env = dict(
        device='cpu-contract',
        topology='CPU placement fixture, POSIX pipe',
        torch=n['torch'],
        te='2.20.2',
        backend='1',
        layout='sbhd',
        connections='1',
        blocking_wait='stream',
        stream_priorities='equal',
        host_placement='one logical issuer per rank',
        threads='1',
        driver='CPU logical clock',
    )

    def header(run, purpose):
        return dict(
            identity=identity,
            domain='cpu-contract',
            environment=env,
            run=run,
            purpose=purpose,
            pilot_steps=None,
            repetition=0,
            input_sha256=roots,
            instrument=dict(path=__file__, sha256=cr.digest(__file__)),
        )

    paths = dict(strict=[], local=[])
    bindings = {}
    trials = []
    controls = []
    schemas = {phase: cr.schema(phase, spec.invocations) for phase in spec.rounds}
    for rank in range(case.world):
        strict = TASK / f'target_dense_te_cp2_strict_replay_business_20261126_rank{rank}.json'
        (original,) = [k for k, v in json.loads(strict.read_bytes())['source_sha256'].items() if v == qsha]
        binding = rank_binding(case, rank, q, original, qsha, n['ranks'][rank])
        bindings[rank] = binding
        steps = []
        for ordinal in range(5, 15):
            base = ordinal * 10**12
            parents = [
                local_parent(p, spec.invocations, rank, mb, base + (1 + i * case.microbatches + mb) * 10**9)
                for i, p in enumerate(spec.rounds)
                for mb in range(case.microbatches)
            ]
            steps.append(
                dict(
                    ordinal=ordinal,
                    inventory=binding['context_steps'][ordinal],
                    preload_ns=[base, base + 5],
                    validation_ns=[base + 5, base + 10],
                    parents=parents,
                )
            )
        ledger = dict(
            **header(f'cpu-local-{rank}', 'qualified-wait-free-replay'),
            rank=rank,
            strict_sha256=cr.digest(strict),
            clock=cr.CLOCK,
            endpoints=schemas,
            action_endpoints=['effective_post', 'device_eligibility_before_wait', 'consumer_first_use', 'join'],
            mode='wait-free/pre-restored-or-excluded',
            recording='separate-native-operands',
            validation='before-step',
            clock_error_ns=0,
            resolution_ns=1,
            steps=steps,
        )
        paths['local'].append(write(d / f'local{rank}.json', ledger))
        paths['strict'].append(strict)
        group = spec.members(rank)
        size = spec.elements * 2
        posts, release = pipe_trial(size)
        trials.append(
            dict(
                group=group,
                src=rank,
                dst=next(r for r in group if r != rank),
                bytes=size,
                primitive='batch_isend_irecv',
                clock='common_aligned_ns',
                end='usable_release',
                start='effective_posts',
                grouped_completion=False,
                alignment_error_ns=0,
                posts_ns=posts,
                release_ns=release,
            )
        )
        early = dict(
            release_ns=10,
            drain_ns=20,
            return_ns=21,
            partial0_ns=[0, 15],
            partial1_ns=[21, 50],
            correction_issue_ns=25,
            correction0_ns=[25, 40],
        )
        late = dict(early, release_ns=200, partial1_ns=[200, 240], correction0_ns=[190, 210])
        controls.append(dict(rank=rank, baseline=early, sham=early, delayed=late))
    paths['policy'] = write(
        d / 'controls.json', dict(**header('cpu-control', 'non-acceptance-peer-control'), ranks=controls)
    )
    paths['transport'] = write(
        d / 'links.json',
        dict(
            **header('cpu-pipe', 'directed-link-calibration'),
            basis='both_posts_effective_to_usable_release',
            accounting=cr.DIRECTED,
            trials=trials,
        ),
    )
    price = d / 'frozen.json'
    cr.freeze(case, paths, price, qualification=qsha, domain='cpu-contract')
    return case, bindings, paths, price, cr


def selected_sample(directory, case, bindings, late, *, structure=None):
    """Build a complete released-on *shape* from the existing independent structural trace fixture."""
    from analyze_target_dense_q6 import Inputs, capture_samples, sha256
    from test_context_attention_simulation import native_sample

    directory.mkdir()
    lines, sidecars = native_sample(directory / 'structure') if structure is None else structure
    inputs = Inputs(directory)
    inputs.context_bindings = bindings
    selected = []
    sample = {}
    for rank, original in lines.items():
        src = json.loads(sidecars[rank].read_bytes())
        base = src['samples'][-1]['commands']
        trace = []
        samples = []
        for i in range(15):
            commands = []
            if i >= 5:
                mapping = {}
                for line in original:
                    name = line.split(':', 2)[2].split('(', 1)[0]
                    width = 1 if name in ('optimizer_step', 'dp_allreduce') else case.microbatches
                    raw = re.sub(
                        r'\bbatch_id=(\d+)', lambda m: f'batch_id={int(m[1]) + (i - 5) * width}', line, count=1
                    )
                    uid = 'cmd-' + sha256_bytes(f'{i}:{rank}:{line}'.encode()).hexdigest()[:12]
                    raw = re.sub(r'cmd_uid=[^,)]*', 'cmd_uid=' + uid, raw, count=1)
                    if 'group_kind=pp' in raw:
                        raw = re.sub(r'\bduration=[\d.]+', 'duration=0.0', raw, count=1)
                    if late and rank == 1 and name == 'get_batch' and i == 5 and 'batch_id=0,' in raw:
                        raw = re.sub(r'\bduration=([\d.]+)', lambda m: f'duration={float(m[1]) + 20.0}', raw, count=1)
                    mapping[line] = raw
                    trace.append(raw)
                for cmd in base:
                    raw = mapping[cmd['trace']]
                    duration = float(re.search(r'\bduration=([\d.]+)', raw)[1])
                    commands.append(dict(cmd, trace=raw, duration_ms=duration))
            samples.append(
                dict(
                    ordinal=i,
                    measured=i >= 5,
                    commands=commands,
                    forward_count=case.microbatches,
                    backward_count=case.microbatches,
                    optimizer_count=1,
                )
            )
        txt = directory / f'rank{rank}.txt'
        txt.write_text('\n'.join(trace) + '\n')
        binding = bindings[rank]
        report = dict(
            src,
            samples=samples,
            synthetic_fixture=True,
            source_sha256=binding['sources'],
            trace_sha256=sha256(txt),
            passed=True,
            pilot_steps=None,
            recorded_steps=15,
            warmup_steps=5,
            pipeline_receives=15 * case.pipeline_receives_per_step(rank),
            qualification_sha256=binding['qualification_sha256'],
            context_manifest_sha256=binding['context_manifest_sha256'],
            context_steps=binding['context_steps'],
            reductions=[
                dict(
                    ordinal=i,
                    collectives=[dict(item, local_input_exact=True, output_exact=True) for item in items],
                )
                for i, items in enumerate(binding['reductions'])
            ],
        )
        business = write(directory / f'rank{rank}.json', report)
        row = dict(rank=rank, mode='on', repetition=0, rank_business=str(business), trace=str(txt))
        selected.append(row)
        inputs.expected.update({str(p): sha256(p) for p in (business, txt)})
        _, grouped = capture_samples(inputs, business, txt, rank, 'on', case, allow_fixture=True)
        sample[rank] = grouped[5]
    return inputs, selected, sample


def test_price_drives_formal_scheduler_with_acceptance_sealed(contract, tmp_path):
    from analyze_target_dense_q6 import bind_context_sample, checked_budget, prepare_sample
    from simulate_trace_step import simulate

    case, bindings, _, price, cr = contract
    original = price.read_bytes()
    q = bindings[0]['qualification_sha256']
    ref = dict(path=str(price), sha256=cr.digest(price), qualification_sha256=q)
    observed = []
    for late in (False, True):
        run = tmp_path / str(late)
        inputs, rows, lines = selected_sample(run, case, bindings, late)
        # No actual_ms, native timing business, profile, or off reference. All selected trace digests excluded.
        bound = checked_budget(case, ref, inputs, price_domain='cpu-contract')
        traces, sched = prepare_sample(lines, run / 'prepared', case)
        spec = bind_context_sample(case, inputs, rows, lines, traces, 0, 5, ref, price_domain='cpu-contract')
        result = simulate(
            traces,
            sched,
            world_size=4,
            local_size=4,
            pp_size=2,
            tp_size=1,
            exp_size=1,
            microbatches=4,
            case=case,
            context_sample=write(run / 'sample.json', spec),
            price_domain='cpu-contract',
        )
        att = result['attention']
        nodes = {n['id']: n for n in att['nodes']}
        prefix = 'rep0/sample5/forward/mb0/cp0,1'
        wait = nodes[prefix + '/r0/inv0/block1/partial_attention']
        parent = next(p for p in att['parents'] if (p['rank'], p['phase'], p['microbatch']) == (0, 'forward', 0))
        join = nodes[parent['join_id']]['finish_ms']
        successor = next(
            op['join_time']
            for op in result['ranks'][0]['communication']
            if op['name'] == 'send_forward' and op['batch_id'] == 0
        )
        assert (
            successor >= join
            and result['execution_completed']
            and att['context_mode'] == 'formal'
            and att['price_domain'] == 'cpu-contract'
        )
        assert att['no_pending_work'] and len(att['transfers']) == 768
        views = Counter(
            op['transfer_id'] for r in result['ranks'] for op in r['communication'] if op['group_kind'] == 'cp'
        )
        assert len(views) == 768 and set(views.values()) == {2}
        for link in att['transfers']:
            src, dst = link['prediction_group']
            ep = link['endpoints'][0]['launch']
            assert link['ready_ms'] == max(nodes[k]['finish_ms'] for k in link['predecessors'])
            assert (
                link['duration_ms']
                == bound.transport[(tuple(ep['group_ranks']), src, dst, ep['payload_bytes'], ep['primitive'])]
            )
            assert link['timing_provenance'] == 'separate directed service trial'
        consumed = set()
        for node in nodes.values():
            role = node.get('budget_role') or node.get('issue_role')
            if role:
                k = cr.cell_key(*divmod(node['rank'], case.cp), node['phase'], role)
                assert node['duration_ms'] == bound.cells[k]
                consumed.add(k)
        assert consumed == bound.cells.keys() and price.read_bytes() == original
        observed.append(
            (
                nodes[prefix + '/r1/inv0/block0/send_cp/post']['finish_ms'],
                wait['local_readiness_ms'],
                wait['exposed_wait_ms'],
                join,
                successor,
            )
        )
    early, late = observed
    assert late[1] == early[1]
    print('CPU contract (peer post, local frontier, exposed wait, parent join, PP successor), ms:', observed)
    for i in (0, 2):
        assert late[i] - early[i] == pytest.approx(20.0), (early, late)
    assert late[3] > early[3] and late[4] > early[4], (early, late)


@pytest.mark.parametrize(
    'fault,reason',
    [
        ('union', 'GPU-active union'),
        ('relabelled', 'union or relabelled'),
        ('pilot', 'pilot cannot'),
        ('foreign', 'foreign operands'),
        ('held', 'missing held-out'),
        ('local', 'native acceptance data among local'),
        ('policy', 'native acceptance data among policy'),
        ('transport', 'native acceptance data among transport'),
        ('changed price', 'does not reproduce'),
        ('cpu as native', 'ordinary evidence'),
    ],
)
def test_refuse_before_acceptance(contract, tmp_path, fault, reason):
    from analyze_target_dense_q6 import read_formal_budget

    case, bindings, paths, price, cr = contract
    row = json.loads(price.read_bytes())
    q = bindings[0]['qualification_sha256']
    denied = set()
    domain = 'cpu-contract'
    if fault == 'union':
        row['format'] = 'qualified-cp-role-medians-v5'
    if fault == 'relabelled':
        row.pop('basis')
        row['node_statistic'] = {'partial.0': 'active_ms'}
    if fault == 'pilot':
        row['pilot_steps'] = 2
    if fault == 'foreign':
        q = 'e' * 64
    if fault == 'held':
        row.pop('held_comparisons')
    if fault in ('local', 'transport', 'policy'):
        denied.add(cr.digest(paths['local'][1] if fault == 'local' else paths[fault]))
    if fault == 'changed price':
        row['cells'][next(iter(row['cells']))] += 1
    if fault == 'cpu as native':
        domain = 'H800_SXM'
    bad = write(tmp_path / 'artifact.json', row)
    with pytest.raises(ValueError, match=reason):
        read_formal_budget(case, bad, cr.digest(bad), q, denied, price_domain=domain)


@pytest.mark.parametrize(
    'fault,source,reason',
    [
        ('no link', 'transport', 'separate transport'),
        ('span', 'transport', 'inclusive exchange'),
        ('peer', 'transport', 'group, direction'),
        ('purpose', 'policy', 'native acceptance or foreign'),
        ('lineage', 'local', 'acceptance-derived'),
        ('foreign', 'local', 'foreign operands'),
        ('missing ordinal', 'local', 'missing pooling or held-out'),
        ('shift held', 'local', 'held-out .*veto'),
        ('censored', 'local', 'censored'),
        ('wait in first use', 'local', 'censored by a wait'),
        ('late restore', 'local', 'restore'),
        ('preload', 'local', 'preload'),
        ('backend', 'local', 'unresolved backend'),
        ('host gap', 'local', 'non-contiguous'),
    ],
)
def test_refuse_at_freeze(contract, tmp_path, fault, source, reason):
    case, bindings, paths, _, cr = contract
    paths = deepcopy(paths)
    path = paths[source][0] if source == 'local' else paths[source]
    row = json.loads(path.read_bytes())
    if fault == 'span':
        row['basis'] = 'inclusive_post_to_first_use'
    if fault == 'peer':
        row['trials'][0]['dst'] = 2
    if fault == 'purpose':
        row['purpose'] = 'native-acceptance-off'
    if fault == 'lineage':
        row['input_sha256']['native_acceptance_off'] = 'f' * 64
    if fault == 'foreign':
        row['identity']['qualification_sha256'] = '1' * 64
    if fault == 'missing ordinal':
        row['steps'].pop(6)
    if fault == 'shift held':
        row['steps'][5]['parents'][0]['actions_ns'][0][3] += 10_000_000
    if fault == 'wait in first use':
        row['steps'][0]['parents'][0]['actions_ns'][0][2] += 10
    if fault == 'censored':
        row['endpoints']['forward'][0][-1] = 'after_peer_wait'
    if fault == 'late restore':
        row['steps'][0]['parents'][0]['restores'][-1][-1] += 10**9
    if fault == 'preload':
        row['steps'][0]['validation_ns'][1] = row['steps'][0]['parents'][0]['parent_ns'][1]
    if fault == 'backend':
        row['environment']['backend'] = 'auto'
    if fault == 'host gap':
        row['steps'][0]['parents'][0]['intervals_ns'][4][0] += 1
    if source == 'local':
        paths[source][0] = write(tmp_path / 'bad.json', row)
    else:
        paths[source] = write(tmp_path / 'bad.json', row)
    if fault == 'no link':
        paths.pop('transport')
    output = tmp_path / 'frozen.json'
    with pytest.raises(ValueError, match=reason):
        cr.freeze(case, paths, output, qualification=bindings[0]['qualification_sha256'], domain='cpu-contract')
    assert not output.exists()


@pytest.mark.parametrize('source',['local','transport'])
def test_measurement_run_exclusions_at_all_budget_entries(contract, tmp_path, source):
    from analyze_target_dense_q6 import read_formal_budget
    case, bindings, paths, price, cr = contract
    q = bindings[0]['qualification_sha256']; row = json.loads(price.read_bytes()); paths=deepcopy(paths)
    measurement = json.loads((paths[source][0] if source=='local' else paths[source]).read_bytes())
    def refuse(denied, reason, artifact):
        with pytest.raises(ValueError,match=reason):
            cr.freeze(case,paths,tmp_path/'refused',qualification=q,domain='cpu-contract',forbidden=denied)
        with pytest.raises(ValueError,match=reason): cr.read(case,artifact,q,denied,'cpu-contract')
        p=write(tmp_path/'candidate.json',artifact)
        with pytest.raises(ValueError,match=reason):
            read_formal_budget(case,p,cr.digest(p),q,denied,price_domain='cpu-contract')
    refuse([measurement['run']], 'native acceptance run identity', row)
    original = measurement['run']
    for invalid in (None,'', ' '+original, original+' '):
        if invalid is None: measurement.pop('run')
        else: measurement['run']=invalid
        path=write(tmp_path/'measurement.json',measurement); ref={'path':str(path),'sha256':cr.digest(path)}
        if source=='local': paths[source][0]=path; row['inputs'][source][0]=ref
        else: paths[source]=path; row['inputs'][source]=ref
        refuse([original], 'missing or reused run identity|unknown measurement field', row)


def test_interval_budget_needs_both_early_releases():
    from test_late_peer_intervals import witness, receiver_group, calibrate_trial, reseal
    from late_peer_rule import interval_verdicts
    from late_peer_plan import verify_design, protocol
    from context_readiness import interval_policy
    w = witness('host'); early, _, sham, _, *_ = receiver_group(w)
    spec = protocol(verify_design(w['plan']))
    for receiver in (early, sham):
        peer = next(r for r in w['ranks']['1']['invocations'] if r['slot'] == receiver['slot'])
        hi = peer['completion']['upper']; peer['completion']['upper'] = peer['drain']['start']
        calibrate_trial(peer); reseal(w); w['verdicts'] = interval_verdicts(w)
        policy = interval_policy(spec, {'witness':w})
        assert not policy['controls_admissible'] and policy['peer_holds']['drain_return'] is None
        peer['completion']['upper'] = hi; calibrate_trial(peer)
    reseal(w); w['verdicts'] = interval_verdicts(w)
    assert interval_policy(spec, {'witness':w})['peer_holds']['drain_return'] is True


def cpu_observed_parent(phase, n, mb, *, rank, step):
    """Collect owner-tagged host and thread CPU intervals for one CPU fixture parent."""
    from queue import Queue
    from time import thread_time_ns
    import gc
    import context_readiness as cr

    columns = cr.schema(phase, n)
    pending = Queue()
    result = {}
    payload = b'cpu-contract-work' * 64
    _, work_inventory = cr.empirical_action_inventory(phase, n)
    lanes = {(invocation, role): lane for invocation, role, lane in work_inventory}

    def owner_invocation(invocation, role):
        action = role.removeprefix('issue.') if role.startswith('issue.') else role
        if action == 'before':
            return 0
        if action == 'after':
            return n - 1
        return invocation

    def budget_owner(invocation, role):
        return dict(rank=rank, step=step, phase=phase, mb=mb,
                    invocation=owner_invocation(invocation, role), role=role)

    def worker():
        restores = []
        for inv in range(n):
            for block in range(1 if phase == 'forward' else 2):
                start = thread_time_ns()
                restored = bytearray(payload)
                assert restored == payload
                restores.append(dict(budget_owner=budget_owner(inv, 'restore'), block=block,
                                     start_ns=start, end_ns=thread_time_ns()))
        device_start = thread_time_ns()
        activities = []
        for _ in range(sum(not role.startswith('issue.') for _, role, *_ in columns)):
            inv, role, lane = pending.get()
            start = thread_time_ns()
            while thread_time_ns() - start < 100_000:
                sha256_bytes(payload).digest()
            activities.append(dict(budget_owner=budget_owner(inv, role), stream=f'cpu-logical-{lane}',
                                   start_ns=start, end_ns=thread_time_ns()))
        device_end = thread_time_ns()
        starts = {(row['budget_owner']['invocation'], row['budget_owner']['role']): row['start_ns']
                  for row in activities}
        for row in restores:
            invocation, block = row['budget_owner']['invocation'], row['block']
            consumer = 'partial.1' if phase == 'forward' else f'correction.{block}'
            row['first_use_ns'] = starts[invocation, consumer]
        result.update(device_ns=[device_start, device_end], activities=activities, restores=restores)

    thread = Thread(target=worker)
    host_actions = []
    # Keep fixture collector garbage collection outside the observed host submission window.
    collecting = gc.isenabled()
    gc.disable()
    host_start = previous = perf_counter_ns()
    for inv, role, *_ in columns:
        if not role.startswith('issue.'):
            continue
        action = role.removeprefix('issue.')
        if not action.startswith('post.') and action != 'join':
            owner = owner_invocation(inv, action)
            pending.put((owner, action, lanes[owner, action]))
        stop = perf_counter_ns()
        host_actions.append(dict(budget_owner=budget_owner(inv, role), start_ns=previous, end_ns=stop))
        previous = stop
    if collecting:
        gc.enable()
    thread.start()
    thread.join()
    return dict(phase=phase, mb=mb, host_ns=[host_start, previous], host_actions=host_actions,
                **result)


@pytest.fixture(scope='module')
def empirical_contract(tmp_path_factory, request):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from types import SimpleNamespace
    import context_readiness as cr
    import target_timing_cases as cases
    from context_operands import rank_binding
    from probe_target_model_constructors import expected_control
    from target_dense_fake_work import comparison_fields
    from test_pp4_simulator_intake import structural_sample

    patch = pytest.MonkeyPatch()
    request.addfinalizer(patch.undo)
    patch.syspath_prepend(str(Path(__file__).parent))
    case = cases.get_case('dense_te_cp2_s4096_pp4_det')
    spec = cr.protocol(case)
    directory = tmp_path_factory.mktemp('empirical')
    files = case.evidence(directory)
    original_evidence = cases.TimingCase.evidence
    patch.setattr(cases.TimingCase, 'evidence',
                  lambda self, *a, **k: files if self.name == case.name else original_evidence(self, *a, **k))
    args = cases.training_arguments(case, None)
    setting = dict(environment='0', torch_deterministic=False, modules=[True] * spec.invocations)
    native = dict(case=case.name, pilot_steps=None, qualified_native_operands=True,
                  configuration_sha256=cr.digest(case.configuration), target_commit='685fb8b', torch='CPU fixture',
                  cpu_contract_fixture=True, attention_setting={k: v for k, v in setting.items() if k != 'modules'},
                  commands=[dict(case=case.name, command=['--timing-mode', 'off', '--audit-work'], training_arguments=args)],
                  ranks=[])
    states = []
    for rank in range(case.world):
        # Independently execute native/replay scalar state evolution; qualification is CPU-only.
        def evolve():
            value = rank
            history = []
            for ordinal in range(case.steps):
                value = (value * 13 + ordinal) % 65521
                history.append(value)
            return history
        native_values, replay_values = evolve(), evolve()
        assert native_values == replay_values
        audit = write(directory / f'audit{rank}.json', dict(rank=rank, native=native_values, replay=replay_values))
        states.append(native_values)
        native['ranks'].append(dict(rank=rank, report=str(audit), report_sha256=cr.digest(audit),
                                    attention_setting=setting, steps=[dict(reductions=1) for _ in native_values]))
    write(files['native_business'], native)
    manifest = dict(case=case.name, pilot_steps=None, native_business_sha256=cr.digest(files['native_business']),
                    protocol=case.context_operands,
                    sources={str(p): cr.digest(p) for p, kind in cr.source_paths(
                        case, cr.TARGET, Path(cr.PYTHON).parents[1] / 'lib/python3.12/site-packages').items() if kind == 'gating'},
                    ranks=[dict(rank=r, group=list(case.stage_ranks(r // case.cp)),
                                audit_sha256=native['ranks'][r]['report_sha256'],
                                steps=[cr.seal([r, i, v]) for i, v in enumerate(states[r])]) for r in range(case.world)])
    reductions = []
    for ordinal in range(case.steps):
        for stage in range(case.pp):
            members = list(case.stage_ranks(stage))
            inputs = [states[r][ordinal] for r in members]
            observed = sum(inputs)
            reconstructed = inputs[0] + inputs[1]
            reductions.append(dict(step=ordinal, members=members, peer_ordinals=[0, 0], op='SUM',
                                   original_inputs_exact=inputs == [states[r][ordinal] for r in members],
                                   completed_outputs_exact=observed == reconstructed))
    qualified = dict(case=case.name, pilot_steps=None, passed=True, execution_completed=True,
                     scope='Synthetic CPU scalar qualification only; no formal timing or RJob evidence',
                     native_directory=str(case.native_directory()), ranks=case.world, steps=case.steps,
                     total_rank_steps=case.world * case.steps, source_sha256={__file__: cr.digest(__file__)},
                     cpu_contract_fixture=True, native_business_sha256=cr.digest(files['native_business']),
                     context_manifest=manifest, reductions=reductions, attention_settings=[setting] * case.world,
                     initial_states=[dict(rank=r, model_optimizer_rng_scheduler_exact=True) for r in range(case.world)])
    write(files['qualification'], qualified)
    qsha = cr.digest(files['qualification'])
    # Synthetic release evidence describes this CPU fixture, never a real platform owner.
    sources = manifest['sources'] | qualified['source_sha256'] | {
        str(files['native_business']): cr.digest(files['native_business'])}
    write(files['qualification_submission'], dict(case=case.name, pilot_steps=None, freeze_released=True,
        owner_exit_code=0, terminal=dict(phase='Succeeded'), qualification_sha256=qsha,
        qualification_report=str(files['qualification']), native_directory=str(case.native_directory()),
        native_business=str(files['native_business']), native_business_sha256=cr.digest(files['native_business']),
        name='empirical-cpu-fixture', source_sha256=sources,
        source_hashes_unchanged=all(cr.digest(path) == checksum for path, checksum in sources.items()),
        source_release_evidence=dict(name='empirical-cpu-fixture', live_phase='Succeeded', owner_exit_code=0,
                                    source_count=len(sources), source_mount_verified=True, image_verified=True)))
    identity, _, _, roots = cr.released(case, qsha)
    identity = cr.empirical_identity(identity)
    environment = dict(device='cpu-contract', topology='CPU byte-copy, four logical PP stage pairs', torch='CPU fixture',
                       te='not executed', backend='1', layout='sbhd', connections='1', blocking_wait='queue',
                       stream_priorities='equal', host_placement='one issuer/worker per parent; collector GC outside host window',
                       threads='1', driver='none')
    policies = [dict(name='declared-independent', status='ASSUMED', policy=cr.ForwardLanes.INDEPENDENT.value,
                     peer_holds=dict(partial_start=False, drain_return=False)),
                dict(name='declared-ordered', status='ASSUMED', policy=cr.ForwardLanes.ORDERED.value,
                     peer_holds=dict(partial_start=False, drain_return=False))]
    method = cr.empirical_declaration(case, identity, roots, 'cpu-contract', environment, policies,
                                     ['sealed-native-off', 'sealed-native-profile'])
    paths = dict(method=write(directory / 'method.json', method), strict=[], local=[])
    multi_paths = dict(method=paths['method'], strict=paths['strict'], local=[])
    method_sha = cr.digest(paths['method'])
    instrument = dict(path=str(Path(__file__).resolve()), sha256=cr.digest(__file__))
    bindings = {}
    for rank in range(case.world):
        binding = rank_binding(case, rank, qualified, str(files['qualification']), qsha, native['ranks'][rank])
        bindings[rank] = binding
        initial, fields = comparison_fields(case)
        exact = all(a == b for a, b in zip(states[rank], json.loads(Path(native['ranks'][rank]['report']).read_bytes())['replay']))
        strict = dict(case=case.name, rank=rank, pilot_steps=None, recorded_state_steps=15, passed=exact,
                      execution_completed=True, source_sha256=binding['sources'],
                      qualification_sha256=qsha, context_manifest_sha256=binding['context_manifest_sha256'],
                      context_attention=binding['context_attention'], arguments=args,
                      resolved_configuration=expected_control(case), attention_setting=setting,
                      pipeline_receives=case.steps * case.pipeline_receives_per_step(rank),
                      comparison=dict(exact=exact, initial_fields_equal=dict.fromkeys(initial, exact),
                                      steps=[dict(ordinal=i, exact=exact, fields_equal=dict.fromkeys(fields, exact)) for i in range(15)]))
        strict_path = write(directory / f'strict{rank}.json', strict)
        paths['strict'].append(strict_path)
        for rep in range(3):
            steps = []
            for ordinal in range(case.steps):
                a = perf_counter_ns()
                restored = bytearray(bytes([states[rank][ordinal] % 256]))
                b = perf_counter_ns()
                assert restored[0] == states[rank][ordinal] % 256
                c = perf_counter_ns()
                parents = [cpu_observed_parent(phase, spec.invocations, mb, rank=rank, step=ordinal)
                           for phase in spec.rounds for mb in range(case.microbatches)]
                steps.append(dict(ordinal=ordinal, inventory=binding['context_steps'][ordinal],
                                  preload_ns=[a, b], validation_ns=[b, c], parents=parents))
            run = f'cpu-empirical-r{rank}-rep{rep}'
            strict_sha = cr.digest(strict_path)
            raw_local = dict(
                format=cr.EMPIRICAL_LOCAL_RAW,
                owner=dict(case=case.name, rank=rank, repetition=rep, run=run,
                           method_sha256=method_sha, strict_sha256=strict_sha,
                           qualification_sha256=method['identity']['qualification_sha256'],
                           manifest_sha256=method['identity']['manifest_sha256']),
                identity=identity, domain='cpu-contract', environment=environment, clocks=method['clocks'],
                run=run, repetition=rep, rank=rank, strict_sha256=strict_sha, input_sha256=roots,
                instrument=instrument, method_sha256=method_sha, steps=steps)
            raw_path = write(directory / f'raw-local{rank}rep{rep}.json', raw_local)
            normalized_path = directory / f'local{rank}rep{rep}.json'
            cr.export_empirical_local(case, raw_path, paths['method'], normalized_path)
            paths['local'].append(normalized_path)
            multi_paths['local'].append(normalized_path)
    # Actual 32 MiB copies in every directed slot. CPU primitive is disclosed separately
    # from the logical batched pair primitive used by the simulator.
    payload = bytes(range(256)) * (spec.elements * 2 // 256)
    destinations = [bytearray(len(payload)) for _ in range(case.world)]
    trials = []
    with ThreadPoolExecutor(max_workers=case.world) as workers:
        for stratum in method['transport_strata']:
            for rep in range(3):
                for ordinal in range(case.steps):
                    barrier = Barrier(case.world) if stratum == 'simultaneous-four-pair' else None
                    def transfer(rank):
                        if barrier:
                            barrier.wait()
                        issue = perf_counter_ns()
                        src, dst = memoryview(payload), memoryview(destinations[rank])
                        posted = perf_counter_ns()
                        start = perf_counter_ns()
                        dst[:] = src
                        stop = perf_counter_ns()
                        wait = perf_counter_ns()
                        completed = destinations[rank] == payload
                        returned = perf_counter_ns()
                        group = spec.members(rank)
                        primitive = 'batch_isend_irecv'
                        owner = dict(run='cpu-empirical-transport', case=case.name, rank=rank,
                                     repetition=rep, ordinal=ordinal, stratum=stratum, group=group,
                                     src=rank, dst=rank ^ 1, bytes=len(payload), primitive=primitive)
                        return dict(owner=owner, group=group, src=rank, dst=rank ^ 1, bytes=len(payload),
                            primitive=primitive, instrument_primitive='cpu-byte-copy', stratum=stratum,
                            repetition=rep, ordinal=ordinal, service_ns=[start, stop], host_issue_ns=[issue, posted],
                            host_wait_ns=[wait, returned], completed=completed, grouped_completion=False)
                    trials.extend(workers.map(transfer, range(case.world)) if barrier else map(transfer, range(case.world)))
    transport_run = 'cpu-empirical-transport'
    raw_transport = dict(
        format=cr.EMPIRICAL_TRANSPORT_RAW, case=case.name, identity=identity, domain='cpu-contract',
        environment=environment, clocks=method['clocks'], run=transport_run, method_sha256=method_sha,
        instrument=instrument,
        owner=dict(format='cpu-transport-owner-v1', case=case.name, run=transport_run,
                   method_sha256=method_sha, rank_inventory=list(range(case.world)),
                   primitive='cpu-byte-copy', accounting=cr.DIRECTED),
        accounting=cr.DIRECTED, operand_use='not-consumed-independent-transport', complete=True, trials=trials)
    raw_transport_path = write(directory / 'raw-transport.json', raw_transport)
    paths['transport'] = directory / 'transport.json'
    cr.export_empirical_transport(case, raw_transport_path, paths['method'], paths['transport'])
    multi_paths['transport'] = paths['transport']
    price = directory / 'price.json'
    cr.freeze(case, paths, price, qualification=qsha, domain='cpu-contract')
    multi_price = directory / 'all-candidates-price.json'
    cr.freeze(case, multi_paths, multi_price, qualification=qsha, domain='cpu-contract')
    # Reuse the real target 1F1B schedule probe; only the independent trace fixture's
    # resolved deterministic case identity changes, not its PP4 command ordering.
    import sys
    with patch.context() as runtime:
        runtime.setattr(sys, 'executable', cr.PYTHON)
        runtime.setenv('PYTHONPATH', os.pathsep.join(p for p in os.environ['PYTHONPATH'].split(os.pathsep)
                       if not p.endswith('/megatron-fidelity-cpu-venv/lib/python3.10/site-packages')))
        _, _, lines, reports = structural_sample.__wrapped__(SimpleNamespace(param=2), tmp_path_factory)
    for path in reports.values():
        row = json.loads(path.read_bytes())
        row.update(case=case.name, arguments=args, resolved_configuration=expected_control(case), attention_setting=setting)
        write(path, row)
    return case, bindings, paths, price, cr, (lines, reports), multi_price


def test_empirical_contract_reopens_all_rank_measured_inputs(empirical_contract):
    from statistics import median
    from collections import defaultdict
    from analyze_target_dense_q6 import read_formal_budget
    from target_timing_cases import CASES
    case, bindings, paths, price, cr, _, multi_price = empirical_contract
    artifact = json.loads(price.read_bytes())
    bound = read_formal_budget(case, price, cr.digest(price), bindings[0]['qualification_sha256'],
                               ['sealed-native-off', 'sealed-native-profile'], price_domain='cpu-contract')
    values = defaultdict(list)
    parents = 0
    for path in paths['local']:
        row = json.loads(path.read_bytes())
        for step in row['steps']:
            for parent in step['parents']:
                parents += 1
                if step['ordinal'] not in range(5, 10):
                    continue
                for _, role, a, b in parent['host_actions']:
                    values[cr.cell_key(*divmod(row['rank'], case.cp), parent['phase'], role)].append((b-a)/1e6)
                for _, role, intervals in parent['device_actions']:
                    values[cr.cell_key(*divmod(row['rank'], case.cp), parent['phase'], role)].append(sum(b-a for a,b in intervals)/1e6)
    assert bound.cells == {k: median(v) for k, v in values.items()}
    assert parents == len(artifact['samples']) == 8 * 3 * 15 * 2 * 4
    assert len(artifact['candidates'][0]['held_comparisons']) == 8 * 3 * 5 * 2 * 4
    assert len(artifact['candidates'][0]['held_cells']) == 8 * 3 * 5 * 2
    assert artifact['candidates'][0]['passed'] and artifact['transferable']
    assert artifact['physical_observations'] == artifact['method']['physical_observations']
    assert artifact['physical_observations']['cross_clock_error_ns'] is None
    assert all(v is None for v in artifact['physical_observations']['peer_holds'].values())
    assert artifact['candidates'][0]['policy']['status'] == 'ASSUMED'
    transport = defaultdict(list)
    raw_transport = json.loads(paths['transport'].read_bytes())
    assert len(raw_transport['trials']) == 8 * 3 * 15 * 2
    for row in raw_transport['trials']:
        if row['stratum'] == 'simultaneous-four-pair' and row['ordinal'] in range(5, 10):
            key = cr.transport_key(row['group'], row['src'], row['dst'], row['bytes'], row['primitive'])
            transport[key].append((row['service_ns'][1] - row['service_ns'][0]) / 1e6)
    assert bound.transport == {k: median(v) for k, v in transport.items()}
    assert {name for name, case in CASES.items() if case.acceptance_contract} == {
        'dense_te_cp1_s4096_pp4_det', 'dense_te_cp2_s4096_pp4_det'}
    print('Empirical CPU contract:', len(bound.cells), 'cells,', parents, 'parents,', len(raw_transport['trials']), 'transport trials')


@pytest.mark.parametrize(('fault', 'message'), [
    ('owner', 'wrong empirical host action source owner'),
    ('host segment', 'missing or duplicate host action'),
    ('mixed clock', 'identity, environment or clock domains'),
])
def test_empirical_local_export_refuses_unowned_or_incomplete_raw_cpu_observations(
        empirical_contract, tmp_path, fault, message):
    case, _, paths, _, cr, _, _ = empirical_contract
    normalized = json.loads(paths['local'][0].read_bytes())
    raw = json.loads(Path(normalized['source']['path']).read_bytes())
    if fault == 'owner':
        owner = raw['steps'][0]['parents'][0]['host_actions'][0]['budget_owner']
        owner['rank'] = (owner['rank'] + 1) % case.world
    elif fault == 'host segment':
        raw['steps'][0]['parents'][0]['host_actions'].pop()
    elif fault == 'mixed clock':
        raw['clocks']['device'] = 'perf_counter_ns'
    raw_path = write(tmp_path / 'invalid-local-source.json', raw)
    with pytest.raises(ValueError, match=message):
        cr.export_empirical_local(case, raw_path, paths['method'], tmp_path / 'invalid-local.json')


@pytest.mark.parametrize(('fault', 'message'), [
    ('owner', 'wrong transport trial source owner'),
    ('missing cell', 'missing required transport acquisition cells'),
    ('failed cell', 'failed required transport acquisition cells'),
    ('duplicate wait', 'duplicate or unordered transport wait charge'),
    ('grouped', 'grouped completion cannot substitute for directed transfer'),
])
def test_empirical_transport_export_refuses_invalid_cpu_acquisition(
        empirical_contract, tmp_path, fault, message):
    case, _, paths, _, cr, _, _ = empirical_contract
    normalized = json.loads(paths['transport'].read_bytes())
    raw = json.loads(Path(normalized['source']['path']).read_bytes())
    if fault == 'owner':
        raw['trials'][0]['owner']['dst'] ^= 1
    elif fault == 'missing cell':
        raw['trials'].pop()
    elif fault == 'failed cell':
        raw['complete'] = False
    elif fault == 'duplicate wait':
        raw['trials'][0]['host_wait_ns'][0] = raw['trials'][0]['service_ns'][0]
    elif fault == 'grouped':
        raw['trials'][0]['grouped_completion'] = True
    raw_path = write(tmp_path / 'invalid-transport-source.json', raw)
    with pytest.raises(ValueError, match=message):
        cr.export_empirical_transport(case, raw_path, paths['method'], tmp_path / 'invalid-transport.json')


@pytest.mark.parametrize('fault', ['local action value', 'transport service value', 'grouped accounting'])
def test_empirical_reader_reopens_raw_source_before_accepting_rebound_normalized_input(
        empirical_contract, tmp_path, fault):
    case, bindings, _, price, cr, _, _ = empirical_contract
    artifact = json.loads(price.read_bytes())
    source_kind = 'transport' if fault != 'local action value' else 'local'
    ref = artifact['inputs'][source_kind][0] if source_kind == 'local' else artifact['inputs'][source_kind]
    normalized = json.loads(Path(ref['path']).read_bytes())
    if fault == 'local action value':
        normalized['steps'][0]['parents'][0]['device_actions'][0][2][0][1] += 1
    elif fault == 'transport service value':
        normalized['trials'][0]['service_ns'][1] += 1
    else:
        normalized['accounting'] = 'grouped-completion'
    changed = write(tmp_path / 'rebound-normalized-input.json', normalized)
    rebound = dict(path=str(changed), sha256=cr.digest(changed))
    if source_kind == 'local':
        artifact['inputs']['local'][0] = rebound
    else:
        artifact['inputs']['transport'] = rebound
    with pytest.raises(ValueError, match='does not reproduce from its raw source'):
        cr.read(case, artifact, bindings[0]['qualification_sha256'], [], 'cpu-contract')


def test_empirical_contract_refuses_failed_clock_certificate(empirical_contract, tmp_path):
    case, bindings, _, price, cr, _, _ = empirical_contract
    artifact = json.loads(price.read_bytes())
    method_ref = artifact['inputs']['method']
    method = json.loads(Path(method_ref['path']).read_bytes())
    method['physical_observations']['failed_clock_certificate'] = {
        'run': '20261203cal02',
        'verdict': 'FAILED',
    }
    changed_method = write(tmp_path / 'method-with-failed-clock-certificate.json', method)
    artifact['inputs']['method'] = dict(path=str(changed_method), sha256=cr.digest(changed_method))

    with pytest.raises(ValueError, match='wrong empirical contract, method'):
        cr.read(case, artifact, bindings[0]['qualification_sha256'], [], 'cpu-contract')


@pytest.mark.parametrize('fault', [
    'v1 relabel', 'v5 relabel', 'contract', 'case', 'domain', 'host action', 'host gap',
    'direction', 'extent', 'pilot', 'foreign qualification', 'source drift', 'raw drift',
    'acceptance lineage', 'acceptance run', 'acceptance digest', 'declared acceptance',
    'duplicate rank', 'missing rank', 'duplicate repetition', 'missing repetition',
    'duplicate ordinal', 'missing ordinal', 'numeric cell', 'host numeric cell', 'transport numeric cell',
    'assumed as measured', 'physical hold', 'cp1',
])
def test_empirical_contract_refuses_relabelled_or_missing_measurements(empirical_contract, tmp_path, fault):
    from analyze_target_dense_q6 import read_formal_budget
    case, bindings, paths, price, cr, _, multi_price = empirical_contract
    artifact = json.loads(price.read_bytes())
    qualification = bindings[0]['qualification_sha256']
    forbidden = []
    expected = 'empirical|contract|relabelled|ordinary|reproduce|missing|duplicate|foreign|changed|acceptance|unknown|pilot|ASSUMED|unmeasured|direction|extent'
    if fault == 'v1 relabel':
        artifact = dict(format=cr.EMPIRICAL_FORMAT, basis=cr.BASIS, case=case.name, domain='cpu-contract')
    elif fault == 'v5 relabel':
        artifact = dict(format=cr.EMPIRICAL_FORMAT, basis='gpu-active', case=case.name, domain='cpu-contract')
    elif fault == 'case':
        artifact['case'] = 'dense_te_cp2'
    elif fault == 'domain':
        artifact['domain'] = 'H800_SXM'
    elif fault == 'foreign qualification':
        qualification = 'e' * 64
    elif fault == 'cp1':
        case = cr.get_case('dense_te_cp1_s4096_pp4_det')
        artifact['case'] = case.name
    elif fault in ('numeric cell', 'host numeric cell'):
        key = next(k for k in artifact['cells'] if ('issue.' in k) == (fault == 'host numeric cell'))
        artifact['cells'][key] += 1
    elif fault == 'transport numeric cell':
        artifact['directed_service_ms'][0][-1] += 1
    elif fault == 'acceptance digest':
        forbidden = [artifact['inputs']['local'][0]['sha256']]
    elif fault in ('missing rank', 'missing repetition'):
        del artifact['inputs']['local'][:3 if fault == 'missing rank' else 1]
    else:
        kind = 'method' if fault in ('contract', 'assumed as measured', 'physical hold') else (
            'transport' if fault in ('direction', 'extent') else 'local')
        original = artifact['inputs'][kind][0] if kind == 'local' else artifact['inputs'][kind]
        row = json.loads(Path(original['path']).read_bytes())
        if fault == 'contract':
            row['contract'] = 'unregistered'
        elif fault == 'assumed as measured':
            row['policies'][0]['status'] = 'QUALIFIED'
        elif fault == 'physical hold':
            row['physical_observations']['peer_holds']['partial_start'] = False
        elif fault == 'host action':
            row['steps'][0]['parents'][0]['host_actions'].pop()
        elif fault == 'host gap':
            row['steps'][0]['parents'][0]['host_actions'][1][2] += 1
        elif fault in ('direction', 'extent'):
            row['trials'][0].pop('dst' if fault == 'direction' else 'bytes')
        elif fault == 'pilot':
            row['pilot_steps'] = 2
        elif fault == 'source drift':
            row['identity']['sources']['context_readiness.py'] = 'e' * 64
        elif fault == 'acceptance lineage':
            row['input_sha256']['native_acceptance'] = 'e' * 64
        elif fault == 'acceptance run':
            forbidden = [row['run']]
        elif fault == 'declared acceptance':
            row['run'] = 'sealed-native-off'
        elif fault == 'duplicate rank':
            row['rank'] = 1
        elif fault == 'duplicate repetition':
            row['repetition'] = 1
        elif fault == 'duplicate ordinal':
            row['steps'][1]['ordinal'] = 0
        elif fault == 'missing ordinal':
            row['steps'].pop()
        elif fault == 'raw drift':
            row['steps'][0]['parents'][0]['device_actions'][0][2][0][1] += 1
        changed = write(tmp_path / 'raw.json', row)
        ref = dict(path=str(changed), sha256=original['sha256'] if fault == 'raw drift' else cr.digest(changed))
        if kind == 'local':
            artifact['inputs'][kind][0] = ref
        else:
            artifact['inputs'][kind] = ref
    with pytest.raises(ValueError, match=expected):
        cr.read(case, artifact, qualification, forbidden, 'cpu-contract')
    # The public dispatcher must refuse before any acceptance values are requested too.
    candidate = write(tmp_path / 'price.json', artifact)
    with pytest.raises(ValueError):
        read_formal_budget(case, candidate, cr.digest(candidate), qualification, forbidden, price_domain='cpu-contract')


def test_empirical_policy_set_is_frozen_before_holdout(empirical_contract, tmp_path):
    case, bindings, paths, price, cr, _, multi_price = empirical_contract
    original = json.loads(multi_price.read_bytes())
    qsha = bindings[0]['qualification_sha256']
    bound = cr.read(case, original, qsha, [], 'cpu-contract')
    assert list(bound.candidates) == [p['name'] for p in original['method']['policies']]
    assert len(original['candidates']) == 2 and all(c['passed'] for c in original['candidates'])
    from src.core.context_attention import ATTENTION_STRATEGIES
    with pytest.raises(ValueError, match='each declared empirical candidate'):
        bound.bind_strategy(ATTENTION_STRATEGIES['p2p'])
    for candidate in original['candidates']:
        policy = candidate['policy']
        selected = bound.for_candidate(policy['name'])
        selected.bind_strategy(ATTENTION_STRATEGIES['p2p'])
        assert candidate['diagnostic_projection_ns'] == [
            [rank, phase, cr.project(rank, phase, cr.protocol(case), selected.cells, policy)]
            for rank in range(case.world) for phase in cr.protocol(case).rounds]
    for change in ('candidate result', 'candidate deletion', 'method policy', 'holdout inventory', 'holdout result'):
        artifact = deepcopy(original)
        if change == 'candidate result':
            artifact['candidates'][0]['passed'] = False
        elif change == 'candidate deletion':
            artifact['candidates'].clear()
        elif change == 'method policy':
            artifact['method']['policies'][0]['policy'] = cr.ForwardLanes.ORDERED.value
        elif change == 'holdout inventory':
            artifact['method']['held_steps'].pop()
        elif change == 'holdout result':
            artifact['candidates'][0]['held_comparisons'].pop()
        with pytest.raises(ValueError, match='does not reproduce'):
            cr.read(case, artifact, qsha, [], 'cpu-contract')
    # A replacement declaration cannot reuse acquisitions bound to the old declaration,
    # even if the caller recalculates the new method's checksum.
    method = deepcopy(original['method'])
    method['policies'].pop()
    changed = write(tmp_path / 'changed-method.json', method)
    refs = deepcopy(original['inputs'])
    refs['method'] = dict(path=str(changed), sha256=cr.digest(changed))
    with pytest.raises(ValueError, match='pre-acquisition method/policy'):
        cr.evaluate(case, refs, qsha, 'cpu-contract')
    # A numerically failing held-out cell is retained, with its original policy and all
    # other cells. Freeze publishes a negative diagnostic rather than dropping the cell.
    normalized = json.loads(Path(original['inputs']['local'][0]['path']).read_bytes())
    raw = json.loads(Path(normalized['source']['path']).read_bytes())
    for parent in raw['steps'][10]['parents']:
        if parent['phase'] == 'forward':
            parent['activities'][-1]['end_ns'] += 100_000_000
            parent['device_ns'][1] += 100_000_000
    changed_source = write(tmp_path / 'losing-observation-source.json', raw)
    changed = tmp_path / 'losing-observation.json'
    cr.export_empirical_local(case, changed_source, original['inputs']['method']['path'], changed)
    refs = deepcopy(original['inputs'])
    refs['local'][0] = dict(path=str(changed), sha256=cr.digest(changed))
    failed, _ = cr.evaluate(case, refs, qsha, 'cpu-contract')
    assert not failed['transferable'] and len(failed['candidates']) == 2
    assert not any(candidate['passed'] for candidate in failed['candidates'])
    assert len(failed['samples']) == len(original['samples'])
    assert failed['method']['policies'] == original['method']['policies']
    assert failed['physical_observations'] == original['physical_observations']
    failed['candidates'][0]['passed'] = True
    failed['transferable'] = True
    with pytest.raises(ValueError, match='does not reproduce'):
        cr.read(case, failed, qsha, [], 'cpu-contract')
