"""CPU contract exercise. No native acceptance samples or GPU timing inputs."""

from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import re
from threading import Event, Thread
from time import perf_counter_ns

import pytest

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


def selected_sample(directory, case, bindings, late):
    """Build a complete released-on *shape* from the existing independent structural trace fixture."""
    from analyze_target_dense_q6 import Inputs, capture_samples, sha256
    from test_context_attention_simulation import native_sample

    directory.mkdir()
    lines, sidecars = native_sample(directory / 'structure')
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
                    raw = raw.replace('cmd_uid=', f'cmd_uid=s{i}_', 1)
                    if late and rank == 1 and name == 'get_batch' and i == 5 and 'batch_id=0,' in raw:
                        raw = raw.replace('duration=0.1,', 'duration=20.1,', 1)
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
