"""Run the elapsed instrument against independently advancing host, compute and copy clocks."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

H = Path(__file__).resolve().parents[2] / 'integration/megatron_fidelity'
sys.path.insert(0, str(H))
import context_attention_landmarks as instrument
import context_operand_runtime as wire
from context_budget_protocol import validate_replay_mode
from context_operands import protocol
import report_attention_landmarks as reader
from target_timing_cases import get_case


class Stream:
    def __init__(self, ordinal):
        self.cuda_stream = ordinal
        self.available = 0
        self.waits = 0

    def wait_event(self, event):
        self.waits += 1
        self.available = max(self.available, event.timestamp)

    def record_event(self, event=None):
        event = event or self.clock.Event()
        event.record(self)
        return event

    def wait_stream(self, stream):
        self.wait_event(stream.record_event())


class Device:
    Stream = Stream

    def __init__(self):
        self.streams = [Stream(i) for i in range(3)]
        for stream in self.streams:
            stream.clock = self
        self.current, self.host, self.complete = self.streams[0], 0, False

    def Event(self, enable_timing=False):
        clock = self

        class Event:
            def record(self, stream=None):
                stream = stream or clock.current
                stream.available = self.timestamp = max(clock.host, stream.available)

            def elapsed_time(self, end):
                assert clock.complete, 'event read before existing completion'
                return end.timestamp - self.timestamp

        return Event()

    def current_stream(self, device=None):
        return self.current

    @contextmanager
    def stream(self, which):
        saved, self.current = self.current, which
        try:
            yield
        finally:
            self.current = saved

    def work(self, duration):
        self.current.available = max(self.current.available, self.host) + duration


# The fixture registers bytecode CALLs exactly like the pinned TE functions. Host, consumer,
# producer and copy have independent clocks; it executes the real ordered_copy/Work code.
from collections import Counter
import inspect
from attention_dispatch_sites import sites, registration
import attention_elapsed_plan as plans


def at(fn, needle):
    lines, start = inspect.getsourcelines(fn)
    (line,) = [start + i for i, text in enumerate(lines) if needle in text]
    return line


def timeline(
    monkeypatch,
    phase='backward',
    *,
    delay=0,
    busy=0,
    copy=0,
    independent=False,
    extra=0,
    handles=2,
    start_shift=0,
    purpose='selective',
    position=None,
):
    case = get_case('dense_te_cp2').operand_window(2)
    spec = protocol(case)
    spec.invocations = 1
    clock = Device()
    spare_waits = []
    consumer_waits = []
    first_work = SimpleNamespace(wait=lambda: consumer_waits.append(clock.host) or True)

    def surplus():
        spare_waits.append(clock.host)
        clock.host += extra
        return True

    dist = SimpleNamespace(
        batch_isend_irecv=lambda i: [first_work] + [SimpleNamespace(wait=surplus)] * (handles - 1)
    )

    def post(i):
        return cp.exchange(lambda: dist.batch_isend_irecv(i), i, 'batch_isend_irecv')

    te = SimpleNamespace(flash_attn_p2p_communicate=post)

    class Pair:
        @staticmethod
        def forward(cp_stream):
            origin = clock.host
            signal = clock.Event()
            clock.work(busy)  # setup
            for i in range(3):
                if i < 2:
                    with clock.stream(clock.streams[i]):
                        if i == 0:
                            works = te.flash_attn_p2p_communicate(i)
                        else:
                            for w in works:
                                w.wait()
                        prepared = i
                        if i == 0:
                            clock.host += delay
                            clock.current.available += start_shift
                        clock.work(0)  # fused dispatch
                    if i == 0:
                        clock.host = max(clock.host, origin + busy + copy + start_shift)
                if i:
                    if i == 2:
                        cp_stream.wait_event(signal)
                    with clock.stream(clock.streams[i - 1]):
                        correction_inputs = i
                        clock.work(0)  # first correction
                        clock.work(0)  # last correction
                    if i == 1:
                        clock.streams[0].record_event(signal)
            clock.current.wait_stream(cp_stream)

        @staticmethod
        def backward():
            clock.work(0)  # setup
            works = []
            for i in range(2):
                for w in works:
                    w.wait()
                works = te.flash_attn_p2p_communicate(i)
                prepared = i
                clock.work(0)  # first fused dispatch
                clock.work(4)  # last dQ
                for w in works:
                    w.wait()
                correction_inputs = i
                clock.work(0)  # first dKV
                clock.work(2)  # last dKV

    te.AttnFuncWithCPAndKVP2P = Pair

    class Cp:
        active = False
        rank = microbatch = ordinal = 0
        preload_release = copy_release = None

        def begin(self, group):
            stream = clock.current
            self.preloaded = self.preload_release(stream) if self.preload_release else stream.record_event()
            self.parent = SimpleNamespace(phase=phase, next_index=0)
            self.active = True

        def end(self):
            self.ordinal += 1
            self.active = False

        def exchange(self, execute, i, primitive):
            ep = next(
                e
                for e in spec.expected(0, self.ordinal, phase, 0)
                if e['round'] == i and e['comm_func'] == 'irecv'
            )
            if i == 0:
                self.parent.next_index += 1
            works = execute()
            with clock.stream(clock.streams[2] if independent else clock.current):
                return wire.ordered_copy(
                    SimpleNamespace(is_cuda=True, device='cuda', copy_=lambda b: clock.work(copy)),
                    SimpleNamespace(record_stream=lambda s: None),
                    works,
                    self.io_range,
                    self.preloaded,
                    ep,
                    native_batch=True, elapsed=True,
                    release=self.copy_release,
                )

    cp = Cp()

    class Capture:
        warmup_steps = 1

        @contextmanager
        def operation(self, name):
            cmd = self.cmd = SimpleNamespace(start_event=None, stop_event=None, _replay_intervals=[])
            if cp.ordinal:
                cmd.start_event = clock.current.record_event()
            yield cmd
            if cp.ordinal:
                cmd.stop_event = clock.current.record_event()

    cap = Capture()
    cap.cmd_type = SimpleNamespace(get_current_cmd=lambda: cap.cmd)

    @contextmanager
    def cmd_io():
        a = clock.current.record_event()
        yield
        cap.cmd._replay_intervals.append((a, clock.current.record_event()))

    def table(fn, pairs, prep=None):
        return sites(
            fn.__code__,
            {at(fn, txt): coords for txt, coords in pairs},
            {'partial': at(fn, prep), 'correction': at(fn, 'correction_inputs = i')} if prep else None,
        )

    points = {
        Pair.forward.__code__: table(
            Pair.forward,
            [
                ('# setup', ('setup', 'only')),
                ('# fused', ('partial', 'only')),
                ('# first correction', ('correction', 'first')),
                ('# last correction', ('correction', 'last')),
                ('record_event(signal)', ('signal', 'correction')),
                ('wait_event(signal)', ('wait', 'correction')),
                ('wait_stream(cp_stream)', ('wait', 'join')),
            ],
            'prepared = i',
        ),
        Pair.backward.__code__: table(
            Pair.backward,
            [
                ('# setup', ('setup', 'only')),
                ('# first fused', ('partial', 'first')),
                ('# last dQ', ('partial', 'last')),
                ('# first dKV', ('correction', 'first')),
                ('# last dKV', ('correction', 'last')),
            ],
            'prepared = i',
        ),
        wire.CopyCompletion.wait.__code__: table(
            wire.CopyCompletion.wait,
            [('work.wait(', ('work', 'underlying')), ('consumer.wait_event', ('wait', 'peer'))],
        ),
        wire.ordered_copy.__code__: table(wire.ordered_copy, [('producer.wait_event', ('wait', 'preload'))]),
    }
    marks = instrument.AttentionLandmarks(cp, cap, clock, dict(purpose=purpose, position=position))
    marks.clock = lambda: round(clock.host * 1e6)
    bare = purpose == 'marker-free'
    cp.io_range = cmd_io if bare else marks.replay_io(cmd_io)
    with monkeypatch.context() as patch:
        patch.setattr(wire.torch, 'cuda', clock)
        with nullcontext() if bare else marks.causal_pair(nullcontext(), te, wire, dist, points):
            for ordinal in range(2):
                clock.complete = False
                cp.begin(None)
                with cap.operation(phase + '_step'):
                    if phase == 'forward':
                        Pair.forward(clock.streams[1])
                    else:
                        with ThreadPoolExecutor(max_workers=1) as worker:
                            worker.submit(Pair.backward).result()
                clock.complete = True
                clock.host = max(clock.host, *(s.available for s in clock.streams))
                cp.end()
    if purpose in ('marker-free','installed'):
        cmd = cap.cmd
        marks.adjusted_ms = cmd.start_event.elapsed_time(cmd.stop_event) - sum(a.elapsed_time(b) for a,b in cmd._replay_intervals)
        marks.consumer_waits = len(consumer_waits)
    if not bare:
        assert marks.high_water[0] >= marks.high_water[1]
    assert len(spare_waits) == len(spec.rounds[phase]) * (handles - 1) * 2
    assert sum(s.waits for s in clock.streams) == 2 * (4 if phase == 'forward' else 5)
    if purpose in ('marker-free','installed'):
        return marks
    p = json.loads(json.dumps(marks.steps[0]['parents'][0]))
    rows = reader.decoded(p)
    if phase == 'backward' and purpose == 'selective':
        assert rows[0]['tid'] != rows[1]['tid']
    cmd = rows[-1]['offset_ms'] - sum(b - a for a, b in p['command_io'])
    ledger = {}
    for role in ('setup', 'partial.0', 'partial.1', 'correction.0', 'correction.1'):
        ledger[1, phase, 0, 0, role] = [dict(stream=0, correlation_id=7)]
    return p, spec, cmd, ledger, marks


def price(monkeypatch, phase='backward', **kw):
    p, s, ms, ledger, _ = timeline(monkeypatch, phase, **kw)
    return reader.conserve(p, s, 0, 1, ms, ledger, plans.rules() | {'maximum_dispatch_bracket_ms': 10})


def test_idle_busy_and_separate_device_start(monkeypatch):
    def measure(**kw):
        t = price(monkeypatch, 'forward', **kw)
        assert not t['refusals'] and t['remainder_ms'] == 0
        d = next(r for r in t['dispatches'] if r['role'] == 'partial.0')
        return (
            t['post_to_partial_issue_ns'][0] / 1e6,
            d['first_start_ms'][0],
            next(r['elapsed_ms'] for r in t['roles'] if r['role'] == 'partial.0'),
        )

    assert measure() == (0, 0, 0)
    assert measure(delay=3) == (3, 3, 3)
    assert measure(busy=5, delay=3) == (3, 5, 0)
    assert measure(copy=1, delay=3) == (3, 3, 2)
    assert measure(start_shift=3) == (0, 3, 3)


@pytest.mark.parametrize('phase', ['forward', 'backward'])
def test_surplus_fake_drain_and_copy(monkeypatch, phase):
    one = price(monkeypatch, phase, handles=1)
    two = price(monkeypatch, phase, handles=2, extra=0.250)
    assert one['roles'] == two['roles'] and one['roles'] and two['remainder_ms'] == 0
    assert two['replay_validation_ms'] == 0.250
    local = lambda t: next(
        d['post_to_issue_without_restoration_ns'] for d in t['dispatches'] if d['role'] == 'partial.0'
    )
    assert local(one) == local(two)
    assert len(one['waits']) == len(two['waits']) == (1 if phase == 'forward' else 3)


def test_elapsed_pair_has_no_surplus_wait_cmd_delta(monkeypatch):
    results = [timeline(monkeypatch,'forward',extra=0.250,purpose=p) for p in ('marker-free','installed')]
    assert [m.consumer_waits for m in results] == [2,2]  # one real wait in each of two steps
    assert results[0].adjusted_ms == results[1].adjusted_ms
    assert results[0].adjusted_ms - timeline(monkeypatch,'forward',extra=0,purpose='marker-free').adjusted_ms == 0.250


def test_delayed_peer_changes_exposure_only(monkeypatch):
    early = price(monkeypatch, copy=1, independent=True)
    late = price(monkeypatch, copy=9, independent=True)
    first = lambda t: next(r['first_start_ms'] for r in t['dispatches'] if r['role'] == 'correction.0')
    assert first(early) == [4, 4] and first(late) == [9, 9]
    assert early['roles'] == late['roles'] and early['roles'] and early['exposed_wait_ms'] == 0
    assert late['exposed_wait_ms'] == 8 and late['replay_io_ms'] == late['remainder_ms'] == 0
    assert late['waits'][1]['resumed_ms'] == late['waits'][1]['local_ms']
    assert [w['occurrence'] for w in late['waits']] == [0, 1, 0]


def test_posting_stream_copy_and_bracket_veto(monkeypatch):
    p, s, ms, l, _ = timeline(monkeypatch, copy=3)
    t = reader.conserve(p, s, 0, 1, ms, l, plans.rules() | {'maximum_dispatch_bracket_ms': 10})
    assert t['replay_io_ms'] == 6 and t['exposed_wait_ms'] == 0 and t['remainder_ms'] == 0
    assert sum(r['elapsed_ms'] for r in t['roles']) == 12
    t = reader.conserve(p, s, 0, 1, ms, l, plans.rules())
    assert t['roles'] is None and any('too wide' in e for e in t['refusals'])


def test_release_inside_device_start_is_refused(monkeypatch):
    p, s, ms, ledger, _ = timeline(monkeypatch, copy=0.010, independent=True)
    # The host submit time is unchanged. The device witness now spans the release.
    for row in p['rows']:
        if row[2] == 0 and row[0] in ('partial.first.return', 'partial.last.issue'):
            row[6] = 0.020
    t = reader.conserve(p, s, 0, 1, ms, ledger, plans.rules() | {'maximum_dispatch_bracket_ms': 10})
    assert t['roles'] is None and any('straddled' in x for x in t['refusals'])


def test_release_during_underlying_work_is_not_a_role_price(monkeypatch):
    p, spec, ms, ledger, _ = timeline(monkeypatch, copy=9, independent=True)
    wait = next(row for row in p['rows'] if row[0] == 'peer.issue')
    wait[6] = 9  # The pre-Work frontier was 4; the underlying call now spans release.
    t = reader.conserve(p, spec, 0, 1, ms, ledger, plans.rules() | {'maximum_dispatch_bracket_ms': 10})
    assert t['roles'] is None and any('underlying Work' in why for why in t['refusals'])


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'reversed', 'exchange', 'ledger'])
def test_landmark_refusal(monkeypatch, fault):
    p, s, ms, l, _ = timeline(monkeypatch)
    i = next(i for i, r in enumerate(p['rows']) if r[0] == 'partial.prepare')
    if fault == 'missing':
        p['rows'].pop(i)
    if fault == 'duplicate':
        p['rows'].insert(i, p['rows'][i])
    if fault == 'reversed':
        p['rows'][i : i + 2] = p['rows'][i : i + 2][::-1]
    if fault == 'exchange':
        p['exchanges'][0][2]['invocation'] += 1
    if fault == 'ledger':
        l.clear()
    with pytest.raises(ValueError):
        reader.conserve(p, s, 0, 1, ms, l, plans.rules())


@pytest.mark.parametrize('key', ['run', 'rank', 'case', 'manifest', 'qualification_sha256'])
def test_foreign_sidecar(tmp_path, key):
    ident = dict(
        run='a',
        rank=0,
        case='dense_te_cp2',
        manifest='m',
        qualification_sha256='q',
        purpose='selective',
        protocol=instrument.PROTOCOL,
    )
    path = tmp_path / 'side'
    path.write_text(json.dumps(dict(identity=ident | {key: 'other'})))
    with pytest.raises(ValueError, match='another ' + key):
        reader.read_sidecar(
            path, dict(attention_replay=ident, landmarks_sha256=sha256(path.read_bytes()).hexdigest())
        )


def test_report_only_admission():
    from target_dense_timing_matrix import validate_capture

    case = get_case('dense_te_cp2')
    pilot = case.operand_window(2)
    for purpose in plans.PURPOSES:
        validate_replay_mode(case, 'on', 5, False, purpose)
        validate_replay_mode(pilot, 'on', 1, False, purpose)
        with pytest.raises(ValueError, match='report-only attention replay'):
            validate_capture(dict(attention_replay={'purpose': purpose}), {}, [])
        for mode in (None, 'off', 'nvtx', 'on_nvtx'):
            with pytest.raises(ValueError):
                validate_replay_mode(pilot, mode, 1, False, purpose)
        for window, warmup in ((case.operand_window(3), 2), (pilot, 0)):
            with pytest.raises(ValueError):
                validate_replay_mode(window, 'on', warmup, False, purpose)
    with pytest.raises(ValueError):
        validate_replay_mode(pilot, 'on', 1, False)
    with pytest.raises(ValueError):
        validate_replay_mode(pilot, 'on', 1, False, 'landmarks')


def pilot_timelines(slots):
    """Generate the mock producer's instrumented dispatch on the target bytecode version."""
    result = []
    with pytest.MonkeyPatch.context() as mp:
        for phase, purpose, position in slots:
            args = dict(delay=3 if phase == 'forward' else 0)
            if purpose == 'marker-free':
                data = timeline(mp, phase, **args)[2]
            else:
                run = timeline(mp, phase, purpose=purpose, position=position, **args)
                obs = run if purpose == 'installed' else run[-1]
                data = obs.steps[0], obs.high_water
            result.append(data)
    return result


def test_complete_pilot_reader(tmp_path, monkeypatch):
    """From written sidecars and business files through the public three-way verdict."""
    from probe_target_model_constructors import expected_control
    import copy

    # This one-microbatch timeline has no schedule gaps or bookkeeping exclusions.
    case = replace(get_case('dense_te_cp2'), microbatches=1, diagnostic_bookkeeping=None)
    pilot = case.operand_window(2)
    spec = protocol(pilot)
    spec.invocations = 1
    gate = plans.rules().copy()
    gate['maximum_dispatch_bracket_ms'] = 10
    source = tmp_path / 'source'
    source.write_text('wire')
    checksum = sha256(source.read_bytes()).hexdigest()
    cert = tmp_path / 'qualification'
    manifest = dict(sources={str(source): checksum})
    cert.write_text(
        json.dumps(
            dict(context_manifest=manifest, case=case.name, pilot_steps=2, passed=True, execution_completed=True)
        )
    )
    sha = sha256(cert.read_bytes()).hexdigest()
    owner = tmp_path / 'release'
    owner.write_text(
        json.dumps(
            dict(
                case=case.name,
                pilot_steps=2,
                freeze_released=True,
                owner_exit_code=0,
                terminal={'phase': 'Succeeded'},
                qualification_sha256=sha,
            )
        )
    )
    evidence = type(case).evidence
    monkeypatch.setattr(
        type(case), 'evidence', lambda self: dict(evidence(self), qualification=cert, qualification_submission=owner)
    )
    monkeypatch.setattr(reader, 'source_policies', lambda *args: {source: 'gating'})
    for module in (plans, reader):
        monkeypatch.setattr(module, 'rules', lambda: gate)
        monkeypatch.setattr(module, 'get_case', lambda name: case)
    monkeypatch.setattr(reader, 'protocol', lambda _: spec)
    monkeypatch.setattr(plans, 'protocol', lambda _: spec)
    monkeypatch.setattr(plans, 'TASK', tmp_path)
    gate['pilot_ledgers'] = {}
    for rank in gate['pilot_ranks']:
        path = tmp_path / f'rank{rank}.jsonl'
        with path.open('x') as f:
            stamp = 0
            for phase in spec.rounds:
                signatures = gate['activities'][str(rank % case.cp)][phase]
                order = signatures if phase == 'forward' else ('setup', 'partial.0', 'correction.0', 'partial.1', 'correction.1')
                for role in order:
                    activities = signatures[role]
                    for activity in activities:
                        stamp += 4
                        print(
                            json.dumps(
                                dict(
                                    activity_id=stamp, launch_tid=1, correlation_id=stamp,
                                    activity=activity,
                                    launch_ns=stamp,
                                    start_ns=stamp + 1,
                                    end_ns=stamp + 2,
                                    stream=int(phase == 'forward' and role.endswith('.1')),
                                    budget_owner=dict(
                                        rank=rank, step=1, phase=phase, mb=0, invocation=0, role=role,
                                        cmd_uid=f"cmd-{int(phase == 'backward'):012x}"
                                    ),
                                )
                            ),
                            file=f,
                        )
        gate['pilot_ledgers'][str(rank)] = [path.name, sha256(path.read_bytes()).hexdigest()]
    plan = plans.create_plan('pilot')
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan))
    _, digest = plans.read_plan(path)
    slots = list(dict.fromkeys((phase, slot['purpose'], slot['position'])
                               for slot in plan['launches'] for phase in spec.rounds))
    if sys.version_info[:2] == (3, 10):
        # StepMind reads the same 3.12 producer format. Its bytecode cannot host the dispatch probes.
        import subprocess
        from target_dense_timing_matrix import PYTHON
        script = ("import json, sys; from runpy import run_path; "
                  "f = run_path(sys.argv[1])['pilot_timelines']; print(json.dumps(f(json.load(sys.stdin))))")
        observed = json.loads(subprocess.check_output([PYTHON, '-B', '-c', script, __file__],
                                                       input=json.dumps(slots), text=True))
    else:
        observed = pilot_timelines(slots)
    template = dict(zip(slots, observed, strict=True))
    marks = {phase: value for (phase, purpose, _), value in template.items() if purpose == 'marker-free'}
    receipts = []
    for ix, slot in enumerate(plan['launches']):
        rank = slot['rank']
        purpose = slot['purpose']
        pos = slot['position']
        folder = tmp_path / f'rank{rank}' / slot['slot']
        folder.mkdir(parents=True)
        identity = dict(
            **slot,
            case=case.name,
            pilot_steps=2,
            stage=rank // case.cp,
            cp_position=rank % case.cp,
            protocol=plans.PROTOCOL,
            report_only=True,
            run=slot['slot'],
            plan_sha256=digest,
            manifest=reader.seal(manifest),
            qualification_sha256=sha,
            hardware=dict(uuid='fixture', name=gate['hardware'], capability=[9, 0]),
            runtime=dict(
                driver='fixture',
                cuda='fixture',
                torch='fixture',
                python='fixture',
                transformer_engine=gate['transformer_engine'],
            ),
            CUDA_DEVICE_MAX_CONNECTIONS=gate['connections'],
            placement=dict(
                host='cpu', boot='boot', affinity=[0], omp=gate['cpu_threads'], mkl=gate['cpu_threads']
            ),
            sources={str(source): dict(policy='gating', sha256=checksum)},
        )
        parents = []
        commands = []
        pool = [0, 0]
        for phase in spec.rounds:
            commands.append(
                dict(
                    name=phase + '_step',
                    duration_ms=marks[phase],
                    timing_basis='inclusive_of_exchanges_and_waits',
                    trace=(f'rank:{rank}:{phase}_step(stage_id={rank // case.cp},batch_id=0,mg_state=steady,'
                           f'duration={marks[phase]},timing_basis=inclusive_of_exchanges_and_waits)'),
                )
            )
            if purpose == 'marker-free':
                continue
            step, high = template[phase, purpose, pos]
            pool = [x + y for x, y in zip(pool, high)]
            for parent in copy.deepcopy(step['parents']):
                eps = [e for e in spec.expected(rank, 1, phase, 0) if e['comm_func'] == 'irecv']
                parent['exchanges'] = [[0, e['round'], e, 1] for e in eps]
                parents.append(parent)
        b = dict(
            case=case.name,
            rank=rank,
            pilot_steps=2,
            passed=True,
            execution_completed=True,
            recorded_steps=2,
            warmup_steps=1,
            timing_mode='on',
            qualification_sha256=sha,
            attention_replay=identity,
            arguments=plan['arguments'],
            resolved_configuration=expected_control(pilot),
            context_attention=dict(cp_comm_type='p2p', num_query_groups=spec.heads, kv_channels=spec.channels),
            native_nan_check=True,
            restored_nan_check=True,
            launch_start_ns=2 * ix,
            launch_stop_ns=2 * ix + 1,
            samples=[dict(ordinal=0, measured=False), dict(ordinal=1, measured=True, commands=commands)],
        )
        if purpose != 'marker-free':
            # Exercise the actual exclusive writer and digest, not a reader-only surrogate.
            writer = instrument.AttentionLandmarks(None, None, None, identity)
            writer.steps = [
                dict(
                    step=1,
                    parents=parents,
                    outside_io=[],
                    **{k: step[k] for k in ('preload_source', 'preload_ns') if k in step},
                )
            ]
            writer.high_water = pool
            b['landmarks_sha256'] = writer.write(folder / 'attention-landmarks.json')
        rank_trace = folder / f'rank{rank}.txt'
        rank_trace.write_text('\n'.join(c['trace'] for c in commands) + '\n')
        b['trace_sha256'] = sha256(rank_trace.read_bytes()).hexdigest()
        receipt = folder / 'business.json'
        receipt.write_text(json.dumps(b))
        receipts.append((slot, receipt))
    result = lambda: reader.verdict(path, tmp_path)
    yes = result()
    assert yes['verdict'] == 'admitted', yes['reasons'][:2]
    assert not yes['freeze']
    assert (
        len(yes['pairs']) == 20
        and len(yes['runs']) == 58
        and yes['placement']
        and all(row[-1] == 0 for row in yes['placement'])
    )

    # Shift the host origin of one sparse join by 100 us; control CMD durations
    # and simultaneous dispatches stay identical. Rebind both files as the writer does.
    receipt = next(f for slot, f in receipts if slot['rank'] == 0 and slot['position'] == 'join')
    side = receipt.with_name('attention-landmarks.json')
    original = side.read_bytes()
    business = receipt.read_bytes()
    sparse = json.loads(original)
    sparse['steps'][0]['parents'][0]['rows'][0][5] -= 100_000
    side.write_text(json.dumps(sparse))
    proof = json.loads(business)
    proof['landmarks_sha256'] = sha256(side.read_bytes()).hexdigest()
    receipt.write_text(json.dumps(proof))
    shifted = result()
    assert shifted['verdict'] == 'refused' and max(row[-1] for row in shifted['placement']) == pytest.approx(0.1)
    assert all(p['roles'] is None for run in shifted['runs'] for p in run.get('parents', []))
    side.write_bytes(original)
    receipt.write_bytes(business)

    def change(file, mutate, expected, reason=None):
        old = file.read_bytes()
        obj = json.loads(old)
        mutate(obj)
        file.write_text(json.dumps(obj))
        actual = result()
        file.write_bytes(old)
        assert actual['verdict'] == expected, actual['reasons'][:4]
        if reason:
            assert any(reason in r for r in actual['reasons']), actual['reasons']

    # Publish a noisy but internally consistent marker-free control. The other control stays at 3 ms.
    slot, noisy = receipts[0]
    assert slot['purpose'] == 'marker-free'
    trace = noisy.with_name(f"rank{slot['rank']}.txt")
    passing, passing_trace = noisy.read_bytes(), trace.read_bytes()
    business = json.loads(passing)
    cmd = business['samples'][1]['commands'][0]
    assert cmd['duration_ms'] == 3.
    def elapsed(cmd, value):
        cmd['trace'] = cmd['trace'].replace(f"duration={cmd['duration_ms']},", f'duration={value},')
        cmd['duration_ms'] = value
    elapsed(cmd, 6.)
    trace.write_text('\n'.join(c['trace'] for c in business['samples'][1]['commands']) + '\n')
    business['trace_sha256'] = sha256(trace.read_bytes()).hexdigest()
    noisy.write_text(json.dumps(business))
    assert result()['verdict'] == 'inconclusive'
    for mutate, reason in (
        (lambda c: c.update(duration_ms=3.), 'duration'),
        (lambda c: c.update(timing_basis='exclusive'), 'timing basis'),
        (lambda c: c.update(trace=c['trace'].replace('inclusive_of_exchanges_and_waits', 'exclusive')), 'timing basis'),
        (lambda c: elapsed(c, 3.), 'rank trace'),
    ):
        change(noisy, lambda b: mutate(b['samples'][1]['commands'][0]), 'refused', reason)
    for invalid in (0., -1., float('nan'), float('inf')):
        change(noisy, lambda b: elapsed(b['samples'][1]['commands'][0], invalid), 'refused', 'duration')
    change(noisy, lambda b: b.pop('trace_sha256'), 'refused', 'digest')
    assert sha256(trace.read_bytes()).hexdigest() == business['trace_sha256']
    trace.write_bytes(passing_trace)
    noisy.write_bytes(passing)
    ctrl = next(f for s, f in receipts if s['rank'] == 3 and s['pair'] == 6 and s['purpose'] == 'marker-free')
    change(ctrl, lambda b: b['samples'][1]['commands'][1].update(duration_ms=10), 'refused', 'duration')
    change(ctrl, lambda b: b.update(qualification_sha256='other'), 'refused', 'qualification')
    change(ctrl, lambda b: b['resolved_configuration'].update(cp=1), 'refused', 'configuration')
    change(ctrl, lambda b: b['attention_replay'].update(run='f' * 32), 'refused', 'identity')
    change(ctrl, lambda b: b['attention_replay']['hardware'].update(uuid='other'), 'refused', 'differs')
    change(ctrl, lambda b: b.update(launch_start_ns=0), 'refused', 'order')
    def wrong_batch(b):
        command = b['samples'][1]['commands'][0]
        command['trace'] = command['trace'].replace('batch_id=0,', 'batch_id=2,')

    change(ctrl, wrong_batch, 'refused', 'microbatch')
    change(ctrl, lambda b: b['samples'][1]['commands'].pop(), 'refused', 'missing command')
    change(path, lambda p: p['launches'].reverse(), 'refused', 'order')
    raw = path.read_bytes()
    path.write_bytes(raw + b'\n')
    assert 'changed plan' in result()['reasons'][0]
    path.write_bytes(raw)
    raw = ctrl.read_bytes()
    ctrl.unlink()
    assert result()['verdict'] == 'refused'
    ctrl.write_bytes(raw)


def test_full_window_final_pair_is_not_pooled_away():
    case = get_case('dense_te_cp2')
    window = reader.measured_window(case)
    plan = dict(
        phases=['forward', 'backward'], measured=list(window), microbatches=case.microbatches, gate=plans.rules()
    )
    for rank in range(case.world):
        cells = {(s, p, m): 100.0 for p in plan['phases'] for s in window for m in range(case.microbatches)}
        modified = cells.copy()
        modified[window[-1], 'backward', case.microbatches - 1] = 106.0
        out = reader.paired_cells(plan, rank, 0, 'selective', modified, cells)
        assert len(out['cells']) == 80
        assert [g['passed'] for g in out['strata']] == [True, False]
        assert out['strata'][-1]['median_absolute_relative'] == 0
        for i, key in enumerate(cells):
            modified[key] = 100 + (-1) ** i * 3
        out = reader.paired_cells(plan, rank, 0, 'selective', modified, cells)
        assert all(g['median_absolute_relative'] == 0.03 and not g['passed'] for g in out['strata'])
