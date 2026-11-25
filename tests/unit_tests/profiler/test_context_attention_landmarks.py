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


def attention_module(clock, dist, cfg):
    """Exercise the actual scoped line probes at the three BF16 passes through the loops."""
    te = ModuleType('fixture_te'); te.__file__ = __file__
    te.__dict__.update(cuda=clock, dist=dist, cfg=cfg)
    # Keep each first-use statement at its pinned TE site, in the real stream context.
    lines = [''] * 3050
    def at(line, source):
        text = source.strip('\n').splitlines()
        lines[line-1:line-1+len(text)] = text
    at(1, '''
def flash_attn_p2p_communicate(i):
    return cp.exchange(lambda: dist.batch_isend_irecv(i), i, 'batch_isend_irecv')
class AttnFuncWithCPAndKVP2P:
    @staticmethod
    def forward():
        origin = cuda.host
        flash_attn_streams = cuda.streams[:2]
        corrected = cuda.Event()
        for i in range(3):
            if i < 2:
                with cuda.stream(flash_attn_streams[i]):
                    if i == 0:
                        works = flash_attn_p2p_communicate(i)
                    else:
                        for w in works: w.wait()
''')
    at(1945, '''
                    cuda.work(cfg.busy if i == 0 else 0)
                    if i == 0: cuda.host += cfg.delay
                if i == 0: cuda.host = max(cuda.host, origin + cfg.gap)
            if i:
                if i == 2: flash_attn_streams[1].wait_event(corrected)
                with cuda.stream(flash_attn_streams[i-1]):
                    cuda.work(0)
                if i == 1: flash_attn_streams[0].record_event(corrected)
        cuda.current_stream().wait_stream(flash_attn_streams[1])
    @staticmethod
    def backward():
        works = []
''')
    at(2694, '''
        for i in range(2):
            for w in works: w.wait()
''')
    at(2699, '            works = flash_attn_p2p_communicate(i)')
    at(2731, '            pass')
    at(2733, '''
            cuda.work(4)
            for w in works: w.wait()
''')
    at(2957, '            pass')
    at(3036, '            cuda.work(2)')
    at(3048, '        return None')
    exec(compile('\n'.join(lines), '<CP fixture>', 'exec'), te.__dict__)
    return te


def timeline(monkeypatch, phase='backward', *, delay=0, busy=0, copy=1, independent=False, handles=2, ledger=False):
    case = get_case('dense_te_cp2').operand_window(2)
    spec = protocol(case); spec.invocations = 1
    clock = Device(); cfg = SimpleNamespace(delay=delay, busy=busy, gap=busy+copy)
    work = SimpleNamespace(wait=lambda: None)
    dist = SimpleNamespace(batch_isend_irecv=lambda i: [work]*handles)
    te = attention_module(clock, dist, cfg)
    class Operands:
        active = False
        rank = microbatch = ordinal = 0
        def begin(self, group):
            self.preloaded = clock.current_stream().record_event()
            self.active = True
            self.parent = SimpleNamespace(phase=phase, next_index=0)

        def end(self):
            self.ordinal += 1
            self.active = False

        def exchange(self, execute, block, primitive):
            if block == 0:
                self.parent.next_index += 1
            ep = next(e for e in spec.expected(0,self.ordinal,phase,0) if e['round']==block and e['comm_func']=='irecv')
            dest = SimpleNamespace(device='cuda', is_cuda=True, copy_=lambda _: clock.work(copy))
            block_tensor = SimpleNamespace(record_stream=lambda s: None)
            works = execute()
            with clock.stream(clock.streams[2] if independent else clock.current_stream()):
                return wire.ordered_copy(dest, block_tensor, works, self.io_range, self.preloaded, ep)
    cp = te.cp = Operands()
    class Capture:
        warmup_steps = 1
        @contextmanager
        def operation(self, name):
            self.active_command = cmd = SimpleNamespace(name_cmd=name, start_event=None, stop_event=None, _replay_intervals=[])
            if cp.ordinal:
                cmd.start_event = clock.current_stream().record_event()
            yield cmd
            if cp.ordinal:
                cmd.stop_event = clock.current_stream().record_event()
    cap = Capture()
    cap.cmd_type = SimpleNamespace(get_current_cmd=lambda: cap.active_command)
    with monkeypatch.context() as patch:
        patch.setattr(wire.torch, 'cuda', clock)
        patch.setattr(instrument, 'TE_SOURCE', sha256(Path(__file__).read_bytes()).hexdigest())
        marks = instrument.AttentionLandmarks(cp, cap, clock, {})
        @contextmanager
        def cmd_io():
            a = clock.current_stream().record_event()
            yield
            b = clock.current_stream().record_event()
            cap.active_command._replay_intervals.append((a,b))
        cp.io_range = marks.replay_io(cmd_io)
        with marks.causal_pair(nullcontext(), te, wire, dist):
            for step in range(2):
                clock.complete = False
                cp.begin(None)
                with cap.operation(phase + '_step'):
                    fn = getattr(te.AttnFuncWithCPAndKVP2P, phase)
                    if phase == 'backward':
                        with ThreadPoolExecutor(max_workers=1) as autograd:
                            autograd.submit(fn).result()
                    else:
                        fn()
                clock.complete = True
                clock.host = max(clock.host, *(s.available for s in clock.streams))
                cp.end()
                if step == 0:
                    warmed = len(marks.pool)
            assert warmed == len(marks.pool)
    parent, = marks.steps[0]['parents']
    expected_waits = 1 + handles + 2 if phase == 'forward' else 2 + 3*handles
    assert sum(stream.waits for stream in clock.streams) == 2*expected_waits
    if phase == 'backward':
        assert parent['events'][1]['tid'] != parent['events'][0]['tid']
    ms = parent['events'][-1]['offset_ms'] - sum(b-a for a,b in parent['command_io'])
    if ledger:
        marks.cp.spec = spec
        marks.capture.samples = [{}, dict(commands=[dict(name=phase+'_step',duration_ms=ms)])]
        return marks
    return parent, spec, ms


def test_host_delay_and_backlog(monkeypatch):
    # Backlog persists through dispatch but is finished before lane 1 is issued.
    def end(busy, delay):
        p, spec, ms = timeline(monkeypatch,'forward',busy=busy,delay=delay)
        total = reader.conserve(p,spec,0,1,ms)
        return next(r['elapsed_ms'] for r in total['roles'] if r['role']=='partial.0')
    assert end(0,3)-end(0,0)==2  # one ms of same-stream copy initially hides issue
    assert end(5,3)==end(5,0)


def test_idle_host_delay_moves_landmark(monkeypatch):
    for delay in (0,3):
        p, spec, ms = timeline(monkeypatch,'forward',delay=delay,copy=0)
        totals = reader.conserve(p,spec,0,1,ms)
        partial = next(r for r in totals['roles'] if r['role']=='partial.0')
        assert totals['remainder_ms']==0 and partial['elapsed_ms']==delay


def test_delayed_peer_changes_exposure_only(monkeypatch):
    def result(copy):
        p,s,ms = timeline(monkeypatch,copy=copy,independent=True)
        t = reader.conserve(p,s,0,1,ms)
        first = next(r['offset_ms'] for r in p['events'] if r['boundary']=='correction.use')
        return first,t
    early,a = result(1); late,b = result(9)
    assert early==4 and late==9
    assert a['roles']==b['roles'] and a['replay_io_ms']==b['replay_io_ms']==0
    assert a['exposed_wait_ms']==0 and b['exposed_wait_ms']==8 and b['remainder_ms']==0
    assert sum(w['exposed_ms'] > 0 for w in b['waits']) == 2  # one per exchange, despite repeated Works/waits


def test_posting_stream_copy_and_empty_roles(monkeypatch):
    p,s,ms = timeline(monkeypatch,copy=3)
    t = reader.conserve(p,s,0,1,ms)
    assert t['replay_io_ms']==6 and t['exposed_wait_ms']==0 and t['serial_local_ms']==12
    assert t['remainder_ms']==0 and len(t['waits'])==8


@pytest.mark.parametrize(('fault','reason'), [('missing','missing boundary'), ('duplicate','duplicate'),
    ('reversed','out-of-order boundary'), ('exchange','differs from qualified exchange')])
def test_landmark_refusal(monkeypatch, fault, reason):
    p,s,ms = timeline(monkeypatch)
    i = next(i for i,r in enumerate(p['events']) if r['boundary']=='partial.use')
    if fault=='missing': p['events'].pop(i)
    if fault=='duplicate': p['events'].insert(i, p['events'][i].copy())
    if fault=='reversed': p['events'][i],p['events'][i+1] = p['events'][i+1],p['events'][i]
    if fault=='exchange': next(r['exchange'] for r in p['events'] if 'exchange' in r)['invocation'] += 1
    with pytest.raises(ValueError, match=reason): reader.conserve(p,s,0,1,ms)


@pytest.mark.parametrize('key', ['run','rank','case','manifest','qualification_sha256'])
def test_foreign_sidecar(tmp_path, key):
    identity = dict(run='a', rank=0, case='dense_te_cp2', manifest='m', qualification_sha256='q',
                    purpose='landmarks', protocol=instrument.PROTOCOL)
    path = tmp_path/'side.json'; path.write_text(json.dumps(dict(identity=identity | {key:'foreign'})))
    report = dict(attention_replay=identity, landmarks_sha256=sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match='another '+key): reader.read_sidecar(path,report)


def test_report_only_admission():
    from target_dense_timing_matrix import validate_capture
    with pytest.raises(ValueError, match='report-only attention replay'):
        validate_capture(dict(attention_replay={}, pilot_steps=None), {}, [])
    case = get_case('dense_te_cp2'); pilot = case.operand_window(2)
    for purpose in ('landmarks','marker-free'):
        validate_replay_mode(pilot,'on',1,False,purpose)
        for mode in (None,'off','nvtx','on_nvtx'):
            with pytest.raises(ValueError): validate_replay_mode(pilot,mode,1,False,purpose)
        for window,warmup in ((case.operand_window(3),2), (pilot,0)):
            with pytest.raises(ValueError): validate_replay_mode(window,'on',warmup,False,purpose)
    validate_replay_mode(case,'on',5,False,'landmarks')
    with pytest.raises(ValueError): validate_replay_mode(case,'on',5,False,'marker-free')
    with pytest.raises(ValueError): validate_replay_mode(pilot,'on',1,False)


def test_read_both_reports(tmp_path, monkeypatch, capsys):
    case = replace(get_case('dense_te_cp2'), microbatches=1)
    pilot = case.operand_window(2)
    marked = timeline(monkeypatch, 'forward', delay=4, ledger=True)
    backward = timeline(monkeypatch, 'backward', independent=True, copy=9, ledger=True)
    marked.steps[0]['parents'].extend(backward.steps[0]['parents'])
    cmds = marked.capture.samples[1]['commands']
    cmds.extend(backward.capture.samples[1]['commands'])
    def save(name, obj):
        path = tmp_path/name
        path.write_text(json.dumps(obj))
        return path
    gating = tmp_path/'arithmetic'; gating.write_bytes(b'frozen')
    sources = {str(gating): dict(policy='gating', sha256=sha256(gating.read_bytes()).hexdigest())}
    manifest = dict(case=case.name, sources={str(gating):sources[str(gating)]['sha256']})
    cert = save('qualification', dict(passed=True, execution_completed=True, case=case.name, pilot_steps=2, context_manifest=manifest))
    digest = sha256(cert.read_bytes()).hexdigest()
    owner = save('owner', dict(case=case.name, pilot_steps=2, qualification_sha256=digest, owner_exit_code=0,
                              freeze_released=True, terminal={'phase':'Succeeded'}))
    monkeypatch.setattr(type(case), 'evidence', lambda self: dict(qualification=cert, qualification_submission=owner))
    monkeypatch.setattr(reader, 'get_case', lambda name: case)
    monkeypatch.setattr(reader, 'protocol', lambda _: marked.cp.spec)
    monkeypatch.setattr(reader, 'source_policies', lambda *_: {gating:'gating'})
    identity = dict(protocol=instrument.PROTOCOL, purpose='landmarks', run='a'*32, case=case.name, rank=0,
        pilot_steps=pilot.steps, report_only=True, manifest=reader.seal(manifest), qualification_sha256=digest,
        hardware=dict(uuid='cpu-fixture',name='queued clock',capability=[0,0]), runtime=dict.fromkeys(
            ('driver','cuda','python','torch','transformer_engine'),'fixture'), CUDA_DEVICE_MAX_CONNECTIONS=None,
        sources=sources)
    marked.identity = identity
    side = tmp_path/'marks.json'
    receipt = dict(passed=True,execution_completed=True,case=case.name,pilot_steps=2,rank=0,timing_mode='on',
        qualification_sha256=digest,recorded_steps=2,warmup_steps=1,attention_replay=identity,
        landmarks_sha256=marked.write(side), samples=[dict(ordinal=0,measured=False),dict(ordinal=1,measured=True,commands=cmds)])
    business = save('marked.json',receipt)
    reader.main(['--conservation',str(side),str(business)])
    f,b = json.loads(capsys.readouterr().out)['parents']
    assert f['remainder_ms']==b['remainder_ms']==0 and b['exposed_wait_ms']==8
    receipt['attention_replay'] = identity | dict(purpose='marker-free',run='b'*32)
    del receipt['landmarks_sha256']
    for cmd in cmds: cmd['duration_ms'] -= 1
    control = save('control.json',receipt)
    reader.main(['--intrusion',str(business),str(control)])
    diff = json.loads(capsys.readouterr().out)
    assert [r['difference_ms'] for r in diff['cells']]==[1,1]
    assert diff['cells'][1]['relative_difference']==1/cmds[1]['duration_ms']
    assert diff['spread']['forward']['difference_ms']['population_sd_ms']==0
    receipt['attention_replay']['hardware'] = identity['hardware'] | dict(uuid='other-GPU')
    with pytest.raises(ValueError, match='differs in hardware'):
        reader.intrusion(business,save('other.json',receipt))
