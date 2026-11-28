"""Small CPU replay: real archives, pool, identities and reduced outputs; no timing evidence."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic_ns
from unittest.mock import patch

import pytest
import torch

H = Path(__file__).resolve().parents[2] / 'integration/megatron_fidelity'
sys.path.insert(0, str(H))
import context_operands as wire
import dense_reduction_replay as red
import replay_costs as meter
import target_dense_replay as pp
from audit_old_dense_work import tensor_identity
from context_operand_runtime import ContextOperands, raw
from target_timing_cases import get_case


def fixture(root):
    from target_work_audit import state_identities
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.Adam(model.parameters())
    model(torch.ones(3)).sum().backward()
    opt.step()
    scheduler = torch.optim.lr_scheduler.StepLR(opt, 1)
    checkpoint = root / 'initial.pt'
    torch.save(dict(rank=0, model=[model.state_dict()], optimizer=opt.state_dict(),
                    scheduler=scheduler.state_dict(), rng_state=[]), checkpoint)
    reference = dict(logical_rank=0, parameter_shapes=[dict(name='0.'+k, **tensor_identity(v))
                     for k, v in model.named_parameters()], scheduler_initial_state=scheduler.state_dict(),
                     optimizer_initial_state=json.loads(json.dumps(state_identities(opt.state_dict()))), steps=[])
    x = torch.arange(131072, dtype=torch.float32)
    for i in range(2):
        torch.save(x+i, root / f'pp{i}.pt')
        for rank in (0, 1):
            capture = red.DenseReductionCapture(root, rank, i)
            t = x+i+rank
            capture.all_reduce(t, 'SUM', [0, 1], lambda: t.copy_(2*(x+i)+1))
            capture.finish()
        rows = []
        for mb in range(2):
            for direction in ('irecv', 'isend'):
                ep = {'pass': 'forward', 'step': i, 'microbatch': mb, 'invocation': 0,
                      'round': 0, 'role': 'kv', 'comm_func': direction, 'group_ranks': [0, 1],
                      'source_rank': int(direction == 'irecv'), 'destination_rank': int(direction == 'isend')}
                block = (x+i+mb).to(torch.bfloat16)
                data = raw(block)
                ep['payload_bytes'] = len(data)
                path = root / wire.block_name(ep)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                rows.append(dict(endpoint=ep, layout={}, raw_sha256=sha256(data).hexdigest()))
        reference['steps'].append(dict(context_exchanges=rows, pipeline=[dict(input=tensor_identity(x+i), output_gradient=None)]))
    (root / 'reference.json').write_text(json.dumps(reference))
    return model, opt, scheduler, checkpoint, x


@pytest.mark.parametrize('mode', ['strict', 'off', 'on', 'nvtx', 'on_nvtx'])
def test_cpu_replay_cost_receipt(tmp_path, monkeypatch, mode):
    import megatron.training.training as training
    model, opt, scheduler, checkpoint, x = fixture(tmp_path)
    costs = meter.ReplayCosts(0, mode, 1)
    with costs.sources():
        reference = json.loads(costs.read(tmp_path / 'reference.json'))
    strict = mode == 'strict'
    cp = ContextOperands(get_case('dense_te_cp2'), tmp_path, 'strict' if strict else 'timed', device='cpu')
    cp.rank = 0
    samples, nvtx_labels = [], []
    capture = None
    if not strict:
        from capture_target_native import load_module
        cmd = load_module('fixture_cmd', H.parents[2] / 'megatron/profiler/cmd.py').CMD

        class CpuCommand(cmd):
            def __init__(self, **kw):
                super().__init__(use_cuda=False, **kw)

        capture = cp.capture.CoarseCapture(CpuCommand, 1, mode)
        capture.rank = capture.stage = capture.cmd_args.fake_current_rank_id = 0
        monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
        monkeypatch.setattr(torch.cuda.nvtx, 'range_push', nvtx_labels.append)
        monkeypatch.setattr(torch.cuda.nvtx, 'range_pop', lambda: None)
    original = (pp.load_pipeline, pp.check_pipeline, pp.copy_pipeline, red.DenseReductionReplay.all_reduce,
                red.local_snapshot, red.reconstruction_snapshot, wire.read_payload, wire.check_payload)
    # In production CP begin and initial restore precede CoarseCapture; its wall clock
    # includes PP and reductions. Forbid all accounting clocks throughout that interval.
    def step():
        i = cp.ordinal
        row = reference['steps'][i]
        cp.blocks, cp.records = {}, []
        cp.preload([r for r in row['context_exchanges'] if strict or r['endpoint']['comm_func'] == 'irecv'])
        if i == 0:
            pp.restore_initial_state([model], opt, scheduler, checkpoint, reference)
        measured = not strict and i >= 1
        replay = red.DenseReductionReplay(tmp_path, 0, i)
        with patch.object(meter, 'monotonic_ns', side_effect=AssertionError('accounting in sample')) if measured else nullcontext():
            if measured:
                assert original == (pp.load_pipeline, pp.check_pipeline, pp.copy_pipeline, red.DenseReductionReplay.all_reduce,
                                    red.local_snapshot, red.reconstruction_snapshot, wire.read_payload, wire.check_payload)
            start = monotonic_ns()
            if capture:
                capture.current = dict(ordinal=i, commands=[])
            with capture.operation('forward_step', 'steady') if capture else nullcontext(), \
                    cmd.replay_io_range(capture.cmd_args) if capture else nullcontext():
                native = pp.load_pipeline(tmp_path / f'pp{i}.pt')
                dest = torch.empty_like(x)
                pp.check_pipeline(native, row['pipeline'][0]['input'], dest)
                pp.copy_pipeline(dest, native)
                replay.all_reduce(dest, 'SUM', [0, 1])
                assert torch.equal(dest, 2*(x+i)+1)
            if capture:
                assert len(capture.current['commands']) == int(measured and mode in ('on', 'on_nvtx'))
            if strict:
                import target_work_audit as state
                state.state_identities(opt.state_dict())
                for r in row['context_exchanges']:
                    ep = r['endpoint']
                    if ep['comm_func'] == 'isend':
                        cp.check_local_send((x+i+ep['microbatch']).to(cp.dtype), (wire.block_name(ep), 'isend'), ep, {})
            samples.append(dict(measured=measured, wall_ms=(monotonic_ns()-start)/1e6))
        assert replay.finish()[0]['output_exact']
        costs.reductions_finished(i, replay.records)
        cp.ordinal += 1

    monkeypatch.setattr(training, 'train_step', step)
    with costs.installed(cp, object() if strict else None):
        for _ in range(2):
            training.train_step()
    assert bool(nvtx_labels) == (mode in ('nvtx', 'on_nvtx'))
    with costs.phase('artifact.seal'):
        output = tmp_path / 'fixture-business.json'
        meter.write_cost(output, dict(synthetic_fixture=True, mode=mode, steps=2, nvtx_test_ranges=len(nvtx_labels),
                                      cmd_records=len(capture.traces.get(0, [])) if capture else 0))
        costs.bytes['artifact.seal']['written'] += output.stat().st_size
    costs.inventory(reference)
    receipt = costs.receipt(samples)
    meter.write_cost(tmp_path / meter.CHILD, receipt)
    prefix = 'strict' if strict else 'warmup'
    n = 2 if strict else 1
    assert receipt['calls'][prefix+'.reduction.check_snapshot'] == receipt['calls'][prefix+'.reduction.reconstruction_snapshot'] == n
    assert receipt['bytes'][prefix+'.pp.copy']['tensor_payload'] == n*x.nbytes
    assert receipt['bytes'][prefix+'.reduction.inventory']['local_snapshot_payload'] == 2*n*x.nbytes
    assert receipt['bytes'][prefix+'.cp.read_check_stage']['wire_read'] == (4 if strict else 1)*x.nbytes
    assert receipt['bytes'][prefix+'.cp.read_check_stage']['stage_payload'] == n*x.nbytes
    assert receipt['exclusive_wall_ns']['measured.step_including_live_replay'] == sum(round(s['wall_ms']*1e6) for s in samples if s['measured'])
    assert ('strict.cp.local_send' in receipt['calls']) == strict
    assert not any(k.startswith('measured.reduction') for k in receipt['calls'])
    assert sum(receipt['exclusive_wall_ns'].values()) + receipt['residual_ns'] == receipt['elapsed_ns']
    assert receipt['residual_ns'] > 0 and len(receipt['cp_worker_overlap']) == n
    assert all(row['any_active_ns'] <= sum(row['active_union_ns'].values()) for row in receipt['cp_worker_overlap'])


def test_joined_worker_cost_includes_shutdown_and_publication(tmp_path):
    child = meter.ReplayCosts(2, 'nvtx', 5).receipt()
    path = tmp_path / meter.CHILD
    meter.write_cost(path, child)
    a, b = child['start_monotonic_ns'], child['end_monotonic_ns']
    kw = dict(rank=2, mode='nvtx', opened=a-1000, launched=a-500, joined=b+3000,
              validated=b+5000, published=b+7500, published_bytes=123, artifacts={'cost': path})
    result = meter.worker_receipt(path, **kw)
    assert sum(result['exclusive_wall_ns'].values()) == result['elapsed_ns'] == b-a+8500
    assert result['exclusive_wall_ns']['process_exit_and_profile_flush'] == 3000
    assert result['exclusive_wall_ns']['worker_publication'] == 2500
    for bad in (dict(joined=b-1), dict(mode='on'), dict(rank=0)):
        with pytest.raises(ValueError, match='mismatch'):
            meter.worker_receipt(path, **(kw | bad))


@pytest.mark.parametrize(('case_name', 'child_mode'), [
    ('dense_te_cp2', 'on_nvtx'), ('dense_te_cp2', 'wrong-mode'),
    ('dense_te_cp2_s4096', 'on_nvtx'), ('dense_te_cp2_s4096', 'wrong-mode'), ('dense_te_cp1_s4096', None)])
def test_cp_worker_publishes_join_or_fails(tmp_path, monkeypatch, case_name, child_mode):
    from types import SimpleNamespace
    import run_target_dense_timing_matrix as worker
    row = worker.timing.rank_commands(tmp_path, 0, case_name)[3]
    assert row['mode'] == 'on_nvtx'
    monkeypatch.setenv('TMPDIR', str(tmp_path))
    monkeypatch.setattr(worker, 'socket_path', lambda _: 'cpu-fixture')
    # This is a worker accounting fixture. Capture validation has its own full-window tests.
    monkeypatch.setattr(worker.timing, 'validate_capture', lambda *args, **kwargs: {})
    report = {'rank': 0, 'case': case_name, 'commands': [dict(row)]}
    output = tmp_path / 'worker.json'

    def save():
        output.write_text(json.dumps(report))
        return output.stat().st_size

    def child(*args, **kw):
        base = Path(row['output_directory'])
        base.mkdir()
        Path(row['rank_business']).write_text('{"synthetic_fixture": true}')
        Path(row['trace']).write_text('\n')
        Path(row['profile']).write_bytes(b'fixture')
        if child_mode is not None:
            meter.write_cost(base / meter.CHILD, meter.ReplayCosts(0, child_mode, 5).receipt())
        return SimpleNamespace(returncode=0)

    code = worker.run_commands([row], report, save, child)
    result = report['commands'][0]
    if child_mode is None:
        assert code == 0 and result['passed'] and 'worker_replay_cost' not in result
        return
    if child_mode != 'on_nvtx':
        assert code and not result['passed'] and 'mismatch' in result['error']
        return
    receipt = json.loads(Path(result['worker_replay_cost']).read_bytes())
    assert code == 0 and result['passed'] and receipt['published_bytes'] > 0
    assert receipt['artifact_file_bytes']['profile'] == 7
    assert receipt['elapsed_ns'] == sum(receipt['exclusive_wall_ns'].values())


@pytest.mark.parametrize('fault', ['start', 'end', 'work'])
def test_optional_stream_events_cannot_skip_or_swallow_work(monkeypatch, fault):
    from contextlib import ExitStack
    from types import SimpleNamespace as NS
    from memory_pilot import MemoryPilot
    pilot = MemoryPilot()
    costs = meter.ReplayCosts(0, None, None, diagnose=pilot.diagnose)
    records, calls = [], []
    class Event:
        def record(self, stream):
            records.append(stream)
            if fault == 'start' and len(records) == 1 or fault == 'end' and len(records) == 2:
                raise OSError('event ' + fault)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda _: 'consumer')
    monkeypatch.setattr(torch.cuda, 'Event', lambda **_: Event())
    def work(x):
        calls.append(x)
        if fault == 'work':
            raise OSError('required work')
        return x + 1
    obj = NS(work=work)
    with ExitStack() as stack:
        costs.wrap(stack, obj, 'work', 'copy', device_arg=lambda _: torch.device('cuda'))
        if fault == 'work':
            with pytest.raises(OSError, match='required work'):
                obj.work(1)
            assert not pilot.observer['errors']
        else:
            assert obj.work(1) == 2 and pilot.observer['errors'] == ['OSError: event ' + fault]
    assert calls == [1]


@pytest.mark.parametrize('mode', [None, 'on'])
def test_unmarked_source_hook_remains_required(monkeypatch, mode):
    from contextlib import contextmanager
    costs = meter.ReplayCosts(0, mode, None)
    @contextmanager
    def fail(*args):
        raise OSError('ordinary hook setup')
        yield
    monkeypatch.setattr(meter.patch, 'object', fail)
    with pytest.raises(OSError, match='ordinary hook setup'):
        with costs.bracket(costs.sources):
            pytest.fail('ordinary source setup must abort before entering the body')


@pytest.mark.parametrize('det', [False, True])
def test_attention_sibling_worker_costs(det, tmp_path):
    from target_timing_cases import get_case
    case, sibling = [get_case('dense_te_cp2_s4096_pp4' + ('_det' if flag else '')) for flag in (det, not det)]
    cost = meter.ReplayCosts(0, 'strict', 0, case=case).receipt()
    path = tmp_path/meter.CHILD
    a, b = cost['start_monotonic_ns'], cost['end_monotonic_ns']
    kw = dict(rank=0, mode='strict', opened=a-1, launched=a, joined=b, validated=b, published=b+1,
              published_bytes=0, artifacts={})
    meter.write_cost(path, cost)
    assert meter.worker_receipt(path, case=case, **kw)['case'] == case.name
    with pytest.raises(ValueError, match='case mismatch'):
        meter.worker_receipt(path, case=sibling, **kw)
    del cost['case']
    path.write_text(json.dumps(cost))
    with pytest.raises(ValueError, match='case mismatch') if det else nullcontext():
        meter.worker_receipt(path, case=case, **kw)
