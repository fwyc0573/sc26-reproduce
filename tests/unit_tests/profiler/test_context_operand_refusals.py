"""CPU refusal controls at the ordinary timed CP2 producer's admission and completion gates."""

from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # local unit fixture helpers
ROOT = Path(__file__).resolve().parents[3]
HARNESS = Path('tests/integration/megatron_fidelity')
sys.path.insert(0, str(ROOT / HARNESS))

import context_operands as wire
from context_replay_completion import ReplayOperands
import target_dense_timing_matrix as timing
from target_timing_cases import get_case


def fake_rank_zero(monkeypatch):
    dist = torch.distributed
    monkeypatch.setattr(dist, 'get_rank', lambda: 0)
    monkeypatch.setattr(dist, 'get_process_group_ranks', lambda group: [0, 1])
    monkeypatch.setattr(dist, 'get_backend', lambda group: 'fake')


@pytest.fixture
def released_step(tmp_path, monkeypatch):
    # Use the actual frozen configuration and release files, with the working tree's runtime.
    case = get_case('dense_te_cp2')
    files = case.evidence()
    qualification = json.loads(files['qualification'].read_bytes())
    business = json.loads(files['native_business'].read_bytes())
    wire.require_release(case, json.loads(files['qualification_submission'].read_bytes()),
                         timing.sha256(files['qualification']), 0)
    # Only the two step-zero inventories are copied from the local pilot audits. Establish
    # their identity against the *formal* rank-step seals before constructing any fault.
    fixture = Path(__file__).with_name('fixtures') / 'cp2_step0_inventories.json.gz'
    rows = json.loads(gzip.decompress(fixture.read_bytes()))
    for rank in (0, 2):
        assert wire.seal(rows[str(rank)]) == qualification['context_manifest']['ranks'][rank]['steps'][0]
    reference = dict(logical_rank=0, case=case.name, steps=[{'context_exchanges': rows['0']}] +
                     [{} for _ in range(case.steps - 1)])
    from archived_operands import archived_sources
    with archived_sources(case):
        live = ReplayOperands.replay(case, tmp_path, business, qualification, timing.sha256(files['native_business']),
                                     0, reference, timed=True, device='cpu')
    fake_rank_zero(monkeypatch)
    monkeypatch.setattr(live, 'preload', lambda _: pytest.fail('invalid inventory reached preload'))
    return live, rows


@pytest.mark.parametrize('fault', ['wrong peer', 'swapped round', 'missing final gradient'])
def test_released_exchange_refuses_before_preload(released_step, fault):
    live, rows = released_step
    local = rows['0']
    kv_send, _, dkv_send, dkv_recv = local[-4:]
    assert [r['endpoint']['role'] for r in (kv_send, dkv_send, dkv_recv)] == ['kv', 'dkv', 'dkv']
    turns = list(live.spec.expected(0, 0, 'backward', 3))[-4:]
    if fault == 'wrong peer':
        local[-1] = rows['2'][-1]  # An authentic 3->2 receive at the 1->0 exchange.
        actual = local[-1]['endpoint']
        assert (actual['source_rank'], actual['destination_rank']) == (3, 2)
        detail = f'{actual}: unexpected endpoint (destination_rank,group_ranks,source_rank); expected {turns[-1]}'
    elif fault == 'swapped round':
        local[-4:] = local[-2:] + local[-4:-2]  # Both endpoints of each equal-sized round.
        detail = f"{dkv_send['endpoint']}: unexpected endpoint (role,round); expected {turns[0]}"
    else:
        del local[-2:]  # No final dKV in either direction, not a change to undefined lanes.
        detail = f'{turns[-2]}: missing endpoint: backward dkv isend'
    with pytest.raises(ValueError) as error:
        live.begin(object())
    assert str(error.value) == f'CP rank 0 exchange {detail}'
    assert not live.admits(live.case, 0, 'timed') and not live.completed_steps


@pytest.fixture(scope='module')
def small_world_qualification(tmp_path_factory):
    """Six endpoints per rank-step, real BF16 files; qualify all four ranks and 15 steps."""
    root = tmp_path_factory.mktemp('cp_operands')
    base = get_case('dense_te_cp2')
    case = replace(base, configuration=root / 'case.json', name='cpu_pair', global_batch=1, microbatches=1)
    config = json.loads(base.configuration.read_bytes())
    config['case'] = case.name
    argv = config['arguments']
    for key, value in {'--num-layers': 2, '--hidden-size': 2, '--num-attention-heads': 1,
                       '--seq-length': 8, '--global-batch-size': 1}.items():
        argv[argv.index(key) + 1] = str(value)
    case.configuration.write_text(json.dumps(config))
    spec = wire.protocol(case)
    shape = [2, 2, 1, 1, 2]
    layout = dict(format='sbhd', k=shape, v=shape, mask='causal', a2a_size=1, fp8=False,
                  dropout=0., deterministic=False, backend='cpu')
    packages = Path(timing.PYTHON).parents[1] / 'lib/python3.12/site-packages'
    sources = wire.source_paths(case, timing.TARGET, packages)
    business = dict(case=case.name, pilot_steps=None, qualified_native_operands=True, execution_completed=True,
                    total_rank_steps=case.steps * case.world, source_hashes_unchanged=True,
                    context_source_sha256={str(p): timing.sha256(p) for p in sources},
                    context_registration=spec.registration, ranks=[])
    blocks = root / 'blocks'
    audits = {}
    for rank in range(case.world):
        audit = audits[rank] = dict(logical_rank=rank, case=case.name, steps=[])
        summaries = []
        for step in range(case.steps):
            rows = []
            for phase in spec.rounds:
                for ep in spec.expected(rank, step, phase, 0):
                    data = torch.full((spec.elements,), block_value(step, ep['source_rank'], phase, ep['round']),
                                      dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes()
                    rows.append(dict(endpoint=ep, layout=layout, raw_sha256=sha256(data).hexdigest()))
                    if ep['comm_func'] == 'isend':
                        path = blocks / wire.block_name(ep)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(data)
            audit['steps'].append(dict(context_exchanges=rows))
            summaries.append(dict(ordinal=step, context_sha256=wire.seal(rows)))
        business['ranks'].append(dict(rank=rank, steps=summaries, report_sha256=wire.seal(audit)))
    digest = wire.seal(business)
    cert, _ = wire.qualify(case, business, audits, blocks, digest)
    qualified = dict(passed=True, execution_completed=True, case=case.name, pilot_steps=None,
                     native_business_sha256=digest, context_manifest=cert)
    return case, blocks, business, qualified, digest, audits


@pytest.fixture(scope='module')
def small_qualification(small_world_qualification):
    *qualification, audits = small_world_qualification
    return *qualification, 0, audits[0]


def block_value(step, source, phase, turn):
    return 12 * step + 3 * source + (0 if phase == 'forward' else turn + 1)


@pytest.mark.parametrize('fault', ['wrong peer', 'swapped round', 'missing final gradient'])
def test_sealed_inventory_refuses_wrong_files(small_qualification, tmp_path, monkeypatch, fault):
    # Leave every audit, release digest and endpoint untouched. Only change what is
    # presented at the expected filenames in a private materialization of the last step.
    case, blocks, business, qualified, digest, rank, reference = small_qualification
    receives = [r['endpoint'] for r in reference['steps'][14]['context_exchanges'] if r['endpoint']['comm_func'] == 'irecv']
    forward, kv, dkv = receives
    assert (kv['role'], dkv['role'], kv['invocation'], dkv['invocation']) == ('kv', 'dkv', 0, 0)
    sources = [forward, kv, dkv]
    if fault == 'wrong peer':
        sources[-1] = dict(dkv, source_rank=3, destination_rank=2)
        rejected = dkv
    elif fault == 'swapped round':
        sources[1:] = [dkv, kv]
        rejected = kv
    else:
        sources[-1] = None
        rejected = dkv
    for ep, source in zip(receives, sources, strict=True):
        if source is not None:
            path = tmp_path / wire.block_name(ep)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((blocks / wire.block_name(source)).read_bytes())
    live = ReplayOperands.replay(case, tmp_path, business, qualified, digest, rank, reference, timed=True, device='cpu')
    fake_rank_zero(monkeypatch)
    live.ordinal = 14
    with pytest.raises(ValueError) as error:
        live.begin(object())
    name = wire.block_name(rejected)
    reason = f'missing block {tmp_path / name}' if fault == 'missing final gradient' else f'changed wire bytes: {name}'
    assert str(error.value) == f'CP rank 0 exchange {rejected}: {reason}'
    assert not live.admits(case, rank, 'timed') and not live.completed_steps


@pytest.mark.parametrize('omit_consumer', [False, True], ids=['complete', 'unconsumed'])
def test_timed_completion_requires_consumer(small_qualification, monkeypatch, omit_consumer):
    from megatron.core import parallel_state
    from megatron.core.pipeline_parallel import schedules
    from megatron.training import training

    live = ReplayOperands.replay(*small_qualification, timed=True, device='cpu')
    fake_rank_zero(monkeypatch)
    spec = live.spec
    ctx = torch.autograd.function.FunctionCtx()
    group = object()
    monkeypatch.setattr(parallel_state, 'get_context_parallel_group', lambda: group)

    def batch_isend_irecv(ops):
        return [SimpleNamespace(wait=lambda: True) for op in ops]

    dist = torch.distributed
    monkeypatch.setattr(dist, 'batch_isend_irecv', batch_isend_irecv)

    def post(phase, turn, consume):
        send = torch.full((spec.elements,), block_value(live.ordinal, 0, phase, turn), dtype=torch.bfloat16)
        dest = torch.full_like(send, -1)
        # Only the transport is a stand-in. Exercise the real caller-frame/round lookup,
        # qualified file load, in-place copy and shared completion on two returned Works.
        works = dist.batch_isend_irecv([SimpleNamespace(op=op, tensor=tensor, peer=1, group=group)
                                      for op, tensor in ((dist.isend, send), (dist.irecv, dest))])
        if consume:
            for _ in range(2):
                for work in works:
                    assert work.wait() is True
            assert torch.all(dest == block_value(live.ordinal, 1, phase, turn))

    def forward(ctx):
        qkv_format = ctx.qkv_format = 'sbhd'
        k_shape = v_shape = ctx.k_shape = ctx.v_shape = [2, 2, 1, 1, 2]
        attn_mask_type = ctx.attn_mask_type = 'causal'
        cp_size_a2a = ctx.cp_size_a2a = 1
        fp8 = ctx.fp8 = False
        dropout_p = ctx.dropout_p = 0.
        deterministic = ctx.deterministic = False
        use_fused_attention = ctx.use_fused_attention = True
        fused_attn_backend = 'cpu'
        i = 0
        post('forward', i, True)

    def backward(ctx):
        fused_attn_backend = 'cpu'
        for i in range(2):
            post('backward', i, not (omit_consumer and live.ordinal == 14 and i == 1))

    def train_step():
        assert live.admits(live.case, 0, 'timed')
        schedules.forward_step(ctx)
        schedules.backward_step(ctx)

    monkeypatch.setattr(schedules, 'forward_step', forward)
    monkeypatch.setattr(schedules, 'backward_step', backward)
    monkeypatch.setattr(training, 'train_step', train_step)

    def run():
        with live.installed():
            for _ in range(15):
                training.train_step()

    if omit_consumer:
        with pytest.raises(ValueError) as error:
            run()
        assert str(error.value) == ("CP rank 0 exchange ('rank1/step14/backward_mb0_i0_r1_dkv_to0.bin', "
                                    "'irecv'): unused record")
    else:
        run()
    assert not live.admits(live.case, 0, 'timed')
    count = 14 if omit_consumer else 15
    assert live.completed_steps == [dict(ordinal=i, endpoints_consumed=6,
                                        inventory_sha256=live.manifest['ranks'][0]['steps'][i]) for i in range(count)]
