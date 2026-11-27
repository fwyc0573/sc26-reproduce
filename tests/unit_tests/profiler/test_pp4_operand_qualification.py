"""Scaled CPU operands for the full-depth PP4 route. Neither fixture is a released recording."""
from collections import Counter
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import json
import random
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest
import torch

HARNESS = Path(__file__).resolve().parents[3] / 'tests/integration/megatron_fidelity'
sys.path.insert(0, str(HARNESS))
import context_operands as wire
import target_dense_timing_matrix as timing
from audit_old_dense_work import tensor_identity
from qualify_target_dense_operands import qualify_capture
from target_timing_cases import get_case, training_arguments


@pytest.mark.parametrize('cp', (1, 2))
def test_geometry_and_guards(cp, tmp_path):
    from probe_context_operands import match_structural_rows
    from run_fit_screen_child import selected
    from target_work_audit import NativeWorkAudit
    old = get_case(f'dense_te_cp{cp}_s4096')
    case = get_case(old.name + '_pp4')
    args = training_arguments(case, None)
    prev = training_arguments(old, None)
    assert {prev[i-1] for i, (a,b) in enumerate(zip(prev, args, strict=True)) if a != b} == {
        '--data-cache-path', '--pipeline-model-parallel-size'}
    assert json.loads(case.configuration.read_bytes())['provenance']['base_sha256'] == timing.sha256(old.configuration)
    assert set(case.evidence().values()).isdisjoint(old.evidence().values())
    assert not case.evidence(tmp_path)['native_business'].exists()
    number = lambda key: int(args[args.index(key)+1])
    assert (case.tp, case.pp, case.ep, case.world, number('--num-layers'), number('--seq-length')) == (1,4,1,4*cp,32,4096)
    assert number('--global-batch-size') // number('--micro-batch-size') == case.microbatches
    assert [r // cp for r in selected(case)] == list(range(case.pp))
    for c in (old, case):
        total = 0
        for rank in range(c.world):
            counts = timing.expected_counts(rank, 'on', c)
            step = sum(n for k,n in counts['pp_per_measured_step'].items() if k.startswith('recv_'))
            assert counts['pipeline_receives'] == step * c.steps
            total += step
        assert total == 2 * (c.pp-1) * cp * c.microbatches == (8 if c == old else 24)*cp
    if cp == 2:
        spec = wire.protocol(case)
        rows = [ep for phase in spec.rounds for mb in range(case.microbatches) for ep in spec.expected(2, 0, phase, mb)]
        assert Counter(row['comm_func'] for row in rows) == {'isend': 96, 'irecv': 96}
        assert {ep['payload_bytes'] for ep in rows} == {32 * 2**20}
        with pytest.raises(ValueError, match='missing measured structural capture'):
            match_structural_rows(tmp_path, case)
    audit = NativeWorkAudit(None, tmp_path, case)
    args = resolved(case, cp)
    if cp == 2:
        with pytest.raises(ValueError, match='active registered CP operands'):
            audit.validate_configuration(args)
    else:
        audit.validate_configuration(args)


def resolved(case, rank):
    return NS(rank=rank, world_size=case.world, context_parallel_size=case.cp, pipeline_model_parallel_size=case.pp,
              tensor_model_parallel_size=1, expert_model_parallel_size=1, global_batch_size=case.global_batch,
              overlap_grad_reduce=False, ddp_bucket_size=None, use_distributed_optimizer=False)


def exercise_rank(case, root, rank, reference=None, qualification=None):
    """Run the real audit and strict observers around a scalar CPU training/transport fixture."""
    from context_operand_runtime import ContextOperands
    from megatron.core import parallel_state
    from megatron.core.pipeline_parallel import schedules
    from megatron.training import training
    from target_dataloader_flags import capture_dataloader_flags, replay_dataloader_flags
    from target_dense_replay import replay_pipeline_inputs
    from target_dense_fake_work import compare_work, replay_audit
    from probe_target_model_constructors import expected_control
    import target_work_audit as observer

    strict = qualification is not None
    directory = root / 'samples/audit'
    lane = list(range(rank % case.cp, case.world, case.cp))
    stage = lane.index(rank)
    first, last = rank == lane[0], rank == lane[-1]
    args = resolved(case, rank)
    control = expected_control(case)
    for field in ('bf16', 'fp16', 'num_experts', 'seq_length', 'micro_batch_size', 'train_iters'):
        setattr(args, field, control[field])
    args.data_parallel_size = control['dp']
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.tensor([-1. if strict else 2.]))
    weight = model.weight
    model.config = NS(**vars(args), params_dtype=torch.bfloat16, transformer_impl=case.transformer_impl,
                      sequence_parallel=False, finalize_model_grads_func=lambda: finalize(), grad_scale_func=None)
    model.pre_process, model.post_process = first, last
    model.share_embeddings_and_output_weights = True
    model.shared_embedding_or_output_weight = lambda: weight if first or last else None
    model.buffers, model.expert_parallel_buffers = [], []  # fixture has no DDP buckets
    # Momentum must evolve identically; zero learning rate keeps the closed-form PP oracle stable.
    class Optimizer(torch.optim.SGD):
        def get_loss_scale(self):
            return 1.

        def step(self, closure=None):
            norm = weight.grad.norm().item()
            super().step(closure)
            return True, norm, None

    optimizer = Optimizer(model.parameters(), lr=0.0, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    if strict:
        scheduler.last_epoch = -7
    entry = NS(BATCH_KEYS=('tokens',), get_batch=lambda: (activation if first or last else None,))
    audit = (replay_audit(entry, root / 'strict' / str(rank), reference, root, case, {}, qualification)
             if strict else observer.NativeWorkAudit(entry, directory, case))
    # Use actual CPU RNGs; the CUDA slot is a CPU tensor, as in the pinned restoration probe.
    audit.rng_state = lambda: [dict(random_rng_state=random.getstate(), np_rng_state=np.random.get_state(),
        torch_rng_state=torch.get_rng_state(), cuda_rng_state=torch.get_rng_state(), rng_tracker_states={})]
    # An order-sensitive norm: adding the units to the large operand separately loses all three.
    scalars = torch.tensor([2**24, 1, 1, 1], dtype=torch.float32)
    completed = (scalars[0] + scalars[1:].sum()).item()
    group, world, pp = object(), object(), object()
    members = {group:list(case.stage_ranks(stage)), world:list(range(case.world)), pp:lane}
    sums = {world:sum(range(case.world)), pp:completed}
    business = json.loads((root/'business.json').read_bytes()) if strict else None
    cp = None
    if case.context_operands:
        cp = (ContextOperands.replay(case, directory / 'context', business, qualification,
              timing.sha256(root/'business.json'), rank, reference, device='cpu', timed=False)
              if strict else ContextOperands(case, directory / 'context', 'native', device='cpu'))
    dist = torch.distributed

    def finalize():
        for pg, local in ((world, torch.tensor([rank], dtype=torch.int32)), (pp, scalars[stage:stage+1].clone())):
            dist.all_reduce(local, group=pg)
            assert local.item() == sums[pg]

    def reduce(tensor, op, group, async_op):
        if not strict:
            tensor.fill_(sums[group])

    def wire_value(src, phase, inv, turn):
        # Encode the source, parent and layer in distinct BF16 elements (no rounded counters).
        block = torch.zeros(cp.spec.elements, dtype=torch.bfloat16)
        block[:6] = torch.tensor([src, ordinal, mb, inv, turn, phase == 'forward'])
        return block

    def communicate(phase, i, inv):
        peer = rank ^ 1
        sent = wire_value(rank, phase, inv, i)
        expected = wire_value(peer, phase, inv, i)
        dest = torch.full_like(sent, -1)
        def transport(ops):
            if not strict:
                dest.copy_(expected)
            return [NS(wait=lambda: True) for _ in ops]
        ops = [NS(op=op, tensor=tensor, peer=peer, group=group) for op,tensor in
               ((dist.isend,sent), (dist.irecv,dest))][::1 if rank % 2 == 0 else -1]
        # Install the fixture transport *below* the registered interceptor.
        transports.append(transport)
        for work in dist.batch_isend_irecv(ops):
            assert work.wait()
        assert torch.equal(dest, expected)

    class FixtureLayer(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, layer):
            ctx.layer = layer
            qkv_format = ctx.qkv_format = 'sbhd'
            k_shape = v_shape = ctx.k_shape = ctx.v_shape = [2,2,1,1,2]
            attn_mask_type = ctx.attn_mask_type = 'causal'
            cp_size_a2a = ctx.cp_size_a2a = 1
            fp8 = ctx.fp8 = False
            dropout_p = ctx.dropout_p = 0.
            deterministic = ctx.deterministic = False
            use_fused_attention = ctx.use_fused_attention = True
            fused_attn_backend = 'cpu'
            i = 0
            communicate('forward', i, layer)
            return value.clone()

        @staticmethod
        def backward(ctx, grad):
            fused_attn_backend = 'cpu'
            for i in range(2):
                communicate('backward', i, ctx.layer)
            return grad, None

    def forward(input_tensor):
        output = weight * (input_tensor if input_tensor is not None else activation)
        if cp:
            for layer in range(cp.spec.invocations):
                output = FixtureLayer.apply(output, layer)
        return output, torch.tensor(1)

    def backward(output_tensor_grad, output, incoming):
        output.backward(output_tensor_grad if output_tensor_grad is not None else gradient)
        return None if incoming is None else incoming.grad

    def step(model, optimizer, config, opt_param_scheduler, iteration):
        nonlocal mb, activation, gradient
        optimizer.zero_grad()
        for mb in range(case.microbatches):
            activation = torch.tensor([float(1 + ordinal + mb + rank % case.cp)]) * 2**stage
            gradient = torch.tensor([float(19 + mb + ordinal + rank % case.cp)]) * 2**(case.pp-stage-1)
            incoming = None if first else (torch.zeros_like(activation) if strict else activation.clone()).requires_grad_()
            grad = None if last else torch.zeros_like(gradient) if strict else gradient.clone()
            entry.get_batch()
            output, _ = schedules.forward_step(input_tensor=incoming)
            assert torch.equal(output, 2 * activation)
            outgoing = schedules.backward_step(output_tensor_grad=grad, output=output, incoming=incoming)
            if not first:
                assert torch.equal(incoming, activation) and torch.equal(outgoing, 2 * gradient)
            if not last:
                assert torch.equal(grad, gradient)
        weight.main_grad = weight.grad
        config.finalize_model_grads_func()
        optimizer.step()
        opt_param_scheduler.step()
        torch.rand(1)  # exercise the saved and restored RNG on every step
        return ({'loss': output.detach().sum()} if last else {},)

    def batch_isend_irecv(ops):
        return transports.pop()(ops)

    transports = []
    mb = activation = gradient = None
    with ExitStack() as stack:
        for obj, name, fn in ((training, 'train_step', step), (schedules, 'forward_step', forward),
                (schedules, 'backward_step', backward), (observer, 'get_args', lambda: args),
                (torch.cuda, 'set_rng_state', torch.set_rng_state), (dist, 'all_reduce', reduce),
                (dist, 'get_rank', lambda: rank), (dist, 'get_backend', lambda *args: 'fake' if strict else 'gloo'),
                (dist, 'get_process_group_ranks', members.__getitem__),
                (parallel_state, 'get_pipeline_model_parallel_rank', lambda: stage)):
            stack.enter_context(patch.object(obj, name, fn))
        # The separate constructor probe inspects the actual 32-layer GPT tree. This fixture
        # exercises native audit and replay with a scalar model; never label that model TE.
        inspector = wire if cp else sys.modules['probe_target_model_constructors']
        stack.enter_context(patch.object(inspector, 'inspect_te_stage', lambda *_: dict(
            fixture='CPU scalar autograd', pre_process=first, post_process=last, pp_rank=stage)))
        stack.enter_context(audit.installed())
        if strict:
            receives = stack.enter_context(replay_pipeline_inputs(directory/'pipeline', reference))
        if cp:
            stack.enter_context(patch.object(parallel_state,'get_context_parallel_group',lambda: group))
            stack.enter_context(patch.object(dist,'batch_isend_irecv',batch_isend_irecv))
            stack.enter_context(cp.installed(audit=audit))
        # Run the pinned loader setup before deciding whether to train. Every
        # stage calls it, but only the two boundaries own train and test data.
        args.iteration = args.consumed_train_samples = args.consumed_valid_samples = 0
        args.phase_transition_iterations = []
        args.full_validation = args.skip_train = args.multiple_validation_sets = False
        args.eval_iters = 1
        state = NS()
        def datasets(_):
            return (object(), object(), object()) if first or last else (None, None, None)
        datasets.is_distributed = True
        def transport_flags(tensor, src, **kwargs):
            assert tensor.tolist() == ([1, 1, 1] if first or last else [0, 1, 0])
            if not strict:
                tensor.fill_(1)  # Native WORLD broadcast from rank 0; fake replay delivers nothing.
        for obj, name, value in (
                (training, 'get_args', lambda: args), (training, 'get_train_state', lambda: state),
                (training, 'get_run_config', lambda: NS(rl=NS(perform_rl_step=False))),
                (training, 'build_train_valid_test_datasets', lambda provider: provider(None)),
                (training, 'build_pretraining_data_loader', lambda ds, _: ds),
                (training, 'torch', NS(long=torch.long, distributed=dist,
                                       tensor=lambda values, dtype, device: torch.tensor(values, dtype=dtype))),
                (dist, 'broadcast', transport_flags)):
            stack.enter_context(patch.object(obj, name, value))
        stack.enter_context(replay_dataloader_flags(rank, reference, qualification, device='cpu') if strict
                            else capture_dataloader_flags(rank, audit.report, device='cpu'))
        training.build_train_valid_test_data_loaders(datasets)
        if args.do_train and args.train_iters > 0:
            for ordinal in range(args.train_iters):
                training.train_step([model], optimizer, model.config, scheduler, ordinal)
    report = json.loads((audit.directory / f'rank{rank}.json').read_bytes())
    assert report['execution_completed'] and report['optimizer_norms_finite'] and len(report['steps']) == case.steps
    assert all((s['forward_count'], s['backward_count']) == (4, 4) for s in report['steps'])
    if not strict:
        assert report['dataloader_flags'] == dict(src=0, received=[1, 1, 1], effective=[1, 1, 1],
                                                **({'sent': [1, 1, 1]} if rank == 0 else {}))
    if strict:
        assert len(receives) == case.steps * case.pipeline_receives_per_step(rank)
        comparison = compare_work(reference, report, case)
        assert comparison['exact']
        if cp:
            path = root / 'qualification.json'
            binding = wire.rank_binding(case, rank, qualification, path, timing.sha256(path), business['ranks'][rank])
            for i, step in enumerate(report['steps']):
                assert wire.audit_sends(case, rank, i, step['context_local_sends']) == binding['context_steps'][i]['endpoints_consumed'] // 2
        from target_timing_release import strict_verdict
        with pytest.raises(ValueError, match='synthetic fixture is not formal evidence'):
            strict_verdict(case, rank, dict(synthetic_fixture=True, rank=rank), report)
        for actual, expected in zip(report['steps'], reference['steps'], strict=True):
            if cp:
                assert actual['context_local_sends'] == [dict(endpoint=e['endpoint'], raw_sha256=e['raw_sha256'])
                    for e in expected['context_exchanges'] if e['endpoint']['comm_func'] == 'isend']
    return report


@pytest.fixture(scope='module', params=((1, None), (2, None), (1, 2)), ids=('cp1', 'cp2', 'cp1-pilot2'))
def captured(request, tmp_path_factory):
    cp, steps = request.param
    case = get_case(f'dense_te_cp{cp}_s4096_pp4').operand_window(steps)
    root = tmp_path_factory.mktemp(case.name)
    config = json.loads(case.configuration.read_bytes())
    config['case'] = 'fixture_' + case.name
    for flag,value in (('--seq-length',8), ('--hidden-size',2), ('--num-attention-heads',1)):
        config['arguments'][config['arguments'].index(flag)+1] = str(value)
    case = replace(case, name=config['case'], configuration=root/'fixture.json')
    case.configuration.write_text(json.dumps(config))
    business = dict(case=case.name, execution_completed=True, qualified_native_operands=True, pilot_steps=case.pilot_steps,
                    total_rank_steps=case.world*case.steps, source_hashes_unchanged=True, ranks=[])
    if case.cp > 1:
        packages = Path(timing.PYTHON).parents[1] / 'lib/python3.12/site-packages'
        business.update(context_registration=wire.protocol(case).registration,
            context_source_sha256={str(p):timing.sha256(p) for p in wire.source_paths(case,timing.TARGET,packages)})
    audits = []
    for rank in range(case.world):
        audit = exercise_rank(case,root,rank)
        path = root / 'samples/audit' / f'rank{rank}.json'
        audits.append(audit)
        business['ranks'].append(dict(rank=rank, report=str(path), report_sha256=timing.sha256(path), steps=[
            dict(ordinal=j, reductions=s['collective_count'], context_sha256=wire.seal(s.get('context_exchanges', []))) for j,s in enumerate(audit['steps'])]))
    (root/'business.json').write_text(json.dumps(business))
    return case, root, business, audits


def test_qualify_and_consume_both_boundaries(captured):
    case, root, business, audits = captured
    qualification = qualify_capture(case, root, business, 32, ())
    (root / 'qualification.json').write_text(json.dumps(qualification))
    assert qualification['passed']
    assert len(qualification['scalar_schedule']['groups']) == case.cp
    assert qualification['pipeline_operands'] == case.steps * (24 if case.cp == 1 else 48)
    for r in range(case.cp):
        cuts = Counter((item['rank'],item['peer']) for item in qualification['pipeline'] if item['rank'] % case.cp == r)
        assert cuts == {(r+i*case.cp,r+j*case.cp):case.microbatches*case.steps for i in range(case.pp)
                        for j in (i-1,i+1) if 0 <= j < case.pp}
    for stage in range(1, case.pp - 1):
        rank = case.stage_ranks(stage)[stage % case.cp]
        exercise_rank(case, root, rank, audits[rank], qualification)

    check_timed_norm(case, root, audits[case.cp], qualification)


def check_timed_norm(case, root, audit, qualified):
    """The timed non-overlap path needs the tree without cloning unrelated reduction buffers."""
    from megatron.training import training
    from dense_reduction_replay import DenseReductionReplay
    from target_dense_replay import replay_dense_steps
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.tensor([-1.]))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    rank = audit['logical_rank']
    lane = list(range(rank % case.cp, case.world, case.cp))
    world = list(range(case.world))
    def step(model, optimizer, opt_param_scheduler):
        for ranks, operand, expected in ((world, torch.tensor([rank], dtype=torch.int32), sum(world)),
                                         (lane, torch.ones(1), 2**24 + 4)):
            torch.distributed.all_reduce(operand, group=ranks)
            assert operand.item() == expected
    with ExitStack() as stack:
        for obj, attr, fn in ((training, 'train_step', step), (torch.cuda, 'set_rng_state', torch.set_rng_state),
                (torch.distributed, 'get_backend', lambda: 'fake'), (torch.distributed, 'all_reduce', lambda *a, **k: None),
                (torch.distributed, 'get_process_group_ranks', lambda group: group),
                (DenseReductionReplay, 'all_reduce_clone', lambda *a, **k: pytest.fail('unexpected cloned reduction'))):
            stack.enter_context(patch.object(obj, attr, fn))
        results = stack.enter_context(replay_dense_steps(root, audit, nullcontext, case=case,
                                     scalar_schedule=qualified['scalar_schedule']))
        for _ in audit['steps']:
            training.train_step([model], optimizer, scheduler)
    assert len(results) == case.steps
    assert all(row['output_exact'] and row['local_input_exact'] for step in results for row in step['collectives'])


def test_reject_swapped_interior_boundary_and_disagreeing_scalar(captured):
    case, root, business, audits = captured
    rank = case.cp
    directory = root/'samples/audit/pipeline'
    paths = [directory/f'{kind}_to_rank{rank}_iter0_mb0.pt' for kind in ('activation','grad')]
    a,b = [p.read_bytes() for p in paths]
    try:
        paths[0].write_bytes(b)
        paths[1].write_bytes(a)
        with pytest.raises(ValueError, match='pipeline receive differs'):
            qualify_capture(case, root, business, 32, ())
    finally:
        paths[0].write_bytes(a)
        paths[1].write_bytes(b)
    path = Path(audits[rank]['steps'][0]['native_reduction_inputs'])
    saved = path.read_bytes()
    manifest = json.loads(saved)
    manifest['records'][1]['output_identity'] = tensor_identity(torch.tensor([2**24], dtype=torch.float32))
    path.write_text(json.dumps(manifest))
    try:
        with pytest.raises(ValueError, match='different completed outputs'):
            qualify_capture(case, root, business, 32, ())
    finally:
        path.write_bytes(saved)


def test_unmatched_extra_interior_reduction_refused(captured):
    case, root, business, audits = captured
    path = Path(audits[case.cp]['steps'][0]['native_reduction_inputs'])
    original = path.read_bytes()
    manifest = json.loads(original)
    records = manifest['records']
    records.append(dict(records[-1], ordinal=len(records)))
    path.write_text(json.dumps(manifest))
    try:
        with pytest.raises(ValueError, match='unmatched peer calls'):
            qualify_capture(case, root, business, 32, ())
    finally:
        path.write_bytes(original)
