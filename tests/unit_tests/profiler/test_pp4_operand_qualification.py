"""Scaled CPU operands for the full-depth PP4 route. Neither fixture is a released recording."""
from collections import Counter
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import json
import random
from pathlib import Path
import sys
from tempfile import mkdtemp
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


def exercise_rank(case, root, rank, reference=None, qualification=None, *, memory_pilot=None, fault=None, costs=None):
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
    model.decoder = NS(layers=[NS(self_attention=NS(core_attention=NS(deterministic=False))) for _ in range(8)])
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
            if fault != "skip-inner" or ordinal == 0:
                super().step(closure)
            if fault == 'inf-weight':
                with torch.no_grad():
                    weight.fill_(float('inf'))
            return True, norm, None

    optimizer = Optimizer(model.parameters(), lr=0.125 if case.memory_marker else 0.0, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    if strict:
        scheduler.last_epoch = -7
    entry = NS(BATCH_KEYS=('tokens',), get_batch=lambda: (activation if first or last else None,))
    audit = (replay_audit(entry, Path(mkdtemp(prefix=f'replay-r{rank}-', dir=root)), reference, root, case, {}, qualification,
                          memory_pilot=memory_pilot, costs=costs)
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
    if cp:
        cp.memory_pilot = memory_pilot
    dist = torch.distributed

    def finalize():
        if case.memory_marker:
            # Native fixture's local gradient is zero at the starting weight. A small
            # replay perturbation now travels through an actual group sum and SGD update.
            dist.all_reduce(weight.grad, group=group)
        for pg, local in ((world, torch.tensor([rank], dtype=torch.int32)), (pp, scalars[stage:stage+1].clone())):
            dist.all_reduce(local, group=pg)
            assert local.item() == sums[pg]

    def reduce(tensor, op, group, async_op):
        if not strict:
            tensor.fill_(sums.get(group, 0))

    def wire_value(src, phase, inv, turn):
        # Encode the source, parent and layer in distinct BF16 elements (no rounded counters).
        block = torch.zeros(cp.spec.elements, dtype=torch.bfloat16)
        block[:6] = torch.tensor([src, ordinal, mb, inv, turn, phase == 'forward'])
        return block

    def communicate(phase, i, inv, saved=None):
        peer = rank ^ 1
        saved_round = phase == 'backward' and i == 0
        sent = saved.clone() if saved_round else wire_value(rank, phase, inv, i)
        if fault == 'second-saved-kv' and ordinal == 1 and saved_round:
            sent.view(torch.int16)[0] ^= 1
        if fault == 'kv' and phase == 'backward' and i == 0:
            sent[0] += 1
        if (phase == 'backward' and i == 1 and fault in ('gradient', 'second-saved-kv')) or (memory_pilot and memory_pilot.changed_weights and not saved_round):
            sent[0] += 1
        expected = wire_value(rank, 'forward', inv, 0) if saved_round else wire_value(peer, phase, inv, i)
        storage = torch.full((sent.numel()+2,), -1, dtype=sent.dtype)
        dest = storage[1:-1]
        def transport(ops):
            if not strict:
                dest.copy_(expected)
            return [NS(wait=lambda: True) for _ in ops]
        ops = [NS(op=op, tensor=tensor, peer=peer, group=group) for op,tensor in
               ((dist.isend,sent), (dist.irecv,dest))][::1 if rank % 2 == 0 else -1]
        # Install the fixture transport *below* the registered interceptor.
        transports.append(transport)
        if fault == 'peer':
            ops[0].peer = rank
        if fault == 'shape':
            ops[0].tensor = ops[0].tensor.view(2, -1)
        if fault == 'dtype':
            ops[0].tensor = ops[0].tensor.float()
        for work in dist.batch_isend_irecv(ops):
            if fault != 'no-wait':
                assert work.wait()
        assert torch.equal(storage[1:-1], expected) and storage[0] == storage[-1] == -1
        return dest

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
            ctx.save_for_backward(communicate('forward', i, layer))
            return value.clone()

        @staticmethod
        def backward(ctx, grad):
            fused_attn_backend = 'cpu'
            for i in ((1, 0) if fault == 'round' else range(2)):
                communicate('backward', i, ctx.layer, ctx.saved_tensors[0])
            return grad, None

    def forward(input_tensor):
        output = weight * (input_tensor if input_tensor is not None else activation)
        if cp:
            for layer in range(cp.spec.invocations):
                output = FixtureLayer.apply(output, layer)
        return output + 1 if fault == 'forward-value' else output, torch.tensor(1)

    def backward(output_tensor_grad, output, incoming):
        output.backward(output_tensor_grad if output_tensor_grad is not None else gradient)
        return None if incoming is None else incoming.grad

    # Post on the same c10d interface as the target communicator. Interior receives
    # deliberately use same-layout views into larger allocations.
    def post(field, tensor, neighbor):
        if memory_pilot is None or tensor is None:
            return
        if field == 'input' and fault == 'missing-pp-post':
            return
        if field in ('input', 'output_gradient'):
            peer = (case.pipeline_neighbors(rank)[1] if field == 'input' else case.pipeline_neighbors(rank)[0]) if fault == 'swap-pp' else neighbor
            work = dist.irecv(tensor.clone() if fault == 'pp-buffer' else tensor, src=peer, group=pp)
        else:
            work = dist.isend(tensor, dst=neighbor, group=pp)
        assert work is pp_work and work.wait()

    def step(model, optimizer, config, opt_param_scheduler, iteration):
        nonlocal mb, activation, gradient
        optimizer.zero_grad()
        for mb in range(case.microbatches - int(fault == "missing-forward")):
            activation = torch.tensor([float(1 + ordinal + mb + rank % case.cp)]) * 2**stage
            gradient = torch.tensor([float(19 + mb + ordinal + rank % case.cp)]) * 2**(case.pp-stage-1)
            incoming = None if first else (torch.zeros_like(activation) if strict else activation.clone()).requires_grad_()
            grad = None if last else torch.zeros_like(gradient) if strict else gradient.clone()
            if strict and incoming is not None:
                backing = torch.zeros(3)
                incoming = backing[1:2].requires_grad_()
            post('input', incoming, case.pipeline_neighbors(rank)[0])
            entry.get_batch()
            output, _ = schedules.forward_step(input_tensor=incoming)
            if not last:
                post('output', output, case.pipeline_neighbors(rank)[1])
            if incoming is not None and strict:
                assert backing.data_ptr() == incoming.untyped_storage().data_ptr() and incoming.storage_offset() == 1
                assert backing[0] == backing[-1] == 0
            if not memory_pilot:
                assert torch.equal(output, 2 * activation)
            if fault == "missing-backward" and mb == case.microbatches-1:
                continue
            post('output_gradient', grad, case.pipeline_neighbors(rank)[1])
            outgoing = schedules.backward_step(output_tensor_grad=grad, output=output, incoming=incoming)
            post('input_gradient', outgoing, case.pipeline_neighbors(rank)[0])
            if not first:
                assert torch.equal(incoming, activation) and (memory_pilot or torch.equal(outgoing, 2 * gradient))
            if not last:
                assert torch.equal(grad, gradient)
        if case.memory_marker:
            nominal = sum((1+ordinal+j+rank%case.cp)*(19+j+ordinal+rank%case.cp)*2**(case.pp-1)
                          for j in range(case.microbatches))
            weight.grad.sub_(nominal)
            if case.cp == 2:
                # Opposite, nonzero native peer inputs sum to zero. Perturbing only
                # the live operand makes both copying the native sum and skipping the peer visible.
                weight.grad.add_(-0.125 if rank % 2 else 0.125)
            if fault in ('gradient', 'second-saved-kv', 'skip-inner'):
                weight.grad.add_(0.015625)
            if fault == 'nan-grad':
                weight.grad.fill_(float('nan'))
        weight.main_grad = weight.grad
        config.finalize_model_grads_func()
        if fault != 'skip-update' or iteration == 0:
            optimizer.step()
        opt_param_scheduler.step()
        torch.rand(1)  # exercise the saved and restored RNG on every step
        return ({'loss': output.detach().sum() if fault != 'nan-loss' else torch.tensor(float('nan'))} if last else {},)

    def batch_isend_irecv(ops):
        return transports.pop()(ops)

    pp_work = NS(wait=lambda: True)
    def isend(tensor, dst, group): return pp_work
    def irecv(tensor, src, group): return pp_work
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
        if memory_pilot:
            stack.enter_context(patch.object(parallel_state, 'get_pipeline_model_parallel_group', lambda: pp))
            for module in (dist, dist.distributed_c10d):
                stack.enter_context(patch.object(module, 'isend', isend))
                stack.enter_context(patch.object(module, 'irecv', irecv))
        stack.enter_context(audit.installed())
        if strict:
            receives = stack.enter_context(replay_pipeline_inputs(directory/'pipeline', reference, memory_pilot=memory_pilot, case=case))
        if cp:
            if fault == 'early-consume':
                from context_operand_runtime import CopyCompletion
                complete = CopyCompletion.__init__
                def missing_event(completion, device, ready, exchange, on_consume):
                    # Model an asynchronous copy whose completion has not been recorded.
                    complete(completion, 'cuda', None, exchange, on_consume)
                stack.enter_context(patch.object(CopyCompletion, '__init__', missing_event))
            stack.enter_context(patch.object(parallel_state,'get_context_parallel_group',lambda: world if fault == 'group' else group))
            stack.enter_context(patch.object(dist,'batch_isend_irecv',batch_isend_irecv))
            stack.enter_context(cp.installed(audit=audit))
            if costs is not None:
                stack.enter_context(costs.installed(cp, audit))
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
            for ordinal in range(args.train_iters - int(fault == "missing-step")):
                training.train_step([model], optimizer, model.config, scheduler, ordinal)
    report = json.loads((audit.directory / f'rank{rank}.json').read_bytes())
    if memory_pilot:
        from memory_pilot import compare_memory
        return report, compare_memory(reference, report, case)
    assert report['execution_completed'] and report['optimizer_norms_finite'] and len(report['steps']) == case.steps
    assert all((s['forward_count'], s['backward_count']) == (4, 4) for s in report['steps'])
    if not strict:
        assert report['dataloader_flags'] == dict(src=0, received=[1, 1, 1], effective=[1, 1, 1],
                                                **({'sent': [1, 1, 1]} if rank == 0 else {}))
    if strict:
        assert len(receives) == case.steps * case.pipeline_receives_per_step(rank)
        comparison = compare_work(reference, report, case)
        assert comparison['exact']
        if cp and case.pilot_steps is None:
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
    return capture_case(tmp_path_factory, *request.param)


def capture_case(tmp_path_factory, cp, steps, memory_marker=None):
    case = get_case(f'dense_te_cp{cp}_s4096_pp4').operand_window(steps, memory_marker=memory_marker)
    root = tmp_path_factory.mktemp(case.name)
    config = json.loads(case.configuration.read_bytes())
    config['case'] = 'fixture_' + case.name
    for flag,value in (('--seq-length',8), ('--hidden-size',2), ('--num-attention-heads',1)):
        config['arguments'][config['arguments'].index(flag)+1] = str(value)
    case = replace(case, name=config['case'], configuration=root/'fixture.json')
    case.configuration.write_text(json.dumps(config))
    business = dict(case=case.name, execution_completed=True, qualified_native_operands=True, pilot_steps=case.pilot_steps,
                    total_rank_steps=case.world*case.steps, source_hashes_unchanged=True, ranks=[])
    if memory_marker:
        from memory_pilot import header, attention_setting
        business.update(header(case), native_directory=str(root), attention_setting=attention_setting())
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


@pytest.fixture(scope='module', params=(1, 2))
def memory_case(request, tmp_path_factory):
    case, root, business, audits = capture_case(tmp_path_factory, request.param, 2, 'cpu-test')
    return case, root, audits, qualify_capture(case, root, business, 32, ())


def test_memory_pilot_live_gradient_and_step_two(memory_case, tmp_path, monkeypatch):
    from memory_pilot import MemoryPilot, header, read_memory
    from target_timing_release import strict_content
    case, root, audits, qualified = memory_case
    rank = case.world-1
    with pytest.raises(ValueError, match='local collective input differs|defined local send differs'):
        exercise_rank(case, root, rank, audits[rank], qualified, fault='gradient')
    audit, comparison = exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=MemoryPilot(), fault='gradient')
    first, second = comparison['steps']
    assert comparison['completed_iterations'] == 2 and comparison['finite']
    assert not first['changed_input_weights'] and second['changed_input_weights']
    assert any(d['path'][0] == 'model_weights_after_optimizer' for d in first['state_differences'])
    assert any(d['path'][:3] == ['pipeline', 0, 'output'] for d in second['state_differences'])
    for step in (first, second):
        check = step['reductions'][0]
        for key in ('input_difference', 'output_difference'):
            assert check[key]['differing_elements'] == 1 and check[key]['example']['index'] == [0]
            assert check[key]['max_abs'] == 0.015625
            assert check[key]['max_rel'] == (0.125 if case.cp == 2 and key == 'input_difference' else 'inf')
    assert len(second['pipeline_sends']) == case.microbatches and all(
        s['differing_elements'] == 1 and s['max_abs'] > 0 for s in second['pipeline_sends'])
    if case.cp == 2:
        assert {s['endpoint']['role'] for s in first['context_sends'] if 'defined_difference' in s} == {'dkv'}
        assert all(('defined_difference' in s) == (s['endpoint']['pass'] == 'forward' or s['endpoint']['round'] == 1)
                   for s in second['context_sends'])
    receipt = dict(**header(case), case=case.name, rank=rank, pilot_steps=2, passed=True, execution_completed=True,
                   qualification_sha256='qualified', pipeline_receives=case.steps*case.pipeline_receives_per_step(rank),
                   memory_comparison=comparison, recorded_state_steps=2)
    if case.context_operands:
        receipt['context_manifest_sha256'] = wire.seal(qualified['context_manifest'])
    read_memory(case, rank, receipt, audit, audits[rank], qualified, 'qualified')
    for change in ({'purpose':'strict'}, {'receipt_version':2}, {'memory_marker':'old'}):
        with pytest.raises(ValueError, match='purpose, version or marker'):
            read_memory(case, rank, receipt | change, audit, audits[rank], qualified, 'qualified')
    for formal in (lambda: strict_content(case, rank, receipt), lambda: timing.validate_capture(receipt, {}, [])):
        with pytest.raises(ValueError, match='memory pilot is not formal evidence'):
            formal()

    # Drive the actual fit reader through the measured-child boundary using these real
    # fixture audits. Only the device observation and platform release are synthetic.
    from run_fit_screen_child import validate_child
    from probe_target_model_constructors import expected_control
    from target_timing_cases import TimingCase
    from uuid import uuid4
    monkeypatch.setattr(TimingCase, 'native_directory', lambda self: root)
    q = tmp_path / 'qualified.json'
    timing.write_json(q, qualified)
    q_sha = timing.sha256(q)
    owner = tmp_path / 'owner.json'
    from memory_pilot import operand_identity
    binding = operand_identity(case)
    e = dict(native_business=root/'business.json', native_submission=tmp_path/'recorder.json',
             native_verified=tmp_path/'verified.json', qualification=q, qualification_submission=owner)
    released = dict(freeze_released=True, owner_exit_code=0, terminal=dict(phase='Succeeded'))
    timing.write_json(e['native_submission'], dict(**binding, **released, marker=case.native_marker,
        cloud_directory=str(root), local_report=str(e['native_business']), verified_path=str(e['native_verified'])))
    timing.write_json(e['native_verified'], dict(**binding, passed=True, business_sha256=timing.sha256(e['native_business'])))
    producer = {k:str(e[k]) for k in ('native_submission','native_verified','native_business')}
    timing.write_json(owner, dict(**binding, **released, qualification_sha256=q_sha, marker=case.operand_marker,
                                 **producer, source_sha256={p:timing.sha256(p) for p in producer.values()}))
    monkeypatch.setattr(TimingCase, 'evidence', lambda self: e)
    source = root / 'samples/audit' / f'rank{rank}.json'
    receipt.update(qualification_sha256=q_sha, source_sha256={str(source):timing.sha256(source), str(q):q_sha})
    (tmp_path/'audit').mkdir()
    timing.write_json(tmp_path/'audit'/f'rank{rank}.json', audit)
    argv = iter(training_arguments(case, None))
    resolved = {}
    flag = next(argv, None)
    while flag:
        value = next(argv, None)
        if value is None or value.startswith('--'):
            resolved[flag], flag = True, value
        else:
            resolved[flag], flag = value, next(argv, None)
    device = 'GPU-' + str(uuid4())
    receipt['fit_memory'] = dict(**header(case), case=case.name, rank=rank, pilot_steps=2, device_uuid=device,
            device_name='fixture H800', attention_setting=dict(environment='1', torch_deterministic=False), configuration=expected_control(case), arguments=resolved, errors=[],
            completed_steps=2, ordinal=1, board_samples=1, start_ns=1, first_sample_ns=2, last_sample_ns=2,
            end_ns=3, allocated_peak_bytes=1, reserved_peak_bytes=2, board_peak_bytes=3, capacity_bytes=3)
    timing.write_json(tmp_path/'business.json', receipt)
    row = dict(**header(case), mode='memory-pilot', repetition=0, rank=rank, directory=str(tmp_path), profile=None)
    assert validate_child(case, row, 0, {device})['verdict'] == 'fit'
    receipt['fit_memory']['capacity_bytes'] = 2
    timing.write_json(tmp_path/'business.json', receipt)
    assert validate_child(case, row, 0, {device})['verdict'] == 'nonfit'
    old = replace(case, memory_marker=None)
    old_row = dict(mode='strict', repetition=0, rank=rank, directory=str(tmp_path), profile=None)
    with pytest.raises(ValueError, match='Foreign strict fit protocol'):
        validate_child(old, old_row, 0, {device})
    timing.write_json(tmp_path/'business.json', {k:v for k,v in receipt.items() if k != 'receipt_version'})
    with pytest.raises(ValueError, match='purpose, version or marker'):
        validate_child(case, row, 0, {device})
    timing.write_json(tmp_path/'business.json', receipt)
    timing.write_json(owner, {})
    with pytest.raises(ValueError, match='not the released CPU'):
        validate_child(case, row, 0, {device})


@pytest.mark.parametrize('fault,reason', [('missing-step','all native steps|incomplete run'),
        ('missing-forward','all native boundaries|missing training parent'), ('missing-backward','all native boundaries|missing training parent'),
        ('skip-update','model_weights_after_optimizer|incomplete work'), ('skip-inner','incomplete optimizer dispatch'), ('nan-grad','Non-finite'),
        ('nan-loss','Non-finite'), ('inf-weight','Non-finite'), ('forward-value','required memory-pilot boundary')])
def test_memory_pilot_refuses_incomplete_or_nonfinite(memory_case, fault, reason):
    from memory_pilot import MemoryPilot
    case, root, audits, qualified = memory_case
    rank = case.world-1
    with pytest.raises(ValueError, match=reason):
        exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=MemoryPilot(), fault=fault)


@pytest.mark.parametrize('fault,reason', [('group','unexpected group'), ('round','expected'), ('peer','peer|expected'),
        ('dtype','expected'), ('shape','expected'), ('kv','defined local send differs'), ('second-saved-kv','defined local send differs'), ('no-wait','unused record'),
        ('early-consume','consumer has no copy completion event')])
def test_memory_context_refusals(fault, reason, pp4_memory_cp2):
    from memory_pilot import MemoryPilot
    case, root, audits, qualified = pp4_memory_cp2
    rank = case.world-1
    with pytest.raises(ValueError, match=reason):
        exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=MemoryPilot(), fault=fault)


@pytest.fixture(scope='module')
def pp4_memory_cp2(tmp_path_factory):
    case, root, business, audits = capture_case(tmp_path_factory, 2, 2, 'cpu-wires')
    return case, root, audits, qualify_capture(case, root, business, 32, ())


def test_memory_receiver_checks_even_undefined_wire_bytes(pp4_memory_cp2):
    from memory_pilot import MemoryPilot
    case, root, audits, qualified = pp4_memory_cp2
    rank = 0
    row = next(r for r in audits[rank]['steps'][0]['context_exchanges'] if r['endpoint']['role'] == 'dkv'
               and r['endpoint']['comm_func'] == 'irecv')
    path = root/'samples/audit/context'/wire.block_name(row['endpoint'])
    data = path.read_bytes()
    corrupted = bytearray(data)
    # One bit in the odd sender's undefined K-gradient half; local-send diagnostics
    # intentionally ignore it, but the receiver must consume the original wire.
    torch.frombuffer(corrupted, dtype=torch.int16).view(2, *row['layout']['k'])[0,1,0,0,0,0] ^= 1
    try:
        path.write_bytes(corrupted)
        with pytest.raises(ValueError, match='changed wire bytes'):
            exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=MemoryPilot())
    finally:
        path.write_bytes(data)


def test_memory_pilot_preserves_strict_staging_and_device_copy_work(pp4_memory_cp2, monkeypatch):
    import context_operand_runtime as runtime
    import dense_reduction_replay as reductions
    import target_dense_replay as pipeline
    from functools import wraps
    from memory_pilot import MemoryPilot
    from replay_costs import ReplayCosts
    case, root, audits, qualified = pp4_memory_cp2
    rank = case.world - 1
    observed = []
    def watch(module, name, index):
        original = getattr(module, name)
        @wraps(original)
        def count(*args, **kw):
            value = args[index]
            extent = value.nbytes if torch.is_tensor(value) else len(value)
            observed.append((name, extent))
            return original(*args, **kw)
        monkeypatch.setattr(module, name, count)
    for module, name, idx in ((runtime.ContextOperands, 'stage', 1), (runtime, 'ordered_copy', 0),
                              (runtime, 'cpu_block', 0), (pipeline, 'copy_pipeline', 0),
                              (reductions, 'local_snapshot', 0), (reductions, 'reconstruction_snapshot', 0),
                              (reductions, 'to_replay_device', 0)):
        watch(module, name, idx)
    # Same strict-cost hooks are installed on both; use the production CP/PP restore path.
    # The fixture's post-run formal inspector is inapplicable to two-step evidence.
    exercise_rank(case, root, rank, audits[rank], qualified, costs=ReplayCosts(rank, None, None))
    expected, observed[:] = observed.copy(), []
    exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=MemoryPilot(), fault='gradient',
                  costs=ReplayCosts(rank, None, None))
    assert observed == expected and len({name for name, size in observed}) == 7


def test_memory_reduction_vouches_for_recorded_peer_bytes(pp4_memory_cp2):
    from memory_pilot import MemoryPilot
    case, root, audits, qualified = pp4_memory_cp2
    rank = case.world - 1
    peer = rank ^ 1
    path = root/f'samples/audit/reductions/rank{peer}/step0/collective0.pt'
    data = path.read_bytes()
    operand = torch.load(path, weights_only=True)
    operand['input'].add_(1)
    try:
        torch.save(operand, path)
        with pytest.raises(ValueError, match='Changed qualified reduction operand'):
            exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=MemoryPilot(), fault='gradient')
    finally:
        path.write_bytes(data)
