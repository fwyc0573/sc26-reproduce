"""Scaled CPU operands for the full-depth PP4 route. Neither fixture is a released recording."""
from collections import Counter
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import json
import os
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


def exercise_rank(case, root, rank, reference=None, qualification=None, *, memory_pilot=None, fault=None, costs=None, raw_audit=False):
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
    model.decoder = NS(layers=[NS(self_attention=NS(core_attention=NS(deterministic=case.attention_deterministic))) for _ in range(8)])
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

    optimizer = Optimizer(model.parameters(), lr=0.125 if case.is_memory_pilot else 0.0, momentum=0.9)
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
        if case.is_memory_pilot:
            # Native fixture's local gradient is zero at the starting weight. A small
            # replay perturbation now travels through an actual group sum and SGD update.
            dist.all_reduce(weight.grad, group=group)
        for pg, local in ((world, torch.tensor([rank], dtype=torch.int32)), (pp, scalars[stage:stage+1].clone())):
            dist.all_reduce(local, group=pg)
            assert local.item() == sums[pg]

    def reduce(tensor, op, group, async_op):
        if not strict:
            if tensor.shape == (2,) and case.is_memory_pilot:
                # The loss stage returns the actual reduced numerator / token count.
                tensor[0] = sum((1 + ordinal + mb + j) * 2**(stage+1) for j in range(case.cp))
                tensor[1] = case.cp
            else:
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
        if fault == 'signed-zero' and phase == 'forward':
            sent[-1] = -0.0
        if fault == 'undefined-send' and rank % 2 and phase == 'backward' and i == 1:
            sent[7] = 11  # Inside the unwritten K half of this odd sender's dKV.
        if fault == 'second-saved-kv' and ordinal == 1 and mb == inv == 0 and saved_round:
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
            deterministic = ctx.deterministic = case.attention_deterministic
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
        def gradient_value(j):
            return 0 if fault == 'zero-pp' and j == 0 else 19 + j + ordinal + rank % case.cp
        for mb in range(case.microbatches - int(fault == "missing-forward")):
            activation = torch.tensor([float(1 + ordinal + mb + rank % case.cp)]) * 2**stage
            gradient = torch.tensor([float(gradient_value(mb))]) * 2**(case.pp-stage-1)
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
        if case.is_memory_pilot:
            nominal = sum((1+ordinal+j+rank%case.cp)*gradient_value(j)*2**(case.pp-1)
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
        if not last:
            return ({},)
        loss = output.detach().sum()
        if case.is_memory_pilot:
            reduced = torch.stack((loss, torch.ones_like(loss)))
            dist.all_reduce(reduced, group=group)
            loss = reduced[0] / reduced[1]
        return ({'loss': torch.tensor(float('nan')) if fault == 'nan-loss' else loss},)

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
    if raw_audit:
        return report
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
                assert actual['context_local_sends'] == [{k: e[k] for k in ('endpoint', 'raw_sha256', 'defined_sha256')
                    if k != 'defined_sha256' or (case.requires_attention_readback and case.pilot_steps is not None)}
                    for e in expected['context_exchanges'] if e['endpoint']['comm_func'] == 'isend']
    return report


@pytest.fixture(scope='module', params=((1, None), (2, None), (1, 2)), ids=('cp1', 'cp2', 'cp1-pilot2'))
def captured(request, tmp_path_factory):
    return capture_case(tmp_path_factory, *request.param)


def capture_case(tmp_path_factory, cp, steps, memory_marker=None, *, fault=None, deterministic=False):
    name = f'dense_te_cp{cp}_s4096_pp4' + ('_det' if deterministic else '')
    case = get_case(name).operand_window(steps, memory_marker=memory_marker)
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
        from memory_pilot import header
        business.update(header(case), native_directory=str(root))
    from probe_target_model_constructors import attention_setting
    business['attention_setting'] = attention_setting()
    if case.cp > 1:
        packages = Path(timing.PYTHON).parents[1] / 'lib/python3.12/site-packages'
        business.update(context_registration=wire.protocol(case).registration,
            context_source_sha256={str(p):timing.sha256(p) for p in wire.source_paths(case,timing.TARGET,packages)})
    audits = []
    for rank in range(case.world):
        audit = exercise_rank(case,root,rank,fault=fault)
        path = root / 'samples/audit' / f'rank{rank}.json'
        audits.append(audit)
        business['ranks'].append(dict(rank=rank, report=str(path), report_sha256=timing.sha256(path),
            attention_setting=audit['attention_setting'], steps=[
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
    with patch.dict(os.environ, NVTE_ALLOW_NONDETERMINISTIC_ALGO='1'):
        case, root, business, audits = capture_case(tmp_path_factory, request.param, 2, 'cpu-test')
        yield case, root, audits, qualify_capture(case, root, business, 32, ())


def replay_receipt(case, rank, qualified, comparison):
    from memory_pilot import header
    receipt = dict(**header(case), case=case.name, rank=rank, pilot_steps=2, passed=True, execution_completed=True,
                   qualification_sha256='qualified', pipeline_receives=case.steps*case.pipeline_receives_per_step(rank),
                   memory_comparison=comparison, recorded_state_steps=2)
    if case.context_operands:
        receipt['context_manifest_sha256'] = wire.seal(qualified['context_manifest'])
    return receipt


def publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch, *, write_business=True):
    from memory_pilot import header
    # Drive the actual fit reader through the measured-child boundary using these real
    # fixture audits. Only the device observation and platform release are synthetic.
    from probe_target_model_constructors import expected_control
    from target_timing_cases import TimingCase
    from uuid import uuid4
    monkeypatch.setattr(TimingCase, 'native_directory', lambda self: root)
    q = tmp_path / 'qualified.json'
    timing.write_json(q, qualified)
    q_sha = timing.sha256(q)
    owner = tmp_path / 'owner.json'
    e = dict(native_business=root/'business.json', native_submission=tmp_path/'recorder.json',
             native_verified=tmp_path/'verified.json', qualification=q, qualification_submission=owner)
    released = dict(freeze_released=True, owner_exit_code=0, terminal=dict(phase='Succeeded'))
    if case.is_memory_pilot:
        from memory_pilot import operand_identity
        binding = operand_identity(case)
        timing.write_json(e['native_submission'], dict(**binding, **released, marker=case.native_marker,
            receipt_path=str(e['native_submission']), source_release_evidence={'job': 'fixture-recorder'},
            cloud_directory=str(root), local_report=str(e['native_business']), verified_path=str(e['native_verified'])))
        timing.write_json(e['native_verified'], dict(**binding, passed=True, release_evidence={'job': 'fixture-recorder'}, business_sha256=timing.sha256(e['native_business'])))
        producer = {k:str(e[k]) for k in ('native_submission','native_verified','native_business')}
        timing.write_json(owner, dict(**binding, **released, qualification_sha256=q_sha, marker=case.operand_marker,
                                     qualification_report=str(q), qualification_submission=str(owner), **producer, source_sha256={p:timing.sha256(p) for p in producer.values()}))
    else:
        timing.write_json(owner, dict(case=case.name, pilot_steps=case.steps, qualification_sha256=q_sha, **released))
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
    protocol = header(case) if case.is_memory_pilot else {}
    receipt['fit_memory'] = dict(**protocol, case=case.name, rank=rank, pilot_steps=2, device_uuid=device,
            device_name='fixture H800', configuration=expected_control(case), arguments=resolved, errors=[],
            completed_steps=2, ordinal=1, board_samples=1, start_ns=1, first_sample_ns=2, last_sample_ns=2,
            end_ns=3, allocated_peak_bytes=1, reserved_peak_bytes=2, board_peak_bytes=3, capacity_bytes=3)
    if case.requires_attention_readback:
        receipt['fit_memory']['attention_setting'] = dict(environment=case.attention_environment, torch_deterministic=False)
    if write_business:
        timing.write_json(tmp_path/'business.json', receipt)
    row = dict(**protocol, mode='memory-pilot' if case.is_memory_pilot else 'strict', repetition=0, rank=rank, directory=str(tmp_path), profile=None)
    return row, device, owner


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
    receipt = replay_receipt(case, rank, qualified, comparison)
    read_memory(case, rank, receipt, audit, audits[rank], qualified, 'qualified')
    for change in ({'purpose':'strict'}, {'receipt_version':2}, {'memory_marker':'old'}):
        with pytest.raises(ValueError, match='purpose, version or marker'):
            read_memory(case, rank, receipt | change, audit, audits[rank], qualified, 'qualified')
    for formal in (lambda: strict_content(case, rank, receipt), lambda: timing.validate_capture(receipt, {}, [])):
        with pytest.raises(ValueError, match='memory pilot is not formal evidence'):
            formal()

    from run_fit_screen_child import validate_child
    row, device, owner = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch)
    assert validate_child(case, row, 0, {device})['verdict'] == 'fit'
    receipt['fit_memory']['capacity_bytes'] = 2
    timing.write_json(tmp_path/'business.json', receipt)
    assert validate_child(case, row, 0, {device})['verdict'] == 'nonfit'
    old = replace(case, memory_marker=None, operand_purpose=None)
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
        ('missing-forward','local collective input differs from native'), ('missing-backward','all native boundaries|missing training parent'),
        ('skip-update','Reduction at a different work boundary'), ('skip-inner','incomplete optimizer dispatch'), ('nan-grad','Non-finite'),
        ('nan-loss','Non-finite'), ('inf-weight','Non-finite'), ('forward-value','local collective input differs from native')])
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
    with patch.dict(os.environ, NVTE_ALLOW_NONDETERMINISTIC_ALGO='1'):
        case, root, business, audits = capture_case(tmp_path_factory, 2, 2, 'cpu-wires')
        yield case, root, audits, qualify_capture(case, root, business, 32, ())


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
    pilot = MemoryPilot()
    exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=pilot, fault='gradient',
                  costs=ReplayCosts(rank, None, None, diagnose=pilot.diagnose))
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


def test_reader_requires_both_inner_dispatches(memory_case, tmp_path, monkeypatch):
    from memory_pilot import MemoryPilot
    from run_fit_screen_child import validate_child
    case, root, audits, qualified = memory_case
    rank = case.world - 1
    # Outer optimizer, norm, scheduler, both snapshots and training all succeed.
    audit = exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=MemoryPilot(),
                          fault='skip-inner', raw_audit=True)
    assert audit['execution_completed'] and [s['updated_parameters'] for s in audit['steps']] == [['0.weight'], []]
    assert all(s['optimizer']['update_successful'] for s in audit['steps'])
    receipt = replay_receipt(case, rank, qualified, None)
    row, device, _ = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='step 1: incomplete optimizer dispatch'):
        validate_child(case, row, 0, {device})


@pytest.mark.parametrize('staged', [0., -.125, .125], ids=['omit', 'wrong', 'correct'])
def test_reader_requires_live_local_plus_qualified_peer(pp4_memory_cp2, tmp_path, monkeypatch, staged):
    import dense_reduction_replay as red
    from memory_pilot import MemoryPilot, compare_memory
    from run_fit_screen_child import validate_child
    case, root, audits, qualified = pp4_memory_cp2
    rank = case.world - 1
    original = red.to_replay_device
    seen = []

    def stage(value, device):
        if value.shape == (1,) and value.dtype == torch.float32 and value.item() == .125:
            seen.append(value.item())
            return torch.full_like(value, staged, device=device)
        return original(value, device)

    monkeypatch.setattr(red, 'to_replay_device', stage)
    audit = exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=MemoryPilot(),
                          fault='gradient', raw_audit=True)
    assert seen == [.125, .125] and audit['execution_completed']
    for step in audit['steps']:
        record = step['memory_reductions'][0]
        assert record['input_difference']['example']['actual'] == -.109375
        assert record['output_difference']['example']['actual'] == -.109375 + staged
        assert record['live_result_matches'] == (staged == .125)
    comparison = compare_memory(audits[rank], audit, case) if staged == .125 else None
    receipt = replay_receipt(case, rank, qualified, comparison)
    row, device, _ = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch)
    if staged == .125:
        assert validate_child(case, row, 0, {device})['verdict'] == 'fit'
    else:
        with pytest.raises(ValueError, match='incomplete memory reduction evidence'):
            validate_child(case, row, 0, {device})


@pytest.mark.parametrize('fault', ['swap-pp', 'missing-pp-post', 'pp-buffer', None])
def test_interior_pp_post_to_consumption(memory_case, tmp_path, monkeypatch, fault):
    from memory_pilot import MemoryPilot, header
    from run_fit_screen_child import validate_child
    case, root, audits, qualified = memory_case
    rank = case.cp  # both PP neighbors, in the selected set
    if fault:
        with pytest.raises(ValueError, match='Missing pipeline post|post and schedule buffer differ'):
            exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=MemoryPilot(), fault=fault)
        row = dict(**header(case), mode='memory-pilot', repetition=0, rank=rank, directory=str(tmp_path), profile=None)
        assert validate_child(case, row, 1, set())['verdict'] == 'unverified'
        return
    audit, comparison = exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=MemoryPilot())
    assert all(len(s['pipeline_posts']) == 4 * case.microbatches for s in audit['steps'])
    receipt = replay_receipt(case, rank, qualified, comparison)
    row, device, _ = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch)
    assert validate_child(case, row, 0, {device})['verdict'] == 'fit'  # zero gradient; no weight change required
    audit['steps'][1]['pipeline_posts'].pop()
    timing.write_json(tmp_path/'audit'/f'rank{rank}.json', audit)
    with pytest.raises(ValueError, match='Missing pipeline post'):
        validate_child(case, row, 0, {device})


def test_pinned_pp_posts_on_fake_backend(monkeypatch):
    from megatron.core import parallel_state
    from megatron.core.pipeline_parallel.p2p_communication import _batched_p2p_ops, _p2p_ops
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from memory_pilot_work import PipelinePosts
    case = get_case('dense_te_cp1_s4096_pp4')
    dist = torch.distributed
    dist.init_process_group('fake', store=FakeStore(), rank=1, world_size=4)
    try:
        group = dist.new_group([0, 1, 2, 3])
        monkeypatch.setattr(parallel_state, 'get_pipeline_model_parallel_group', lambda: group)
        for post in (_batched_p2p_ops, _p2p_ops):
            witness = PipelinePosts(case, 1)
            sent, backing = torch.ones(1), torch.zeros(3)
            received = backing[1:2]
            with witness.installed():
                witness.schedule('output', sent, 0)
                works = post(tensor_send_prev=None, tensor_recv_prev=received, tensor_send_next=sent,
                             tensor_recv_next=None, group=group, prev_pipeline_rank=0, next_pipeline_rank=2)
                for work in works.values() if isinstance(works, dict) else works:
                    assert isinstance(work, dist.Work) and work.wait()
                witness.schedule('input', received, 0)
            assert {(r['field'], r['direction'], r['peer']) for r in witness.records} == {
                ('input', 'irecv', 0), ('output', 'isend', 2)}
            assert received.storage_offset() == 1 and received.untyped_storage().data_ptr() == backing.data_ptr()
    finally:
        dist.destroy_process_group()


def test_optional_pp_reread_finishes_training(memory_case, tmp_path, monkeypatch):
    import target_dense_replay as pp
    from memory_pilot import MemoryPilot
    from run_fit_screen_child import validate_child
    case, root, audits, qualified = memory_case
    rank, pilot = case.world - 1, MemoryPilot()
    original = pp.load_pipeline
    broken = f'grad_to_rank{rank-case.cp}_iter1_mb0.pt'

    def read(path):
        if path.name == broken:
            raise OSError('injected optional PP reread')
        return original(path)

    monkeypatch.setattr(pp, 'load_pipeline', read)
    audit = exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=pilot, fault='gradient', raw_audit=True)
    assert audit['execution_completed'] and [s['updated_parameters'] for s in audit['steps']] == [['0.weight']] * 2
    assert audit['observer_errors'] == ['OSError: injected optional PP reread']
    observer = {'errors': []}
    comparison = pilot.finish(audits[rank], audit, case, observer)
    receipt = replay_receipt(case, rank, qualified, comparison)
    row, device, _ = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch)
    receipt['passed'] = False
    receipt['fit_memory'].update(observer)
    timing.write_json(tmp_path/'business.json', receipt)
    result = validate_child(case, row, 0, {device})
    assert result['verdict'] == 'unverified' and 'injected optional PP reread' in result['reason']
    # The same exception on a required incoming operand must propagate out of training.
    broken = f'activation_to_rank{rank}_iter1_mb0.pt'
    with pytest.raises(OSError, match='injected optional PP reread'):
        exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=MemoryPilot(), fault='gradient')
    assert validate_child(case, row, 1, {device})['verdict'] == 'unverified'


def test_reader_checks_self_consistent_differences(memory_case, tmp_path, monkeypatch):
    from copy import deepcopy
    from memory_pilot import MemoryPilot
    from run_fit_screen_child import validate_child
    case, root, audits, qualified = memory_case
    rank = case.world - 1
    original, summary = exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=MemoryPilot(), fault='gradient')
    receipt = replay_receipt(case, rank, qualified, summary)
    row, device, _ = publish_child(case, root, rank, qualified, receipt, original, tmp_path, monkeypatch)
    assert validate_child(case, row, 0, {device})['verdict'] == 'fit'
    def refused(reason):
        # The candidate AND its summary carry the mutation. The qualification is immutable.
        timing.write_json(tmp_path/'business.json', receipt | {'memory_comparison': comparison})
        timing.write_json(tmp_path/'audit'/f'rank{rank}.json', audit)
        with pytest.raises(ValueError, match=reason):
            validate_child(case, row, 0, {device})

    for fault in ('integer', 'role', 'shape', 'bool-shape', 'dtype', 'count', 'maximum', 'index', 'digest',
                  'loss-denominator', 'loss-index', 'scalar', 'loss-key', 'state-sha', 'missing-stat', 'step-zero-forward'):
        audit, comparison = deepcopy((original, summary))
        step, projected = audit['steps'][1], comparison['steps'][1]
        reductions = projected['reductions'] = step['memory_reductions']
        gradient = reductions[0]
        if fault == 'integer':
            control = next(r for r in reductions if r['dtype'] == 'torch.int32')
            for side in ('input', 'output'):
                control[side+'_sha256'] = '1'*64
                control[side+'_difference'] = dict(gradient['input_difference'], dtype='torch.int32')
            reason = 'Forbidden difference'
        elif fault in ('shape', 'bool-shape', 'dtype', 'role'):
            gradient['shape' if fault == 'bool-shape' else fault] = {
                'shape': [2], 'bool-shape': [True], 'dtype': 'torch.float64', 'role': 'control'}[fault]
            reason = 'layout differs from qualification'
        elif fault in ('count', 'maximum', 'index', 'missing-stat'):
            stat = gradient['input_difference']
            if fault == 'count': stat['differing_elements'] = 2
            if fault == 'maximum': stat['max_abs'] = -1
            if fault == 'index': stat['example']['index'] = [4]
            if fault == 'missing-stat': del stat['max_rel']
            reason = 'Invalid difference|statistic layout'
        elif fault == 'digest':
            gradient['input_sha256'] = 'not-a-digest'
            reason = 'invalid digest'
        elif fault in ('loss-denominator', 'loss-index'):
            r = next(r for r in reductions if r['role'] == 'loss')
            if fault == 'loss-denominator':
                r['output_protected_sha256'] = '3'*64
                reason = 'Protected reduction lane'
            else:
                r['output_difference']['example']['index'] = [1]
                reason = 'Invalid difference count or example'
        elif fault in ('scalar', 'loss-key'):
            step['memory_loss'] = projected['loss'] = {'loss' if fault == 'scalar' else 'other': 457.25}
            reason = 'loss .*returned boundary'
        elif fault == 'state-sha':
            d = next(d for d in projected['state_differences'] if d['path'][0] == 'post_dp_grads')
            step['post_dp_grads'][0]['sha256'] = d['observed'] = 'not-a-digest'
            reason = 'Invalid tensor digest'
        else:
            step0 = audit['steps'][0]
            step0['pipeline'][0]['output']['sha256'] = '3'*64
            comparison['steps'][0]['state_differences'].append(dict(path=['pipeline', 0, 'output', 'sha256'],
                reference=original['steps'][0]['pipeline'][0]['output']['sha256'], observed='3'*64,
                basis='recorded tensor identity', shape=[1], dtype='torch.float32'))
            reason = 'required memory-pilot boundary differs'
        refused(reason)
    if case.context_operands:
        audit, comparison = deepcopy((original, summary))
        sends = comparison['steps'][1]['context_sends'] = audit['steps'][1]['context_local_sends']
        saved = next(r for r in sends if (r['endpoint']['pass'], r['endpoint']['round']) == ('backward', 0))
        saved.update(raw_sha256='1'*64, defined_sha256='2'*64,
                     defined_difference=deepcopy(next(r['defined_difference'] for r in sends if 'defined_difference' in r)))
        refused('Forbidden or missing context difference')


def test_recorder_attention_readback_is_qualified(memory_case, tmp_path, monkeypatch):
    from copy import deepcopy
    from memory_pilot import MemoryPilot
    from probe_target_model_constructors import attention_setting, check_attention
    from run_fit_screen_child import validate_child
    case, root, audits, qualified = memory_case
    business = json.loads((root/'business.json').read_bytes())
    rank = case.world - 1
    readback = audits[rank]['attention_setting']
    assert readback == qualified['attention_settings'][rank] == {'environment':'1','torch_deterministic':False,'modules':[False]*8}
    for fault in ('startup', 'rank-env', 'rank-module'):
        recorded = deepcopy(business)
        if fault == 'startup':
            recorded['attention_setting']['environment'] = '0'
        else:
            audit = deepcopy(audits[rank])
            if fault == 'rank-env': audit['attention_setting']['environment'] = '0'
            else: audit['attention_setting']['modules'][2] = True
            # A fresh, hash-bound rank readback, not a corrupt audit checksum.
            path = root/f'fixture-{fault}.json'
            timing.write_json(path, audit)
            recorded['ranks'][rank].update(report=str(path), report_sha256=timing.sha256(path))
        with pytest.raises(ValueError, match='Attention environment|Resolved attention modules'):
            qualify_capture(case, root, recorded, 32, ())
    audit, comparison = exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=MemoryPilot(), fault='gradient')
    audit['attention_setting']['modules'][0] = True
    receipt = replay_receipt(case, rank, qualified, comparison)
    row, device, _ = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='Resolved attention modules'):
        validate_child(case, row, 0, {device})
    # This exercises the same readback contract with the opposite declaration, without registering a case.
    opposite = replace(case, operand_purpose=None, memory_marker=None, attention_deterministic=True)
    assert opposite.requires_attention_readback and not opposite.is_memory_pilot
    monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', opposite.attention_environment)
    module = NS(self_attention=NS(core_attention=NS(deterministic=True)))
    setting = attention_setting(NS(decoder=NS(layers=[module] * 8)))
    check_attention(opposite, setting)
    with pytest.raises(ValueError, match='Attention environment'):
        check_attention(case, setting)


def test_installed_fused_adam_dispatch_tracks_main_params(monkeypatch):
    from transformer_engine.pytorch.optimizers import FusedAdam
    from memory_pilot_work import optimizer_dispatch
    from memory_pilot import MemoryPilot
    models = [torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16)) for _ in range(2)]
    mains = [torch.nn.Parameter(p.detach().float()) for p in models]
    # Exercise the installed optimizer's group/gradient selection and MultiTensorApply on CPU.
    # Substitute only its CUDA-only constructor scratch and terminal fused kernel.
    tensor = torch.tensor
    with patch.object(torch, 'tensor', lambda *a, **kw: tensor(*a, **(kw | {'device':'cpu'}))):
        inner = FusedAdam(mains)
    calls = []
    def kernel(chunk, overflow, lists, *hyperparameters):
        calls.append([t.data_ptr() for t in lists[1]])
    monkeypatch.setattr(inner, 'multi_tensor_adam', kernel)
    child = NS(optimizer=inner, float16_groups=[models], fp32_from_float16_groups=[mains])
    pilot = MemoryPilot()
    for grads, expected in (([True, True], ['a','b']), ([False, True], ['b']), ([False, False], [])):
        for p, present in zip(mains, grads, strict=True):
            p.grad = torch.zeros_like(p) if present else None
        completed = []
        with optimizer_dispatch(NS(chained_optimizers=[child]), zip(('a','b'), models), completed, pilot.diagnose):
            inner.step()
        assert completed == expected and pilot.observer['errors'] == []
    assert calls == [[p.data_ptr() for p in mains], [mains[1].data_ptr()]] and inner.param_groups[0]['step'] == 3


def test_pp_destination_signed_zero_after_copy(tmp_path_factory, tmp_path, monkeypatch):
    from memory_pilot import MemoryPilot
    from run_fit_screen_child import validate_child
    import target_dense_replay as pp
    monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', '1')
    case, root, business, audits = capture_case(tmp_path_factory, 1, 2, 'pp-zero', fault='zero-pp')
    qualified = qualify_capture(case, root, business, 32, ())
    rank, copy = 1, pp.copy_pipeline
    def change_sign(destination, native):
        copy(destination, native)
        if native.item() == 0:
            destination.neg_()
    monkeypatch.setattr(pp, 'copy_pipeline', change_sign)
    audit = exercise_rank(case, root, rank, audits[rank], qualified, fault='zero-pp', memory_pilot=MemoryPilot(), raw_audit=True)
    assert audit['execution_completed']
    for native, actual in zip(audits[rank]['steps'], audit['steps'], strict=True):
        expected = native['pipeline'][0]['output_gradient']
        observed = actual['pipeline'][0]['output_gradient']
        assert expected == tensor_identity(torch.tensor([0.])) and observed == tensor_identity(torch.tensor([-0.]))
        assert observed['sha256'] == expected['sha256'] and observed['raw_sha256'] != expected['raw_sha256']
    receipt = replay_receipt(case, rank, qualified, None)
    row, device, _ = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='output_gradient destination differs from native wire'):
        validate_child(case, row, 0, {device})


@pytest.mark.parametrize('corrupt', [True, False], ids=['receiver-bit-flip', 'odd-send-only'])
def test_cp_destination_at_consumer_wait(pp4_memory_cp2, tmp_path, monkeypatch, corrupt):
    import context_operand_runtime as runtime
    from memory_pilot import MemoryPilot, compare_memory
    from run_fit_screen_child import validate_child
    case, root, audits, qualified = pp4_memory_cp2
    rank = 0 if corrupt else 7
    original, flips = runtime.ordered_copy, []
    def copy(destination, block, works, io_range, preloaded, exchange, **kw):
        if corrupt and exchange['role'] == 'dkv' and tuple(exchange[k] for k in ('step', 'microbatch', 'invocation')) == (1, 0, 0):
            assert exchange['source_rank'] == 1
            consume = kw['on_consume']
            def change_sign():
                # CopyCompletion has waited the Work (and, on CUDA, its ready event).
                assert destination.view(torch.int16)[7].item() == 0
                destination[7].neg_()
                flips.append(destination.view(torch.int16)[7].item())
                consume()
            kw['on_consume'] = change_sign
        return original(destination, block, works, io_range, preloaded, exchange, **kw)
    monkeypatch.setattr(runtime, 'ordered_copy', copy)
    audit = exercise_rank(case, root, rank, audits[rank], qualified, fault='undefined-send', memory_pilot=MemoryPilot(), raw_audit=True)
    assert audit['execution_completed'] and flips == ([-32768] if corrupt else [])
    if not corrupt:
        assert all(any(s.get('only_undefined_or_signed_zero') for s in step['context_local_sends']) for step in audit['steps'])
    summary = None if corrupt else compare_memory(audits[rank], audit, case)
    receipt = replay_receipt(case, rank, qualified, summary)
    row, device, _ = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch)
    if corrupt:
        with pytest.raises(ValueError, match='CP destination differs from native wire'):
            validate_child(case, row, 0, {device})
    else:
        assert validate_child(case, row, 0, {device})['verdict'] == 'fit'


@pytest.fixture(scope='module')
def pp4_memory_cp1(tmp_path_factory):
    with patch.dict(os.environ, NVTE_ALLOW_NONDETERMINISTIC_ALGO='1'):
        case, root, business, audits = capture_case(tmp_path_factory, 1, 2, 'state-loss')
        yield case, root, audits, qualify_capture(case, root, business, 32, ())


@pytest.mark.parametrize('finite', [False, True], ids=['inf-momentum', 'finite-drift'])
def test_optimizer_state_after_second_update(pp4_memory_cp1, tmp_path, monkeypatch, finite):
    from memory_pilot import MemoryPilot, compare_memory
    from run_fit_screen_child import validate_child
    case, root, audits, qualified = pp4_memory_cp1
    rank, calls, sgd = 3, [], torch.optim.SGD.step
    def update(opt, *args, **kwargs):
        result = sgd(opt, *args, **kwargs)
        calls.append(True)
        if len(calls) == 2:
            p, = opt.param_groups[0]['params']
            opt.state[p]['momentum_buffer'].fill_(3.5 if finite else float('inf'))
        return result
    monkeypatch.setattr(torch.optim.SGD, 'step', update)
    audit = exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=MemoryPilot(), fault='gradient', raw_audit=True)
    assert audit['execution_completed'] and len(calls) == 2
    assert audit['steps'][1]['optimizer_state']['state']['0']['momentum_buffer'] == tensor_identity(torch.tensor([3.5 if finite else float('inf')]))
    if finite:
        comparison = compare_memory(audits[rank], audit, case)
        assert comparison['finite'] and not audit['observer_errors']
    else:
        assert 'Non-finite tensor' in str(audit['observer_errors'])
        with pytest.raises(ValueError, match='Non-finite tensor'):
            compare_memory(audits[rank], audit, case)
        comparison = None
    row, device, _ = publish_child(case, root, rank, qualified, replay_receipt(case, rank, qualified, comparison), audit, tmp_path, monkeypatch)
    assert validate_child(case, row, 0, {device})['verdict'] == ('fit' if finite else 'unverified')


@pytest.mark.parametrize('field,value', [('exp_avg', float('inf')), ('exp_avg_sq', float('nan')),
                                         ('fp32_from_fp16_params', float('inf'))])
def test_adam_and_main_parameter_snapshot_finiteness(field, value, tmp_path):
    from memory_pilot import MemoryPilot
    from target_work_audit import NativeWorkAudit, state_identities
    p = torch.nn.Parameter(torch.tensor([1.]))
    adam = torch.optim.Adam([p]); p.sum().backward(); adam.step()
    state = dict(optimizer=adam.state_dict(), fp32_from_fp16_params=[[p.detach().clone()]])
    leaf = state['fp32_from_fp16_params'][0][0] if field == 'fp32_from_fp16_params' else state['optimizer']['state'][0][field]
    audit, pilot = NativeWorkAudit(None, tmp_path), MemoryPilot()
    with pilot.audit_observers(audit, None):
        before = state_identities(state, audit.inspect_parameter_cpu)
        leaf.add_(0.125)
        assert state_identities(state, audit.inspect_parameter_cpu) != before and not audit.report['observer_errors']
        leaf.fill_(value)
        state_identities(state, audit.inspect_parameter_cpu)
    assert 'Non-finite tensor' in str(audit.report['observer_errors'])


@pytest.mark.parametrize('fault', ['full-digest', 'returned-ratio', 'plausible-distance', 'numerator-only'])
def test_loss_reduction_and_return_are_one_witness(pp4_memory_cp1, tmp_path, monkeypatch, fault):
    from memory_pilot import MemoryPilot
    from run_fit_screen_child import validate_child
    case, root, audits, qualified = pp4_memory_cp1
    rank = 3
    audit, summary = exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=MemoryPilot(), fault='gradient')
    step = audit['steps'][1]
    loss = next(r for r in step['memory_reductions'] if r['role'] == 'loss')
    assert loss['loss_values'] == [79.921875, 1.] and loss['output_difference']['example']['index'] == [0]
    # Mutate both the audit and its projection in the business artifact, as a faulty producer could.
    if fault == 'full-digest':
        loss['output_sha256'] = tensor_identity(torch.tensor([79.921875, 2.]))['sha256']
        reason = 'Full loss reduction digest'
    elif fault == 'returned-ratio':
        step['memory_loss']['loss'] = 457.25
        step['returned_loss']['loss'] = tensor_identity(torch.tensor(457.25))
        diff, = (d for d in summary['steps'][1]['state_differences'] if d['path'][0] == 'returned_loss')
        diff['observed'] = step['returned_loss']['loss']['sha256']
        reason = 'Loss reduction ratio'
    elif fault == 'plausible-distance':
        from tensor_difference import tensor_difference
        loss['output_difference'] = tensor_difference(torch.tensor([70., 1.]), torch.tensor([80., 1.]), bitwise=False)
        reason = 'Loss output difference'
    receipt = replay_receipt(case, rank, qualified, summary)
    row, device, _ = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch)
    if fault == 'numerator-only':
        assert validate_child(case, row, 0, {device})['verdict'] == 'fit'
    else:
        with pytest.raises(ValueError, match=reason):
            validate_child(case, row, 0, {device})


@pytest.mark.parametrize('fault', ['post-load-stat', 'identity-payload', 'required-read', 'healthy'])
def test_cp2_cost_faults_preserve_workload_semantics(pp4_memory_cp2, tmp_path, monkeypatch, fault):
    import dense_reduction_replay as red
    import replay_costs as meter
    import target_dense_replay as pp
    import target_work_audit as state
    from memory_pilot import MemoryPilot
    from run_fit_screen_child import validate_child
    case, root, audits, qualified = pp4_memory_cp2
    rank, pilot = 7, MemoryPilot()
    costs = meter.ReplayCosts(rank, None, None, diagnose=pilot.diagnose)
    sgd, read, stat = torch.optim.SGD.step, pp.load_pipeline, Path.stat
    red_hash, state_hash = red.tensor_identity, state.tensor_identity
    updates, loaded = [], []
    def update(opt, *args, **kwargs):
        assert red.tensor_identity is red_hash and state.tensor_identity is state_hash
        result = sgd(opt, *args, **kwargs)
        updates.append(True)
        return result
    def load(path):
        if fault == 'required-read' and path.name == 'activation_to_rank7_iter1_mb0.pt':
            raise OSError('required activation read')
        tensor = read(path)
        if path.name == 'activation_to_rank7_iter1_mb0.pt':
            loaded.append(path)
        return tensor
    def size(path, *args, **kwargs):
        if fault == 'post-load-stat' and path in loaded:
            raise OSError('optional post-load size')
        return stat(path, *args, **kwargs)
    def fail_count(_):
        raise OSError('optional identity payload')
    monkeypatch.setattr(torch.optim.SGD, 'step', update)
    monkeypatch.setattr(pp, 'load_pipeline', load)
    monkeypatch.setattr(Path, 'stat', size)
    if fault == 'identity-payload':
        monkeypatch.setattr(meter, 'identity_payload', fail_count)
    def run():
        return exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=pilot, costs=costs, raw_audit=True)
    if fault == 'required-read':
        with pytest.raises(OSError, match='required activation read'):
            run()
        assert len(updates) == 1 and not pilot.observer['errors'] and not loaded
        return
    audit = run()
    assert len(updates) == 2 and len(loaded) == 1 and audit['execution_completed']
    errors = audit['observer_errors']
    if fault != 'healthy':
        assert errors and set(errors) == {'OSError: ' + ('optional post-load size' if fault == 'post-load-stat' else 'optional identity payload')}
    observed = {'errors': []}
    comparison = pilot.finish(audits[rank], audit, case, observed)
    receipt = replay_receipt(case, rank, qualified, comparison)
    row, device, _ = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch)
    assert validate_child(case, row, 0, {device})['verdict'] == ('fit' if fault == 'healthy' else 'unverified')


def test_strict_deterministic_attention_binds_each_rank(tmp_path_factory, tmp_path, monkeypatch):
    from copy import deepcopy
    from run_fit_screen_child import validate_child
    from target_dense_fake_work import compare_work, comparison_fields
    monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', '0')
    case, root, business, audits = capture_case(tmp_path_factory, 1, 2, deterministic=True)
    assert case.requires_attention_readback and not case.is_memory_pilot
    qualified = qualify_capture(case, root, business, 32, ())
    rank = 3
    ref = audits[rank]
    audit = exercise_rank(case, root, rank, ref, qualified)
    assert qualified['attention_settings'][rank] == {'environment': '0', 'torch_deterministic': False, 'modules': [True]*8}
    comparison = compare_work(ref, audit, case)
    assert comparison['exact'] and comparison['initial_fields_equal']['attention_setting']
    assert set(comparison['initial_fields_equal']) == set(comparison_fields(case)[0])
    receipt = dict(case=case.name, rank=rank, pilot_steps=2, passed=True, execution_completed=True,
                   comparison=comparison, pipeline_receives=case.steps*case.pipeline_receives_per_step(rank),
                   recorded_state_steps=2, attention_setting=audit['attention_setting'])
    row, device, owner = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch)
    assert validate_child(case, row, 0, {device})['verdict'] == 'fit'
    # Keep the producer's exact summary, env, release and every other field.
    wrong = deepcopy(audit)
    wrong['attention_setting']['modules'] = [False]*8
    with pytest.raises(ValueError, match='Resolved attention modules'):
        compare_work(ref, wrong, case)
    path = tmp_path/'audit'/f'rank{rank}.json'
    timing.write_json(path, wrong)
    with pytest.raises(ValueError, match='Resolved attention modules'):
        validate_child(case, row, 0, {device})
    timing.write_json(path, audit)
    qualified['attention_settings'][rank]['modules'] = [False]*8
    q = case.evidence()['qualification']
    timing.write_json(q, qualified)
    receipt['qualification_sha256'] = timing.sha256(q)
    timing.write_json(owner, json.loads(owner.read_bytes()) | {'qualification_sha256': receipt['qualification_sha256']})
    timing.write_json(tmp_path/'business.json', receipt)
    with pytest.raises(ValueError, match='Wrong qualified attention setting'):
        validate_child(case, row, 0, {device})


def check_strict_release(case, row, device, owner):
    from run_fit_screen_child import observe_child
    release = json.loads(owner.read_bytes())
    assert observe_child(case, row, 0, {device})['verdict'] == 'fit'
    for bad in ({'freeze_released': False}, {'freeze_released': 'false'}, {'freeze_released': 1}, {'owner_exit_code': False}):
        timing.write_json(owner, release | bad)
        assert observe_child(case, row, 0, {device})['verdict'] == 'unverified'
    owner.unlink()
    missing = observe_child(case, row, 0, {device})
    assert missing['verdict'] == 'unverified' and 'Missing qualification release owner' in missing['reason']
    timing.write_json(owner, release)
    return release


def test_strict_fit_recomputes_qualified_audits(tmp_path_factory, tmp_path, monkeypatch):
    from copy import deepcopy
    from run_fit_screen_child import observe_child
    from target_dense_fake_work import compare_work
    monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', '0')
    case, root, business, audits = capture_case(tmp_path_factory, 1, 2, deterministic=True)
    qualified = qualify_capture(case, root, business, 32, ())
    rank = 3
    audit = exercise_rank(case, root, rank, audits[rank], qualified)
    comparison = compare_work(audits[rank], audit, case)
    receipt = dict(case=case.name, rank=rank, pilot_steps=case.steps, passed=True, execution_completed=True,
                   comparison=comparison, pipeline_receives=case.steps*case.pipeline_receives_per_step(rank),
                   recorded_state_steps=case.steps, attention_setting=audit['attention_setting'])
    row, device, owner = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch)
    release = check_strict_release(case, row, device, owner)
    def verdict():
        return observe_child(case, row, 0, {device})['verdict']
    assert verdict() == 'fit'
    path = tmp_path / 'audit' / f'rank{rank}.json'
    for field in ('pre_dp_grads', 'model_weights_after_optimizer'):
        changed = deepcopy(audit)
        changed['steps'][1][field][0].update(sha256='a'*64, raw_sha256='a'*64)
        timing.write_json(path, changed)
        assert verdict() == 'unverified', field
    timing.write_json(path, audit | {'steps': audit['steps'][:1]})
    assert verdict() == 'unverified'
    timing.write_json(path, audit)
    for dest, key in ((comparison['steps'][1]['fields_equal'], 'pre_dp_grads'),
                      (comparison['steps'][1], 'exact'), (comparison['initial_fields_equal'], 'shared_weights')):
        dest[key] = False
        timing.write_json(tmp_path/'business.json', receipt)
        assert verdict() == 'unverified', key
        dest[key] = True
    timing.write_json(tmp_path/'business.json', receipt)
    timing.write_json(owner, release | {'qualification_sha256': '0'*64})
    assert verdict() == 'unverified'
    timing.write_json(owner, release)
    receipt['source_sha256'][str(root / 'samples/audit' / f'rank{rank}.json')] = '0'*64
    timing.write_json(tmp_path/'business.json', receipt)
    assert verdict() == 'unverified'


@pytest.mark.parametrize('fault', ['seal-stat', 'inventory', 'receipt', 'write-cost', 'healthy'])
def test_late_cp2_cost_errors_reach_sealed_verdict(pp4_memory_cp2, tmp_path, monkeypatch, fault):
    import replay_costs as meter
    from memory_pilot import MemoryPilot
    from run_fit_screen_child import validate_child
    from target_dense_fake_work import publish_replay_report
    case, root, audits, qualified = pp4_memory_cp2
    rank, pilot = 7, MemoryPilot()
    costs = meter.ReplayCosts(rank, None, None, diagnose=pilot.diagnose)
    audit = exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=pilot, costs=costs, raw_audit=True)
    receipt = replay_receipt(case, rank, qualified, None)
    row, device, _ = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch, write_business=False)
    receipt['memory_comparison'] = pilot.finish(audits[rank], audit, case, receipt['fit_memory'])
    assert receipt['memory_comparison']['finite'] and not audit['observer_errors']
    paths = list(map(Path, receipt['source_sha256']))
    def fail(*args):
        raise OSError('late cost ' + fault)
    with monkeypatch.context() as mp:
        if fault == 'seal-stat':
            stat = Path.stat
            mp.setattr(Path, 'stat', lambda path, *a, **kw: fail() if path == paths[0] else stat(path, *a, **kw))
        elif fault in ('inventory', 'receipt'):
            mp.setattr(costs, fault, fail)
        elif fault == 'write-cost':
            mp.setattr(meter, 'write_cost', fail)
        publish_replay_report(receipt, tmp_path, paths, audits[rank], case, costs=costs, capture=None, memory_pilot=pilot)
    sealed = json.loads((tmp_path/'business.json').read_bytes())
    verdict = validate_child(case, row, 0, {device})
    if fault == 'healthy':
        assert verdict['verdict'] == 'fit' and sealed['passed']
        assert json.loads((tmp_path/sealed['replay_cost_receipt']).read_bytes())['schema'] == 'strict-replay-memory-cost-v1'
    else:
        assert sealed['execution_completed'] and not sealed['passed'] and sealed['memory_comparison'] is None
        assert verdict['verdict'] == 'unverified' and 'late cost ' + fault in verdict['reason']


@pytest.mark.parametrize('fault', ['between-snapshots', 'input-digest', 'input-distance', 'input-sum', 'numerator-only'])
def test_audited_loss_inputs_bind_reconstruction(memory_case, tmp_path, monkeypatch, fault):
    from dense_reduction_replay import MemoryReductionReplay
    from memory_pilot import MemoryPilot
    from run_fit_screen_child import observe_child
    from tensor_difference import tensor_difference
    case, root, audits, qualified = memory_case
    rank, pilot = case.world - 1, MemoryPilot()
    live_input = MemoryReductionReplay._live_input
    def mutate(self, tensor):
        if self.step == 1 and self.records[self.ordinal]['role'] == 'loss':
            tensor[0].add_(4)
        return live_input(self, tensor)
    if fault == 'between-snapshots':
        monkeypatch.setattr(MemoryReductionReplay, '_live_input', mutate)
    audit = exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=pilot, fault='gradient', raw_audit=True)
    assert audit['execution_completed'] and [s['updated_parameters'] for s in audit['steps']] == [['0.weight']] * 2
    loss = next(r for r in audit['steps'][1]['memory_reductions'] if r['role'] == 'loss')
    assert loss['members'] == ([3] if case.cp == 1 else [6, 7])
    num, denom = loss['input_values']
    assert (num, denom) == ((79.921875, 1.) if case.cp == 1 else (95.90625, 1.))
    native = torch.tensor([loss['input_difference']['example']['reference'], denom])
    if fault == 'input-digest':
        loss['input_sha256'] = tensor_identity(torch.tensor([num, 919.]))['sha256']
    elif fault in ('input-distance', 'input-sum'):
        other = torch.tensor([num + 4, denom])
        loss['input_difference'] = tensor_difference(other, native, bitwise=False)
        if fault == 'input-sum':
            loss.update(input_values=other.tolist(), input_sha256=tensor_identity(other)['sha256'])
    receipt = replay_receipt(case, rank, qualified, pilot.finish(audits[rank], audit, case, pilot.observer))
    row, device, _ = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch)
    result = observe_child(case, row, 0, {device})
    if fault == 'numerator-only':
        assert result['verdict'] == 'fit'
    else:
        reason = {'between-snapshots': 'differs from audited snapshot', 'input-digest': 'Full loss reduction digest',
                  'input-distance': 'Loss input difference', 'input-sum': 'Loss SUM differs'}[fault]
        assert result['verdict'] == 'unverified' and reason in result['reason']


def mock_memory_device(monkeypatch, expected):
    import fit_screen_memory as monitor
    props = NS(name=expected['device_name'], uuid=expected['device_uuid'])
    monkeypatch.setattr(monitor, 'fit_argument_readback', lambda *_: expected['arguments'])
    monkeypatch.setattr(monitor, 'resolved_control', lambda *_: expected['configuration'])
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: props)
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda _: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda _: 1)
    monkeypatch.setattr(torch.cuda, 'max_memory_reserved', lambda _: 2)


@pytest.mark.parametrize('fault', ['before-oom', 'after-oom', 'audit-only', 'witness-only', 'clean-oom', 'required-read'])
def test_nonzero_child_preserves_error_precedence(pp4_memory_cp2, tmp_path, monkeypatch, fault):
    from fit_screen_memory import observe_step
    from megatron.training import training
    from memory_pilot import MemoryPilot
    from replay_costs import ReplayCosts
    from run_fit_screen_child import validate_child
    from target_dense_fake_work import publish_replay_report
    case, root, audits, qualified = pp4_memory_cp2
    rank, pilot = 7, MemoryPilot()
    costs = ReplayCosts(rank, None, None, diagnose=pilot.diagnose)
    receipt = replay_receipt(case, rank, qualified, None)
    receipt.update(passed=False, execution_completed=False)
    row, device, _ = publish_child(case, root, rank, qualified, receipt, {'observer_errors': []}, tmp_path,
                                   monkeypatch, write_business=False)
    mock_memory_device(monkeypatch, receipt['fit_memory'])
    def work():
        if fault == 'required-read':
            return costs.read(tmp_path / 'missing')
        raise torch.cuda.OutOfMemoryError('CUDA out of memory (fixture allocation)')
    def diagnose():
        raise OSError('optional cost')
    monkeypatch.setattr(training, 'train_step', work)
    if fault == 'before-oom':
        costs.observe(diagnose)
    with pytest.raises(FileNotFoundError if fault == 'required-read' else torch.cuda.OutOfMemoryError):
        with observe_step(case, rank, None, None, receipt, tmp_path, errors=pilot.observer['errors']):
            training.train_step()
    assert receipt['fit_memory']['errors'] is pilot.observer['errors']
    witness = tmp_path / f'fit-oom-rank{rank}.json'
    if fault != 'required-read':
        assert json.loads(witness.read_bytes())['errors'] == (['OSError: optional cost'] if fault == 'before-oom' else [])
    else:
        assert not witness.exists()
    if fault == 'witness-only':
        timing.write_json(witness, dict(json.loads(witness.read_bytes()), errors=['OSError: optional cost']))
    if fault == 'after-oom':
        costs.observe(diagnose)
    audit_path = tmp_path / 'audit' / f'rank{rank}.json'
    if fault == 'audit-only':
        timing.write_json(audit_path, {'observer_errors': ['OSError: optional cost']})
    publish_replay_report(receipt, tmp_path, (), audits[rank], case, costs=costs, capture=None, memory_pilot=pilot)
    result = validate_child(case, row, 1, {device})
    business = tmp_path / 'business.json'
    sealed_errors = json.loads(business.read_bytes())['fit_memory']['errors']
    assert sealed_errors == (['OSError: optional cost'] if fault in ('before-oom', 'after-oom') else [])
    assert result['verdict'] == ('nonfit' if fault == 'clean-oom' else 'unverified')
    assert set(result['sources']) == {str(p) for p in (business, audit_path, witness) if p.exists()}
    if fault in ('before-oom', 'after-oom', 'audit-only', 'witness-only'):
        assert 'OSError: optional cost' in result['reason']


@pytest.mark.parametrize('late', ['failure', 'success', 'timeout'])
def test_board_sampler_drained_before_publication(pp4_memory_cp1, tmp_path, monkeypatch, late):
    import threading
    import fit_screen_memory as monitor
    from megatron.training import training
    from memory_pilot import MemoryPilot
    from run_fit_screen_child import validate_child
    from target_dense_fake_work import publish_replay_report
    case, root, audits, qualified = pp4_memory_cp1
    rank, pilot = 3, MemoryPilot()
    audit, summary = exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=pilot, fault='gradient')
    receipt = replay_receipt(case, rank, qualified, summary)
    row, device, _ = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch, write_business=False)
    mock_memory_device(monkeypatch, receipt['fit_memory'])
    polling, drain = threading.Event(), threading.Event()
    reads, calls, samplers = [], [], []
    clock = 10
    def board(_):
        reads.append(1)
        if len(reads) == 1:
            return 2, 10
        try:
            if late != 'success':
                raise OSError('board query failure')
            return 9, 10
        finally:
            polling.set()
            assert drain.wait(5)
    def work():
        nonlocal clock
        calls.append(1)
        if len(calls) == 2:
            assert polling.wait(5)
            clock = 20
    class Sampler(threading.Thread):
        def join(self, timeout=None):
            nonlocal clock
            assert timeout == 6.0
            samplers.append(self)
            clock = 1000  # bounded join latency is outside the workload window
            if late != 'timeout':
                drain.set()
                super().join(timeout)
    monkeypatch.setattr(monitor, 'Thread', Sampler)
    monkeypatch.setattr(monitor, 'monotonic_ns', lambda: clock)
    monkeypatch.setattr(monitor, 'board_read', board)
    monkeypatch.setattr(training, 'train_step', work)
    with monitor.observe_step(case, rank, None, None, receipt, tmp_path, errors=pilot.observer['errors']):
        training.train_step(); training.train_step()
    paths = list(map(Path, receipt['source_sha256']))
    publish_replay_report(receipt, tmp_path, paths, audits[rank], case, costs=None, capture=None, memory_pilot=pilot)
    drain.set()
    thread, = samplers
    threading.Thread.join(thread, timeout=5)
    sealed = json.loads((tmp_path / 'business.json').read_bytes())['fit_memory']
    assert not thread.is_alive() and receipt['fit_memory'] == sealed
    assert sealed['board_samples'] == 1 and sealed['board_peak_bytes'] == 2 and sealed['end_ns'] == 20
    result = validate_child(case, row, 0, {device})
    if late == 'success':
        assert sealed['errors'] == [] and result['verdict'] == 'fit'
    else:
        error = 'OSError: board query failure' if late == 'failure' else 'TimeoutError: board sampler did not stop'
        assert sealed['errors'] == [error] and result['verdict'] == 'unverified' and error in result['reason']


@pytest.mark.parametrize('fault', ['enter', 'exit', 'exit-missing'])
def test_source_hook_bracket_preserves_required_work(pp4_memory_cp2, tmp_path, monkeypatch, fault):
    from contextlib import contextmanager
    from memory_pilot import MemoryPilot
    from replay_costs import ReplayCosts
    from run_fit_screen_child import validate_child
    from target_dense_fake_work import publish_replay_report
    case, root, audits, qualified = pp4_memory_cp2
    rank, pilot = 7, MemoryPilot()
    costs = ReplayCosts(rank, None, None, diagnose=pilot.diagnose)
    path = tmp_path / ('missing' if fault == 'exit-missing' else 'source')
    if fault != 'exit-missing':
        path.write_bytes(b'qualified')
    from hashlib import sha256
    expected = sha256(b'qualified').hexdigest()
    hashed, original_sha, patch_object = [], timing.sha256, patch.object
    def required_read(source):
        hashed.append(source)
        return original_sha(source)
    @contextmanager
    def instrument(module, name, fn):
        assert (module, name) == (timing, 'sha256')
        if fault == 'enter':
            raise OSError('source hook entry')
        with patch_object(module, name, fn):
            yield
        raise OSError('source hook exit')
    with monkeypatch.context() as mp:
        mp.setattr(timing, 'sha256', required_read)
        mp.setattr(patch, 'object', instrument)
        with pytest.raises(FileNotFoundError) if fault == 'exit-missing' else nullcontext():
            with costs.bracket(costs.sources):
                assert timing.sha256(path) == expected
    assert hashed == [path]
    error = 'OSError: source hook ' + ('entry' if fault == 'enter' else 'exit')
    assert pilot.observer['errors'] == [error]
    if fault == 'exit-missing':
        return
    audit = exercise_rank(case, root, rank, audits[rank], qualified, memory_pilot=pilot, costs=costs, raw_audit=True)
    assert audit['execution_completed'] and [s['updated_parameters'] for s in audit['steps']] == [['0.weight']] * 2
    receipt = replay_receipt(case, rank, qualified, None)
    row, device, _ = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch, write_business=False)
    receipt['memory_comparison'] = pilot.finish(audits[rank], audit, case, receipt['fit_memory'])
    paths = list(map(Path, receipt['source_sha256']))
    publish_replay_report(receipt, tmp_path, paths, audits[rank], case, costs=costs, capture=None, memory_pilot=pilot)
    result = validate_child(case, row, 0, {device})
    assert result['verdict'] == 'unverified' and error in result['reason']


def test_marked_setup_publishes_diagnostics_before_pretrain(tmp_path, monkeypatch):
    from contextlib import contextmanager
    import target_dense_fake_work as replay
    from replay_costs import ReplayCosts
    from run_fit_screen_child import validate_child
    from memory_pilot import header
    case = get_case('dense_te_cp2_s4096_pp4').operand_window(2, memory_marker='setup-test')
    q = tmp_path / 'qualification.json'
    q.write_text('{}')
    directory = tmp_path / 'child'
    # Exercise main's real early read and exceptional publisher using private scratch as its mount.
    native = tmp_path / 'native'
    native.mkdir()
    business = native / 'business.json'
    business.write_text('{}')
    relative = Path.relative_to
    def mount(p, root, *a, **kw):
        return relative(p, tmp_path if root == Path('/mnt/codesign-exp/ycfeng') else root, *a, **kw)
    monkeypatch.setattr(Path, 'relative_to', mount)
    monkeypatch.setattr(sys, 'argv', ['replay', '--case', case.name, '--memory-pilot', case.memory_marker,
                        '--rank', '7', '--pilot-steps', '2', '--native-directory', str(native), '--target-source', str(timing.TARGET),
                        '--qualification-report', str(q), '--output-directory', str(directory)])
    @contextmanager
    def broken_hook(self):
        business.unlink()  # this required source disappears between the existence check and the read
        yield
        raise OSError('optional source teardown')
    monkeypatch.setattr(ReplayCosts, 'sources', broken_hook)
    with pytest.raises(FileNotFoundError, match='business.json'):
        replay.main()
    failed = json.loads((directory / 'business.json').read_bytes())
    assert not failed['passed'] and failed['error_type'] == 'FileNotFoundError'
    assert failed['fit_memory']['errors'] == ['OSError: optional source teardown']
    row = dict(**header(case), mode='memory-pilot', repetition=0, rank=7, directory=str(directory))
    verdict = validate_child(case, row, 1, set())
    assert verdict['verdict'] == 'unverified' and 'optional source teardown' in verdict['reason']


@pytest.mark.parametrize('count,reduced,valid', [(0, False, True), (0, True, False), (-1, False, False),
                                                (0.5, False, False), (2, True, True)])
def test_loss_witness_uses_native_token_count_rules(count, reduced, valid):
    from memory_pilot import loss_pair
    pair = torch.tensor([0., count])
    hashes = [tensor_identity(x)['sha256'] for x in (pair, pair[1:])]
    with nullcontext() if valid else pytest.raises(ValueError, match='denominator'):
        assert torch.equal(loss_pair(pair.tolist(), str(pair.dtype), *hashes, reduced=reduced), pair)


@pytest.mark.parametrize('cp', [1, 2])
def test_registered_strict_attention_replays_every_screen_stage(cp, tmp_path_factory, monkeypatch):
    from copy import deepcopy
    from target_dense_fake_work import compare_work
    monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', '0')
    case, root, business, audits = capture_case(tmp_path_factory, cp, 2, deterministic=True)
    qualified = qualify_capture(case, root, business, 32, ())
    expected = dict(environment='0', torch_deterministic=False, modules=[True]*8)
    assert qualified['attention_settings'] == [expected]*case.world
    for rank in case.strict_sample_ranks():
        ref = audits[rank]
        actual = exercise_rank(case, root, rank, ref, qualified)
        for field in ('grads_before_optimizer', 'model_weights_after_optimizer'):
            changed = deepcopy(actual)
            changed['steps'][-1][field] = 'changed identity'
            result = compare_work(ref, changed, case)
            assert not result['exact'] and not result['steps'][-1]['fields_equal'][field]
    for setting in (None, '1'):
        with monkeypatch.context() as mp:
            if setting is None:
                mp.delenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO')
            else:
                mp.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', setting)
            with pytest.raises(ValueError, match='Attention environment'):
                qualify_capture(case, root, business, 32, ())
    # Rehash the changed audit; this exercises module validation, not a stale-file error.
    rank = case.world - 1
    row = business['ranks'][rank]
    path = Path(row['report'])
    audits[rank]['attention_setting']['modules'][4] = False
    timing.write_json(path, audits[rank]); row['report_sha256'] = timing.sha256(path)
    with pytest.raises(ValueError, match='Resolved attention modules'):
        qualify_capture(case, root, business, 32, ())


def test_strict_cp2_fit_binds_qualified_transport_and_memory(tmp_path_factory, tmp_path, monkeypatch):
    from copy import deepcopy
    from run_fit_screen_child import observe_child
    from target_dense_fake_work import compare_work
    monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', '0')
    case, root, business, audits = capture_case(tmp_path_factory, 2, 2, deterministic=True)
    qualified = qualify_capture(case, root, business, 32, ())
    rank = 7
    foreign = get_case('dense_te_cp2_s4096_pp4').operand_window(2).evidence()['qualification']
    sibling_digest = wire.seal(json.loads(foreign.read_bytes())['context_manifest'])
    audit = exercise_rank(case, root, rank, audits[rank], qualified)
    receipt = dict(case=case.name, rank=rank, execution_completed=True, passed=True, pilot_steps=2,
                   recorded_state_steps=2, attention_setting=audit['attention_setting'],
                   comparison=compare_work(audits[rank], audit, case), pipeline_receives=case.steps*case.pipeline_receives_per_step(rank),
                   context_manifest_sha256=wire.seal(qualified['context_manifest']),
                   context_local_sends_sha256=[wire.seal(s['context_local_sends']) for s in audit['steps']])
    row, device, owner = publish_child(case, root, rank, qualified, receipt, audit, tmp_path, monkeypatch)
    check_strict_release(case, row, device, owner)
    def verdict(doc=receipt, candidate=audit):
        timing.write_json(tmp_path/'business.json', doc)
        timing.write_json(tmp_path/'audit/rank7.json', candidate)
        return observe_child(case, row, 0, {device})['verdict']
    assert [len(s['context_local_sends']) for s in audit['steps']] == [96, 96]
    assert verdict() == 'fit'
    assert verdict(receipt | {'context_manifest_sha256': sibling_digest}) == 'unverified'
    assert verdict(receipt | {'pipeline_receives': 0}) == 'unverified'
    shortened = deepcopy(audit)
    shortened['steps'][1]['context_local_sends'] = []
    assert verdict(candidate=shortened) == 'unverified'
    changed = deepcopy(audit)
    changed['steps'][1]['context_local_sends'][0]['raw_sha256'] = 'a'*64
    assert verdict(candidate=changed) == 'unverified'
    # Replay's full hash can differ on the native odd dKV's undefined half. The defined
    # lanes must still match the separately qualified send, including on the second step.
    partial = exercise_rank(case, root, rank, audits[rank], qualified, fault='undefined-send', raw_audit=True)
    local = partial['steps'][1]['context_local_sends']
    difference = next(r for r, peer in zip(local, audit['steps'][1]['context_local_sends']) if r['raw_sha256'] != peer['raw_sha256'])
    attested = receipt | {'context_local_sends_sha256': [wire.seal(s['context_local_sends']) for s in partial['steps']]}
    assert verdict(attested, partial) == 'fit'
    difference['defined_sha256'] = 'f'*64
    attested['context_local_sends_sha256'][1] = wire.seal(local)
    assert verdict(attested, partial) == 'unverified'
    def reseal(candidate):
        return receipt | {'context_local_sends_sha256': [wire.seal(s['context_local_sends']) for s in candidate['steps']]}
    signed = exercise_rank(case, root, rank, audits[rank], qualified, fault='signed-zero', raw_audit=True)
    assert signed['steps'][1]['context_local_sends'][0]['raw_sha256'] != audit['steps'][1]['context_local_sends'][0]['raw_sha256']
    assert verdict(reseal(signed), signed) == 'fit'
    assert verdict({k:v for k,v in receipt.items() if k != 'context_local_sends_sha256'}) == 'unverified'
    for digest in (None, 'f'*64):
        wrong = deepcopy(audit)
        first = wrong['steps'][1]['context_local_sends'][0]
        if digest is None: del first['defined_sha256']
        else: first['defined_sha256'] = digest
        assert verdict(reseal(wrong), wrong) == 'unverified'
    mixed = deepcopy(audit)
    sends = mixed['steps'][1]['context_local_sends']
    sends.insert(1, sends.pop(24))
    assert [(e['endpoint']['pass'], e['endpoint']['microbatch'], e['endpoint']['invocation']) for e in sends[:3]] == [
        ('forward',0,0), ('forward',1,0), ('forward',0,1)]
    with pytest.raises(ValueError, match='missing strict local send'):
        wire.audit_sends(case, rank, 1, sends)
    assert verdict(reseal(mixed), mixed) == 'unverified'
    # A different schedule of complete parents is locally legal but must match native order.
    mixed = deepcopy(audit)
    sends = mixed['steps'][1]['context_local_sends']
    sends[:24] = sends[8:24] + sends[:8]
    assert wire.audit_sends(case, rank, 1, sends) == 96
    assert verdict(reseal(mixed), mixed) == 'unverified'
    for setting, expected in ((None, 'unverified'), ({'environment':'1', 'torch_deterministic':False}, 'unverified'),
                              (audit['attention_setting'], 'fit'), (audit['attention_setting'] | {'modules': []}, 'unverified')):
        memory = dict(receipt['fit_memory'])
        memory.pop('attention_setting')
        if setting is not None:
            memory['attention_setting'] = setting
        assert verdict(receipt | {'fit_memory': memory}) == expected

    # Rebind the entire chain so the bad defined digest is the only reason for refusal.
    records = audits[rank]['steps'][1]['context_exchanges']
    peer = next(r for r in records if r['endpoint'] == difference['endpoint'])
    equal_send = next(r for r in audit['steps'][1]['context_local_sends'] if r['endpoint'] == peer['endpoint'])
    assert equal_send['raw_sha256'] == peer['raw_sha256'] != difference['raw_sha256']
    source = business['ranks'][rank]
    path = Path(source['report'])
    qpath = case.evidence()['qualification']
    difference['defined_sha256'] = equal_send['defined_sha256']
    for bad_digest in (None, 'z' * 64):
        if bad_digest is None:
            del peer['defined_sha256']
        else:
            peer['defined_sha256'] = equal_send['defined_sha256'] = difference['defined_sha256'] = bad_digest
        source['steps'][1]['context_sha256'] = wire.seal(records)
        timing.write_json(path, audits[rank])
        source['report_sha256'] = timing.sha256(path)
        timing.write_json(root/'business.json', business)
        with pytest.raises(ValueError, match='incorrect defined send digest'):
            qualify_capture(case, root, business, 32, ())
        checksum = qualified['native_business_sha256'] = timing.sha256(root/'business.json')
        qualified['context_manifest'], _ = wire.binding(case, business, checksum, rank)
        timing.write_json(qpath, qualified)
        receipt.update(qualification_sha256=timing.sha256(qpath), context_manifest_sha256=wire.seal(qualified['context_manifest']),
                       source_sha256={str(path):timing.sha256(path), str(qpath):timing.sha256(qpath)})
        timing.write_json(owner, json.loads(owner.read_bytes()) | {'qualification_sha256':timing.sha256(qpath)})
        for candidate in (audit, partial):
            assert verdict(reseal(candidate), candidate) == 'unverified'
            assert observe_child(case, row, 0, {device})['reason'].startswith('ValueError: Strict local send differs')


@pytest.mark.parametrize('cp,marker,det', [(1, None, False), (1, None, True), (1, 'mp1128a', False), (2, 'mp1128a', False)])
def test_rank_policy_before_publication_and_at_intake(cp, marker, det, tmp_path_factory, monkeypatch):
    from copy import deepcopy
    from memory_pilot import operand_identity
    from probe_target_model_constructors import check_qualified_attention, MARKED_V1_RECORDER_SHA256
    monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', '0' if det else '1')
    case, root, business, audits = capture_case(tmp_path_factory, cp, 2, marker, deterministic=det)
    business['attention_setting'] = {k: audits[0]['attention_setting'][k] for k in ('environment', 'torch_deterministic')}
    for r, a in zip(business['ranks'], audits):
        r['attention_setting'] = a['attention_setting']
    def qualify(native, owner=None):
        timing.write_json(root/'business.json', native)
        return qualify_capture(case, root, native, 32, (), native_owner=owner)
    q = qualify(business)
    check_qualified_attention(case, business, q)
    partial = deepcopy(business)
    del partial['ranks'][1]['attention_setting']
    with pytest.raises(ValueError, match='Wrong qualified attention setting'):
        qualify(partial)
    with pytest.raises(ValueError, match='Wrong qualified attention setting'):
        check_qualified_attention(case, partial, q)
    old = deepcopy(business)
    for row in old['ranks']:
        del row['attention_setting']
    if not marker:
        with pytest.raises(ValueError, match='Wrong qualified attention setting'):
            qualify(old)
        with pytest.raises(ValueError, match='Wrong qualified attention setting'):
            check_qualified_attention(case, old, q)
        return
    owner = operand_identity(case) | {'source_sha256': {'/historical/run_target_overlap_operands.py': MARKED_V1_RECORDER_SHA256}}
    if cp > 1:
        sources = old['context_source_sha256']
        recorder, = [p for p in sources if Path(p).name == 'run_target_overlap_operands.py']
        with pytest.raises(ValueError, match='Foreign historical'):
            qualify(old, owner)  # an old submission cannot vouch for a modern recorder
        sources[recorder] = MARKED_V1_RECORDER_SHA256
    q = qualify(old, owner)
    check_qualified_attention(case, old, q, native_owner=owner)
    newer = owner | {'source_sha256': {'/modern/run_target_overlap_operands.py': 'f'*64}}
    with pytest.raises(ValueError, match='Foreign historical'):
        qualify(old, newer)
    with pytest.raises(ValueError, match='Foreign historical'):
        check_qualified_attention(case, old, q, native_owner=newer)
    with pytest.raises(ValueError, match='Missing qualified rank'):
        check_qualified_attention(case, old, {k:v for k,v in q.items() if k != 'attention_settings'}, native_owner=owner)
    old['ranks'][0]['report_sha256'] = ''
    with pytest.raises(ValueError, match='Foreign historical'):
        check_qualified_attention(case, old, q, native_owner=owner)


@pytest.mark.parametrize('cp', [1, 2])
def test_stripped_default_recorder_refused_at_both_boundaries(cp, tmp_path_factory, tmp_path, monkeypatch):
    from probe_target_model_constructors import PRE_READBACK_RECORDER_SHA256
    import report_fit_screen_inputs as inputs
    from target_timing_cases import TimingCase
    monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', '1')
    case, root, native, audits = capture_case(tmp_path_factory, cp, 2)
    base = replace(get_case(f'dense_te_cp{cp}_s4096_pp4'), name=case.name, configuration=case.configuration)
    monkeypatch.setattr(inputs, 'fit_case', lambda _: (base, 32))
    monkeypatch.setattr(TimingCase, 'native_directory', lambda self: root)
    q = qualify_capture(case, root, native, 32, ())
    del q['attention_settings'], native['attention_setting']
    for row, audit in zip(native['ranks'], audits, strict=True):
        del row['attention_setting'], audit['attention_setting']
        path = Path(row['report'])
        timing.write_json(path, audit)
        row['report_sha256'] = timing.sha256(path)
    recorder = str(Path(wire.__file__).with_name('run_target_overlap_operands.py'))
    modern = timing.sha256(recorder)
    historical = 'fa3bbb6e06950fea15ec8ff7f290db83565a03e93e21651518fc15933d1d7e1c'
    assert historical in PRE_READBACK_RECORDER_SHA256 and modern not in PRE_READBACK_RECORDER_SHA256
    evidence = case.evidence(tmp_path)
    producer = {key: str(evidence[key]) for key in ('native_submission', 'native_business', 'native_verified')}
    release = dict(freeze_released=True, owner_exit_code=0, terminal={'phase':'Succeeded'})
    for pin in (modern, None, historical):
        owner = dict(case=case.name, pilot_steps=case.steps, cloud_directory=str(root), receipt_path=producer['native_submission'],
                     local_report=producer['native_business'], verified_path=producer['native_verified'],
                     source_release_evidence='fixture', source_sha256={recorder:pin} if pin else {}, **release)
        if cp == 2:
            native['context_source_sha256'].pop(recorder, None)
            if pin:
                native['context_source_sha256'][recorder] = pin
        for path in (root/'business.json', evidence['native_business']):
            timing.write_json(path, native)
        digest = q['native_business_sha256'] = timing.sha256(evidence['native_business'])
        if cp == 2: q['context_manifest'], _ = wire.binding(case, native, digest, 'all')
        verified = dict(passed=True, business_sha256=digest, pilot_steps=case.steps, release_evidence='fixture')
        timing.write_json(evidence['native_verified'], verified)
        timing.write_json(evidence['native_submission'], owner)
        timing.write_json(evidence['qualification'], q)
        timing.write_json(evidence['qualification_submission'], dict(case=case.name, pilot_steps=2, **release, **producer,
            qualification_sha256=timing.sha256(evidence['qualification']), source_sha256={p:timing.sha256(p) for p in producer.values()}))
        if pin != historical:
            with pytest.raises(ValueError, match='authenticated pre-readback recorder'):
                qualify_capture(case, root, native, 32, (), native_owner=owner, native_verified=verified)
            with pytest.raises(ValueError, match='authenticated pre-readback recorder'):
                inputs.check_pilot_operands(case.name, tmp_path)
        else:
            assert qualify_capture(case, root, native, 32, (), native_owner=owner, native_verified=verified)['passed']
            inputs.check_pilot_operands(case.name, tmp_path)
            with pytest.raises(ValueError, match='authenticated pre-readback recorder'):
                qualify_capture(case, root, native, 32, {'source_sha256': {recorder:modern}}, native_owner=owner, native_verified=verified)
            released = json.loads(evidence['qualification_submission'].read_bytes())
            released['source_sha256'][recorder] = modern
            timing.write_json(evidence['qualification_submission'], released)
            with pytest.raises(ValueError, match='authenticated pre-readback recorder'):
                inputs.check_pilot_operands(case.name, tmp_path)
    # The same directory and genuine pin (also present in the CP2 wire inventory)
    # do not release a new version of the business, even if its JSON still parses identically.
    with (root/'business.json').open('ab') as stream:
        stream.write(b'\n')
    assert timing.sha256(root/'business.json') != verified['business_sha256']
    with monkeypatch.context() as mp:
        mp.setattr(TimingCase, 'evidence', lambda self: evidence)
        for supplied in (None, owner):
            with pytest.raises(ValueError, match='verified native business'):
                qualify_capture(case, root, native, 32, (), native_owner=supplied)
    if cp == 1:
        # An unrelated on-disk historical native_submission must never authenticate a stripped capture in another directory.
        real_cp1 = get_case('dense_te_cp1_s4096_pp4').operand_window(2)
        from probe_target_model_constructors import check_qualified_attention
        with pytest.raises(ValueError, match='authenticated pre-readback recorder'):
            check_qualified_attention(
                real_cp1,
                {'case': real_cp1.name, 'pilot_steps': 2, 'ranks': [{'rank': r} for r in range(real_cp1.world)]},
                {'case': real_cp1.name, 'pilot_steps': 2, 'native_directory': str(root)},
            )
