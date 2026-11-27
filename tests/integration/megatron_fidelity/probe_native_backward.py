"""Repeat stage zero's native backward on one GPU, without PP or CP peers.

Use --describe on the host. The submitted worker runs one fresh process per cell so TE's
construction-time setting and process-wide backend cache cannot leak between cells.
"""
import argparse
from contextlib import ExitStack
from dataclasses import replace
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import target_dense_timing_matrix as timing
from target_timing_cases import get_case, training_arguments


STAGE = 'dense_te_cp2_s4096_pp4'
SEQUENCES = ('dense_te_cp2', STAGE)
POLICIES = ('default', '0')
ENV = 'NVTE_ALLOW_NONDETERMINISTIC_ALGO'


def number(argv, flag):
    try:
        if argv.count(flag) != 1:
            raise ValueError
        n = int(argv[argv.index(flag) + 1])
        if n <= 0:
            raise ValueError
        return n
    except (IndexError, ValueError) as error:
        raise ValueError(f'Expected one positive frozen {flag}') from error


def geometry(sequence_case):
    stage = get_case(STAGE)
    argv = training_arguments(stage, None)
    layers, pp, tp, ep, cp, hidden, ffn, heads, batch, positions, vocab = (
        number(argv, flag) for flag in ('--num-layers', '--pipeline-model-parallel-size',
        '--tensor-model-parallel-size', '--expert-model-parallel-size', '--context-parallel-size',
        '--hidden-size', '--ffn-hidden-size', '--num-attention-heads', '--micro-batch-size',
        '--max-position-embeddings', '--vocab-size'))
    seq = number(training_arguments(get_case(sequence_case), None), '--seq-length')
    if (not stage.dense_te or '--bf16' not in argv or (tp, pp, ep, cp) != (stage.tp, stage.pp, stage.ep, stage.cp)
            or tp != 1 or ep != 1 or pp <= 1 or layers % pp or seq > positions):
        raise ValueError(f'{STAGE}: expected equally divided dense BF16 TE stages with TP1/EP1 and room for {seq} tokens')
    return dict(stage_case=stage.name, sequence_case=sequence_case, sequence_length=seq,
                layers=layers, stage_layers=layers // pp, hidden_size=hidden, ffn_hidden_size=ffn,
                heads=heads, batch=batch, vocab_size=vocab, positions=positions,
                tp=tp, pp=pp, ep=ep, cp=cp, physical_world=1, physical_cp=1, stage_index=0)


def matrix():
    return [dict(**geometry(case), policy=policy) for case in SEQUENCES for policy in POLICIES]


def cell_environment(policy):
    env = dict(os.environ)
    if policy == 'default':
        env.pop(ENV, None)
    elif policy == '0':
        env[ENV] = '0'
    else:
        raise ValueError(f'Unknown TE policy: {policy}')
    return env


def stage_config(cell):
    """Parse the original topology so depth-dependent initialization and the PP split survive."""
    from megatron.training.arguments import parse_and_validate_args
    from megatron.training.argument_utils import gpt_config_from_args

    case = get_case(STAGE)
    argv = training_arguments(case, None)
    argv[argv.index('--seq-length') + 1] = str(cell['sequence_length'])
    # Megatron validates model topology against WORLD_SIZE. Actual NCCL groups are
    # initialized explicitly as singletons, after parsing, with no logical/fake transport.
    os.environ.update(RANK='0', LOCAL_RANK='0', WORLD_SIZE=str(case.world))
    sys.argv = [str(timing.TARGET / 'pretrain_gpt.py'), *argv]
    args = parse_and_validate_args()
    os.environ['WORLD_SIZE'] = '1'
    cfg = gpt_config_from_args(args, vocab_size_from_tokenizer=False)
    return args, replace(cfg, transformer=replace(cfg.transformer, context_parallel_size=1))


def build_stage(cfg, groups, cell):
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from megatron.training.models.gpt import GPTModelBuilder

    stage = GPTModelBuilder(cfg).build_model(groups, pre_process=True, post_process=False)
    cores = [layer.self_attention.core_attention for layer in stage.decoder.layers]
    if (len(cores) != cell['stage_layers'] or not cores or
            not all(isinstance(core, TEDotProductAttention) and core.attn_mask_type == 'causal' for core in cores)):
        raise ValueError('Constructed stage has the wrong number or kind of causal TE layers')
    return stage, cores


def observe_attention(cores, stack):
    """Read DPA.deterministic and hook the child actually dispatched, including TE's sub-backend."""
    calls = []
    for layer, core in enumerate(cores):
        def record(module, args, kwargs, *, core=core, layer=layer):
            sub = kwargs.get('fused_attention_backend', kwargs.get('flash_attention_backend'))
            calls.append(dict(layer=layer, backend=type(module).__name__,
                              sub_backend=str(sub) if sub is not None else None,
                              deterministic=core.deterministic,
                              backend_deterministic=getattr(module, 'deterministic', None)))

        for backend in (core.flash_attention, core.fused_attention, core.unfused_attention):
            stack.callback(backend.register_forward_pre_hook(record, with_kwargs=True).remove)
    return calls


def gradient_summary(rows):
    if not rows:
        raise ValueError('No parameter gradients were compared')
    def maximum(field):
        values = [float(r[field]) for r in rows.values()]
        if any(v != v for v in values):
            return 'nan'
        m = max(values)
        return 'inf' if m == float('inf') else m

    example = next((dict(parameter=name, shape=r['shape'], dtype=r['dtype'], **r['example'])
                    for name, r in rows.items() if r['example'] is not None), None)
    return dict(parameters=len(rows), elements=sum(r['elements'] for r in rows.values()),
                differing_elements=sum(r['differing_elements'] for r in rows.values()),
                max_abs=maximum('max_abs'), max_rel=maximum('max_rel'), example=example)


def repeat(cell, args, cfg):
    import numpy as np
    import torch
    from megatron.core.distributed import DistributedDataParallel
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import _fork_rng
    from megatron.core.transformer.module import Float16Module
    from megatron.training.initialize import _set_random_seed
    from megatron.training.training import get_megatron_ddp_config
    from tensor_difference import tensor_difference

    _set_random_seed(args.seed)
    stage, cores = build_stage(cfg, ProcessGroupCollection.use_mpu_process_groups(), cell)
    config = cfg.transformer
    # Use native gradient accumulation (including fused TE wgrad -> FP32 main_grad).
    # No optimizer, gradient synchronization, or weight update between trials.
    model = DistributedDataParallel(config, get_megatron_ddp_config(args), Float16Module(config, stage.cuda()))
    seq, batch = args.seq_length, args.micro_batch_size
    tokens = torch.randint(args.vocab_size, (batch, seq), device='cuda')
    positions = torch.arange(seq, device='cuda').expand_as(tokens)
    upstream = torch.randn(seq, batch, config.hidden_size, dtype=config.params_dtype, device='cuda')
    py_state, np_state = random.getstate(), np.random.get_state()
    reference = {}
    rows = {}
    dispatches = []
    for trial in range(2):
        model.zero_grad_buffer()
        stage.set_is_first_microbatch()
        random.setstate(py_state)
        np.random.set_state(np_state)
        # The pinned target's fork restores CPU, current CUDA and named parallel RNG streams.
        with _fork_rng(), ExitStack() as stack:
            calls = observe_attention(cores, stack)
            output = model(tokens, positions, None, fp32_output=False)
            output.backward(upstream)
            torch.cuda.synchronize()
        if [c['layer'] for c in calls] != list(range(len(cores))):
            raise ValueError(f'Expected one observed attention dispatch per layer, saw: {calls}')
        dispatches.append(calls)
        if trial == 0:
            forward = output.detach().cpu()
        else:
            forward_diff = tensor_difference(output.detach().cpu(), forward, bitwise=True)
        del output
        for name, p in stage.named_parameters():
            if p.requires_grad:
                snapshot = p.main_grad.detach().cpu()
                if trial == 0:
                    reference[name] = snapshot
                else:
                    rows[name] = tensor_difference(snapshot, reference.pop(name), bitwise=True)
    summary = gradient_summary(rows)
    return dict(**cell, env_value=os.environ.get(ENV), seed=args.seed, gpu=torch.cuda.get_device_name(),
                torch_version=str(torch.__version__), te_version=version('transformer-engine'),
                torch_deterministic=torch.are_deterministic_algorithms_enabled(), attention=dispatches,
                forward=forward_diff, gradients=rows, gradient_summary=summary,
                verdict='gradients_differ' if summary['differing_elements'] else 'gradients_bitwise_equal')


def run_cell(cell):
    expected = None if cell['policy'] == 'default' else '0'
    if os.environ.get(ENV) != expected:
        raise ValueError(f'{ENV} must be {expected!r} before starting the child interpreter')
    sys.path.insert(0, str(timing.TARGET))
    import torch
    from megatron.core import parallel_state

    Path(parallel_state.__file__).resolve().relative_to(timing.TARGET)
    if torch.cuda.device_count() != 1:
        raise ValueError('Native backward probe requires exactly one visible GPU')
    torch.cuda.set_device(0)
    args, cfg = stage_config(cell)
    with tempfile.TemporaryDirectory() as scratch:
        torch.distributed.init_process_group('nccl', init_method=(Path(scratch) / 'rdv').as_uri(), rank=0, world_size=1)
        try:
            parallel_state.initialize_model_parallel()
            return repeat(cell, args, cfg)
        finally:
            parallel_state.destroy_model_parallel()
            torch.distributed.destroy_process_group()


def policy_comparison(rows):
    """Describe the observed pair; two equal trials cannot establish universal determinism."""
    by_policy = {r['policy']: r for r in rows}
    default, zero = (by_policy[p] for p in POLICIES)
    if any(r['verdict'] == 'execution_error' for r in rows):
        return 'incomplete'
    if any(r['forward']['differing_elements'] for r in rows):
        return 'forward_also_differed; cannot isolate backward'
    if any(r['attention'][0] != r['attention'][1] for r in rows):
        return 'backend changed between repetitions'
    if [c['deterministic'] for c in default['attention'][0]] == [c['deterministic'] for c in zero['attention'][0]]:
        return 'same resolved deterministic setting in both cells'
    if default['verdict'] == zero['verdict']:
        return 'same observed repeatability with both settings'
    repeated = next(r['policy'] for r in rows if r['verdict'] == 'gradients_bitwise_equal')
    return f'only {repeated} produced equal gradients in this pair'


def run_matrix(path):
    plan = json.loads(path.read_bytes())
    if plan['cells'] != matrix() or not all(timing.verify_hashes(plan['source_sha256']).values()):
        raise ValueError('Native backward matrix or frozen sources changed')
    cloud = Path(plan['cloud_directory'])
    cloud.relative_to(timing.CLOUD)
    cloud.mkdir(exist_ok=False)
    results = []
    for cell in plan['cells']:
        result = cloud / f"s{cell['sequence_length']}-{cell['policy']}.json"
        command = [sys.executable, '-B', str(Path(__file__).resolve()), '--sequence-case', cell['sequence_case'],
                   '--policy', cell['policy'], '--output', str(result)]
        code = subprocess.run(command, cwd=timing.TARGET, env=cell_environment(cell['policy'])).returncode
        if code:
            row = dict(**cell, verdict='execution_error', returncode=code)
        else:
            row = json.loads(result.read_bytes())
        print('NATIVE_BACKWARD_CELL', json.dumps({k: v for k, v in row.items() if k != 'gradients'}), flush=True)
        results.append(row)
    complete = all(row['verdict'] != 'execution_error' for row in results)
    pairs = {case: policy_comparison([r for r in results if r['sequence_case'] == case]) for case in SEQUENCES}
    print('NATIVE_BACKWARD_POLICY_COMPARISON', json.dumps(pairs), flush=True)
    report = dict(scope='One native first stage, one microbatch on one GPU; no PP or CP traffic.',
                  plan_sha256=timing.sha256(path), cells=results, policy_comparison=pairs, execution_completed=complete)
    timing.write_json(plan['local_report'], report, exclusive=True)
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--describe', action='store_true')
    action.add_argument('--plan', type=Path)
    action.add_argument('--sequence-case', choices=SEQUENCES)
    parser.add_argument('--policy', choices=POLICIES)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.describe:
        print(json.dumps(matrix(), indent=2))
    elif args.plan:
        return run_matrix(args.plan)
    else:
        if args.policy is None or args.output is None:
            parser.error('a cell needs --policy and --output')
        row = run_cell(dict(**geometry(args.sequence_case), policy=args.policy))
        timing.write_json(args.output, row, exclusive=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
