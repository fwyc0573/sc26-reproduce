"""Run the native Qwen prefix and isolate the selected backward for device tracing."""

import argparse
from contextlib import ExitStack, contextmanager
from functools import wraps
import hashlib
from inspect import signature
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from audit_old_dense_work import deterministic_backward
from observe_qwen_bucket_backward import observe_native_backward
from observe_qwen_ep_exchange import observe_native_exchange
from qwen_prefix_identity import digest
from qwen_process_group_calls import ProcessGroupCalls


def arguments(plan, evidence, prefix):
    from target_timing_cases import get_case, training_arguments

    cmd, = plan['commands']
    case = get_case(evidence['case'])
    argv = cmd['training_arguments']
    step = evidence['step']
    if not (plan['case'] == cmd['case'] == prefix['case'] == case.name == 'expert_replicas_overlap'
            and cmd['world_size'] == case.world == len(prefix['ranks'])
            and plan['target_commit'] == prefix['target_commit'] and step == prefix['iteration']
            and prefix['business_sha256'] == evidence['source_digests']['business']
            and argv == training_arguments(case, None) and '--exit-interval' not in argv
            and 0 < step + 1 < cmd['steps'] and cmd['microbatches'] == evidence['example']['microbatch'] + 1
            and '--deterministic-backward' in cmd['command']):
        raise ValueError('Historical configuration, prefix or selected backward differs')
    return [*argv, '--exit-interval', str(step + 1)]


def bucket_targets(evidence, operands):
    targets = list(zip(evidence, operands, strict=True))
    def identity(row):
        bucket, = (b for b in row['bucket_evidence'] if b['buffer'] == 'expert' and b['bucket'] == 0)
        return (row['native_uid'], row['target_commit'], row['case'], row['rank'], row['step'],
                row['example']['microbatch'], row['source_digests'], bucket['group'], bucket['parameters'])
    first = identity(evidence[0])
    layers = set()
    for row, weights in targets:
        ordinal, = row['example']['exact_matching_EP_group_ordinals']
        layer = row['example']['layer']
        if (identity(row) != first or layer in layers or weights['group_ordinal'] != ordinal
                or weights['source_sha256'] != row['source_digests'] or not weights['parameters']
                or any(name.rpartition('.')[0] != layer.split('.', 1)[1] + '.experts.linear_fc2'
                       for name in weights['parameters'])):
            raise ValueError('FC2 targets must be distinct layers of the same native backward and bucket')
        layers.add(layer)
    return targets


def check_state(inputs, fields, expected, actual):
    from megatron.core import parallel_state as ps
    from megatron.core.utils import unwrap_model
    from megatron.training.checkpointing import get_rng_state
    from target_work_audit import _named_identities, state_identities

    for key in fields:
        if key == 'rng':
            value = state_identities(get_rng_state('torch', ps.get_tensor_model_parallel_group(),
                ps.get_pipeline_model_parallel_group(), dp_cp_group=ps.get_data_parallel_group(with_context_parallel=True),
                dp_group=ps.get_data_parallel_group()))
        elif key == 'weights':
            value = _named_identities((f'{i}.{name}', param) for i, chunk in enumerate(unwrap_model(inputs['model']))
                                      for name, param in chunk.named_parameters())
        elif key == 'optimizer':
            value = state_identities(inputs['optimizer'].state_dict())
        elif key == 'scheduler':
            value = inputs['opt_param_scheduler'].state_dict()
        else:
            raise ValueError(f'Unexpected state field: {key}')
        actual[key] = digest(value)
        if actual[key] != expected[key]:
            raise ValueError(f'Native {key} differs from the historical prefix ({actual[key]} != {expected[key]})')


@contextmanager
def deterministic_prefix(training, iteration, reference, report, *, inspect_state=check_state):
    original = training.train_step
    spec = signature(original)
    steps = report['completed_iterations'] = []
    initial = report['initial'] = {}
    prefix = report['prefix'] = {}

    @wraps(original)
    def train_step(*args, **kwargs):
        inputs = spec.bind(*args, **kwargs).arguments
        i = inputs['iteration']
        if i != len(steps) or i > iteration:
            raise ValueError(f'Unexpected native iteration {i} after {steps}')
        with deterministic_backward(True), ExitStack() as stack:
            if i == 0:
                inspect_state(inputs, ('weights', 'optimizer', 'scheduler', 'rng'), reference['initial'], initial)
            if i == iteration - 1:
                optimizer = inputs['optimizer']
                update = optimizer.step

                @wraps(update)
                def optimizer_step(*args, **kwargs):
                    result = update(*args, **kwargs)
                    if prefix or not result[0]:
                        raise ValueError('Expected one successful optimizer update before the selected step')
                    inspect_state(inputs, ('weights', 'optimizer'), reference['prefix'], prefix)
                    return result

                stack.enter_context(patch.object(optimizer, 'step', optimizer_step))
            if i == iteration:
                if set(prefix) != {'weights', 'optimizer'}:
                    raise ValueError('No verified optimizer update before the selected step')
                inspect_state(inputs, ('scheduler', 'rng'), reference['prefix'], prefix)
            result = original(*args, **kwargs)
        steps.append(i)
        return result

    with patch.object(training, 'train_step', train_step):
        yield


def run_prefix(run, report, iteration):
    try:
        run()
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise
    else:
        raise ValueError('Native training returned without the requested exit interval')
    if report['completed_iterations'] != list(range(iteration + 1)):
        raise ValueError('Native exit occurred before the selected step completed')
    report['native_exit_after_prefix'] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bucket-evidence', 'fc2-operands'):
        parser.add_argument('--' + name, type=Path, required=True, action='append')
    for name in ('native-plan', 'prefix', 'manifest', 'output-directory'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    read = lambda path: json.loads(path.read_bytes())
    plan, prefix = read(args.native_plan), read(args.prefix)
    layers = [read(path) for path in args.bucket_evidence]
    targets = bucket_targets(layers, [read(path) for path in args.fc2_operands])
    evidence = layers[0]
    raw = args.manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != evidence['source_digests']['ep_manifest']:
        raise ValueError('Native EP manifest digest differs')
    manifest = json.loads(raw)
    target = Path(plan['target_source']).resolve(strict=True)
    sys.path.insert(0, str(target))
    argv = arguments(plan, evidence, prefix)
    if (os.environ.get('CUBLAS_WORKSPACE_CONFIG'), os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')) != (':4096:8', '1'):
        raise ValueError('Expected the native deterministic CUDA environment')
    dest = args.output_directory.resolve()
    dest.relative_to(Path('/mnt/codesign-exp/ycfeng'))
    old = Path(plan['cloud_directory']).resolve()
    if dest.is_relative_to(old) or old.is_relative_to(dest):
        raise ValueError('Diagnostic output must use a separate cloud directory')
    import torch
    import pretrain_gpt as entry
    from megatron.core.enums import ModelType
    from megatron.core.pipeline_parallel import schedules
    from megatron.training import training
    from megatron.training.argument_utils import gpt_config_from_args, pretrain_cfg_container_from_args, resolve_tokenizer_vocab_size
    from megatron.training.global_vars import initialize_runtime_services, set_run_config
    for mod in (entry, schedules, training):
        path = Path(mod.__file__).resolve()
        if not path.is_relative_to(target) or hashlib.sha256(path.read_bytes()).hexdigest() != plan['source_sha256'][str(path)]:
            raise ValueError(f'Diagnostic imported a different native module: {path}')
    sys.argv = [str(target / 'pretrain_gpt.py'), *argv]
    native = entry.parse_and_validate_args(args_defaults={'tokenizer_type': 'NullTokenizer'})
    config = pretrain_cfg_container_from_args(native, gpt_config_from_args(native, vocab_size_from_tokenizer=True))
    set_run_config(config)
    initialize_runtime_services(native, training=True)
    resolve_tokenizer_vocab_size(config, native.padded_vocab_size)
    config.validate()
    if native.world_size != plan['commands'][0]['world_size']:
        raise ValueError('The diagnostic requires all native ranks')
    entry.train_valid_test_datasets_provider.is_distributed = True
    step = evidence['step']
    profile_id = f'{dest.name}:{os.getpid()}'
    report = dict(rank=native.rank, arguments=argv, profile_id=profile_id, native_pid=os.getpid(),
                  native_exit_after_prefix=False, formal_eligible=False,
                  scope='Native prefix identity, host ranges and operands; device ordering requires the matching trace.')
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / f'rank{native.rank}.json').open('x') as out:
        try:
            with ExitStack() as stack:
                @contextmanager
                def window():
                    with torch.cuda.profiler.profile(), torch.cuda.nvtx.range('qwen:window:' + profile_id):
                        yield
                dispatch = ProcessGroupCalls(torch.distributed, torch.cuda.nvtx.range, torch.cuda.current_stream)
                report['backward'] = stack.enter_context(observe_native_backward(training, schedules, torch.distributed,
                    evidence, mark=torch.cuda.nvtx.range, fc2_targets=targets, profile_window=window, dispatch=dispatch))
                report['exchanges'] = stack.enter_context(observe_native_exchange(training, torch.distributed,
                    layers, manifest, torch.cuda.nvtx.range, mark_neighbor=True, dispatch=dispatch))
                ref = prefix['ranks'][str(native.rank)]
                stack.enter_context(deterministic_prefix(training, step, ref, report))
                run_prefix(lambda: entry.pretrain(config, entry.train_valid_test_datasets_provider,
                    ModelType.encoder_or_decoder, entry.forward_step, get_embedding_ranks=entry.get_embedding_ranks), report, step)
        finally:
            json.dump(report, out, indent=2)
            out.write('\n')


if __name__ == '__main__':
    main()
