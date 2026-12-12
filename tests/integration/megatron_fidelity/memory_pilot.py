"""Default-kernel memory evidence. No comparison in this protocol certifies matched work."""
import math
import re
from contextlib import contextmanager
from functools import wraps
from unittest.mock import patch

from compare_dense_work_audits import identity
from probe_target_model_constructors import check_attention_pair
from target_dense_timing_matrix import require

from target_timing_cases import MEMORY_PURPOSE as PURPOSE, check_operand_identity
VERSION = 1
MODE = 'memory-pilot'


def header(case):
    require(not case.attention_deterministic, 'Memory pilot requires default attention')
    return dict(purpose=PURPOSE, receipt_version=VERSION, memory_marker=case.memory_marker)


def require_header(case, report):
    require(case.is_memory_pilot and type(report.get('receipt_version')) is int and
            all(report.get(k) == v for k, v in header(case).items()), 'Foreign memory pilot purpose, version or marker')


def operand_identity(case):
    return dict(**header(case), case=case.name, pilot_steps=case.steps, native_directory=str(case.native_directory()))


def check_native_release(case, evidence, business, owner, verified, qualification_owner=None):
    from target_dense_timing_matrix import sha256
    check_operand_identity(case, business, owner, verified)
    require(owner['freeze_released'] is True and owner['owner_exit_code'] == 0 and owner['terminal']['phase'] == 'Succeeded'
            and verified['release_evidence'] == owner['source_release_evidence'] and
            owner['receipt_path'] == str(evidence['native_submission']) and owner['marker'] == case.native_marker and owner['cloud_directory'] == str(case.native_directory())
            and owner['local_report'] == str(evidence['native_business']) and owner['verified_path'] == str(evidence['native_verified'])
            and verified['passed'] is True and verified['business_sha256'] == sha256(evidence['native_business']),
            'Wrong native producer release')
    if qualification_owner is not None:
        require(qualification_owner['marker'] == case.operand_marker and
                (case.context_operands or qualification_owner['qualification_report'] == str(evidence['qualification'])) and
                qualification_owner['qualification_submission'] == str(evidence['qualification_submission']) and all(
            qualification_owner[key] == str(evidence[key]) and
            qualification_owner['source_sha256'].get(str(evidence[key])) == sha256(evidence[key])
            for key in ('native_business','native_submission','native_verified')), 'Wrong qualification producer release')


def check_argument_source(window, readiness, arguments):
    """A marked aggregate can name its own CPU argument file or an original released full CPU proof."""
    import json
    from pathlib import Path
    from submit_target_dense_timing_matrix import receipt_roots
    from target_dense_timing_matrix import TASK, sha256
    from target_timing_cases import fit_cpu_paths, get_case, training_arguments
    base = get_case(window.name)
    local, _ = fit_cpu_paths(base.name, memory_marker=window.memory_marker)
    if arguments.is_relative_to(local.parent.resolve()):
        return
    # A caller using another producer must identify its release, not copy a file into a new slot.
    raw = readiness.get('cpu_argument_release')
    require(isinstance(raw, str) and raw.strip(), 'Foreign or unreadable CPU argument producer release')
    try:
        receipt = Path(raw).resolve()
    except (RuntimeError, OSError) as exc:
        raise ValueError('Foreign or unreadable CPU argument producer release') from exc
    keys = ('native_submission', 'native_verified', 'native_business')
    releases = [case.evidence(root) for root in receipt_roots(TASK) for case in (base, base.operand_window(window.steps))]
    evidence = next((e for e in releases if e['native_submission'] == receipt), None)
    try:
        require(evidence is not None and all(readiness['source_sha256'].get(str(evidence[k])) == sha256(evidence[k])
                                             for k in keys), 'Foreign CPU argument producer release')
        owner, verified, business = (json.loads(evidence[k].read_bytes()) for k in keys)
        checksum = sha256(arguments)
        arg_payload = json.loads(arguments.read_bytes())
        config_sha = sha256(base.configuration)
        business_sha = sha256(evidence['native_business'])
    except (RuntimeError, OSError) as exc:
        raise ValueError('Foreign or unreadable CPU argument producer release') from exc
    check_operand_identity(base, owner, verified, business)
    require(owner['receipt_path'] == str(receipt) and owner['local_report'] == str(evidence['native_business']) and
            owner['verified_path'] == str(evidence['native_verified']) and owner['case'] == base.name and
            owner['configuration_sha256'] == config_sha and owner['freeze_released'] is True and
            type(owner['owner_exit_code']) is int and owner['owner_exit_code'] == 0 and
            isinstance(owner.get('terminal'), dict) and owner['terminal'].get('phase') == 'Succeeded' and
            verified['passed'] is True and verified['business_sha256'] == business_sha and
            verified['release_evidence'] == owner['source_release_evidence'] and owner['cpu_qualification'] == str(arguments)
            and owner['qualification_sha256'] == owner['source_sha256'].get(str(arguments)) == checksum and
            arg_payload['arguments'] == training_arguments(base, None), 'Wrong full CPU argument proof')


def pipeline_may_differ(field, changed_weights):
    return field == 'input_gradient' or field == 'output' and changed_weights


def context_may_differ(ep, changed_weights):
    return ((ep['pass'], ep['round'], ep['role']) == ('backward', 1, 'dkv') or
            (ep['pass'], ep['round'], ep['role']) == ('forward', 0, 'kv') and ep['step'] == 1 and changed_weights)


def reduction_lanes(role, changed_weights):
    if role in ('gradient', 'norm', 'logged_norm') or role == 'cross_entropy' and changed_weights:
        return slice(None)
    if role == 'loss' and changed_weights:
        return slice(0, 1)
    require(role in ('control', 'cross_entropy', 'loss'), 'Unknown reduction role')
    return None


def protected_tail(role):
    # A partly variable reduction still has an independently verifiable exact suffix.
    lanes = reduction_lanes(role, changed_weights=True)
    return slice(lanes.stop, None) if lanes and lanes.stop is not None else None


def reduction_role(step, tensor, op, members, case, rank, control):
    if tensor.is_floating_point():
        lane = list(range(rank % case.cp, case.world, case.cp))
        stage = list(case.stage_ranks(rank // case.cp))
        if 'pre_dp_grads' in step and 'post_dp_grads' not in step and op == 'SUM' and (
                members == stage and tensor.ndim == 1 or members == [lane[0], lane[-1]] and tensor.ndim == 2):
            return 'gradient'
        if step['optimizer_count'] and tensor.shape == (1,) and members == lane:
            if 'optimizer' not in step and op == 'SUM':
                return 'norm'
            if 'optimizer' in step and op == 'MAX':
                return 'logged_norm'
        if rank in case.stage_ranks(case.pp - 1):
            if 'pre_dp_grads' not in step and members == [rank] and op in ('SUM', 'MAX') and (
                    tuple(tensor.shape) == (control['seq_length'] // case.cp, control['micro_batch_size'])):
                return 'cross_entropy'
            if 'optimizer' in step and list(tensor.shape) == [2] and op == 'SUM' and members == stage:
                return 'loss'
    return 'control'


def finite_cpu(cpu):
    """Inspect the CPU snapshot already taken for strict hashing; never allocate on the device."""
    import torch
    if cpu.is_floating_point():
        for block in cpu.reshape(-1).split(1 << 20):
            require(torch.isfinite(block).all().item(), 'Non-finite tensor in memory pilot')


class MemoryPilot:
    def __init__(self):
        self.changed_weights = False
        self.pipeline_differences = []
        self.observer = {'errors': []}

    def diagnose(self, fn):
        from fit_screen_memory import guarded
        return guarded(self.observer, fn)

    def pipeline_snapshot(self, directory, peer, ordinal, mb, field, expected, cpu, observed):
        from audit_old_dense_work import tensor_identity
        from target_dense_replay import load_pipeline
        from tensor_difference import tensor_difference
        finite_cpu(cpu)
        require(all(observed[k] == expected[k] for k in ('shape', 'dtype')), 'Pipeline send layout changed')
        if observed['sha256'] == expected['sha256']:
            return
        require(pipeline_may_differ(field, self.changed_weights), 'Unchanged forward pipeline send differs')
        kind = 'activation' if field == 'output' else 'grad'
        native = load_pipeline(directory / f'{kind}_to_rank{peer}_iter{ordinal}_mb{mb}.pt')
        require(tensor_identity(native) == expected, 'Changed native pipeline send/receive bytes')
        self.pipeline_differences.append(dict(step=ordinal, microbatch=mb, field=field, peer=peer,
                                              **tensor_difference(cpu, native, bitwise=False)))

    @contextmanager
    def audit_observers(self, audit, case):
        import megatron.training.training as training
        original_step = training.train_step

        def checked(cpu, _):
            self.diagnose(lambda: finite_cpu(cpu))

        @wraps(original_step)
        def step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            def observe():
                values = {key: value.item() for key, value in result[0].items()}
                require(all(math.isfinite(v) for v in values.values()), 'Non-finite loss')
                audit.report['steps'][-1].update(memory_loss=values, pipeline_posts=self.posts,
                                                pipeline_send_differences=self.pipeline_differences)
            self.diagnose(observe)
            self.pipeline_differences = []
            return result

        audit.report['observer_errors'] = self.observer['errors']
        with patch.object(audit, 'inspect_parameter_cpu', checked), patch.object(training, 'train_step', step):
            yield

    def bind_errors(self, observation):
        errors = self.observer['errors']
        if observation.get('errors') is not errors:
            errors.extend(observation.get('errors', ()))
            observation['errors'] = errors

    def finish(self, reference, candidate, case, observation):
        self.bind_errors(observation)
        return self.diagnose(lambda: compare_memory(reference, candidate, case))

    def note_update(self, expected, actual):
        require(actual['optimizer_count'] == 1 and 'model_weights_after_optimizer' in actual,
                'incomplete work: missing optimizer update')
        self.changed_weights = identity(expected['model_weights_after_optimizer']) != identity(actual['model_weights_after_optimizer'])


def digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def valid_shape(shape):
    return isinstance(shape, list) and all(type(n) is int and n >= 0 for n in shape)


def check_digests(tree):
    if isinstance(tree, list):
        for item in tree:
            check_digests(item)
    elif isinstance(tree, dict):
        if 'shape' in tree and 'dtype' in tree:
            require(valid_shape(tree['shape']), 'Invalid tensor shape')
            require(digest(tree.get('sha256')) and digest(tree.get('raw_sha256')), 'Invalid tensor digest')
        for k, v in tree.items():
            if k in ('sha256', 'raw_sha256'):
                require(digest(v), 'Invalid tensor digest')
            else:
                check_digests(v)


STAT_FIELDS = {'shape', 'dtype', 'elements', 'differing_elements', 'max_abs', 'max_rel', 'example'}


def check_distance(stats, shape, dtype, lanes):
    finite = lambda n: type(n) in (int, float) and math.isfinite(n)
    require(lanes is not None and isinstance(stats, dict) and set(stats) == STAT_FIELDS and stats['dtype'] == dtype and valid_shape(stats['shape']) and stats['shape'] == shape,
            'Forbidden difference or wrong statistic layout')
    n, count, ex = stats['elements'], stats['differing_elements'], stats['example']
    require(type(n) is int and n == math.prod(shape) and type(count) is int and 0 < count <= (lanes.stop or n)
            and isinstance(ex, dict) and set(ex) == {'index', 'reference', 'actual'} and isinstance(ex['index'], list)
            and len(ex['index']) == len(shape)
            and all(type(i) is int and 0 <= i < size for i,size in zip(ex['index'], shape, strict=True))
            and (lanes.stop is None or ex['index'] == [0]) and finite(ex['actual']) and finite(ex['reference']),
            'Invalid difference count or example')
    import torch
    sample = [ex['actual'], ex['reference']]
    require(torch.tensor(sample, dtype=getattr(torch, dtype.removeprefix('torch.')), device='cpu').tolist() == sample,
            'Invalid difference example for tensor dtype')
    delta = abs(ex['actual'] - ex['reference'])
    rel = abs(delta / ex['reference']) if ex['reference'] else math.inf
    maximum = stats['max_rel']
    require(maximum == 'inf' or finite(maximum), 'Invalid relative statistic')
    maximum = math.inf if maximum == 'inf' else maximum
    require(delta > 0 and finite(stats['max_abs']) and stats['max_abs'] >= delta and maximum >= rel
            and (count != 1 or (stats['max_abs'], maximum) == (delta, rel)), 'Invalid difference maxima')


def check_pipeline_posts(case, rank, step):
    from memory_pilot_work import pipeline_fields, pipeline_lane
    fields = pipeline_fields(case, rank)
    expected = {(mb, field): dict(microbatch=mb, field=field, direction=d, peer=peer,
                members=pipeline_lane(case, rank), shape=boundary[field]['shape'], dtype=boundary[field]['dtype'])
                for mb, boundary in enumerate(step['pipeline']) for field, (d, peer) in fields.items() if peer is not None}
    for row in step['pipeline_posts']:
        require(expected.pop((row['microbatch'], row['field']), None) == row, 'Wrong or duplicate pipeline post')
    require(not expected, 'Missing pipeline post')


def loss_pair(values, dtype, full_sha, protected_sha, *, reduced):
    """Local counts can be zero; the returned ratio requires a positive total token count."""
    import torch
    from audit_old_dense_work import tensor_identity
    require(isinstance(values, list) and len(values) == 2 and
            all(type(v) in (int, float) and math.isfinite(v) for v in values) and
            values[1] == int(values[1]) and (values[1] > 0 if reduced else values[1] >= 0),
            'Invalid loss reduction values or denominator')
    tensor = torch.tensor(values, dtype=getattr(torch, dtype.removeprefix('torch.')), device='cpu')
    require(tensor.is_floating_point() and tensor.tolist() == values and
            tensor_identity(tensor)['sha256'] == full_sha, 'Full loss reduction digest differs from values')
    require(tensor_identity(tensor[1:])['sha256'] == protected_sha,
            'Protected reduction lane differs from loss values')
    return tensor


def loss_tensor(record):
    require(record['shape'] == [2], 'Invalid loss reduction shape')
    return loss_pair(record['loss_values'], record['dtype'], record['output_sha256'], record['output_protected_sha256'],
                     reduced=True)


def check_loss_reduction(native, actual, rank):
    import torch
    from tensor_difference import tensor_difference
    members, dtype = native['members'], native['dtype']
    require(native['op'] == 'SUM' and len(members) in (1, 2) and len(set(members)) == len(members),
            'Invalid loss SUM participants')
    peers = [loss_pair(values, dtype, *digests, reduced=False) for _, values, digests in
             zip(members, native['member_input_values'], native['member_input_digests'], strict=True)]
    index = members.index(rank)

    def local(row):
        return loss_pair(row['input_values'], dtype, row['input_sha256'], row['input_protected_sha256'], reduced=False)

    original, live = local(native), local(actual)
    require(torch.equal(original, peers[index]), 'Wrong local loss participant')
    native_sum, live_sum = original.clone(), live.clone()
    for i, peer in enumerate(peers):
        if i != index:
            native_sum.add_(peer)
            live_sum.add_(peer)
    original_output, live_output = loss_tensor(native), loss_tensor(actual)
    require(torch.equal(native_sum, original_output) and torch.equal(live_sum, live_output),
            'Loss SUM differs from local and qualified peer inputs')
    for key, obs, ref in [('input', live, original), ('output', live_output, original_output)]:
        stats = tensor_difference(obs, ref, bitwise=False)
        require(actual[key + '_difference'] == (stats if stats['differing_elements'] else None),
                f'Loss {key} difference disagrees with qualified and live values')


def compare_memory(reference, candidate, case):
    """Compare the structure of every strict field; relax only named numeric leaves."""
    from target_dense_fake_work import comparison_fields
    initial, fields = comparison_fields(case)
    check_attention_pair(case, reference, candidate)
    require(reference['execution_completed'] and candidate['execution_completed'] and
            len(reference['steps']) == len(candidate['steps']) == case.steps and
            all(identity(reference[k]) == identity(candidate[k]) for k in initial), 'Incomplete memory pilot or changed initialization')
    for field in initial:
        check_digests(candidate[field])
    require(candidate['observer_errors'] == [], f"Memory observer failed: {candidate.get('observer_errors')}")
    if case.context_operands:
        from context_operands import protocol
        spec = protocol(case)
    steps = []
    changed_weights = False
    for i, (ref, obs) in enumerate(zip(reference['steps'], candidate['steps'], strict=True)):
        differences = []

        def compare(a, b, path, parameter=None):
            if a == b:
                return
            where = f'step {i}: {path}'
            require(type(a) is type(b), f'{where}: changed field type')
            field = path[0]
            if isinstance(a, dict):
                require(a.keys() == b.keys(), f'{where}: changed field inventory')
                for key in a:
                    compare(a[key], b[key], (*path, key), a.get('name', parameter))
            elif isinstance(a, list):
                require(len(a) == len(b), f'{where}: changed field count')
                for j, (x, y) in enumerate(zip(a, b, strict=True)):
                    compare(x, y, (*path, j), parameter)
            else:
                recorded = (path[-1] == 'sha256' and (
                    field in ('pre_dp_grads', 'post_dp_grads', 'grads_before_optimizer', 'model_weights_after_optimizer')
                    or (field == 'optimizer_state' and any(key in path for key in (
                        'exp_avg', 'exp_avg_sq', 'fp32_from_fp16_params', 'momentum_buffer')))
                    or (field == 'pipeline' and pipeline_may_differ(path[2], changed_weights))
                    or (field == 'returned_loss' and changed_weights)))
                scalar = path in (('optimizer', 'grad_norm'), ('optimizer', 'num_zeros'))
                require(recorded or scalar, f'{where}: required memory-pilot boundary differs')
                item = dict(path=list(path), reference=a, observed=b)
                if parameter is not None:
                    item['parameter'] = parameter
                if scalar:
                    require(math.isfinite(a) and math.isfinite(b), f'{where}: non-finite optimizer statistic')
                    item.update(differing_elements=1, max_abs=abs(b-a), max_rel=abs((b-a)/a) if a else 'inf')
                else:
                    leaf = ref
                    for key in path[:-1]:
                        leaf = leaf[key]
                    item.update(basis='recorded tensor identity', shape=leaf['shape'], dtype=leaf['dtype'])
                differences.append(item)

        require((obs['iteration'], obs['forward_count'], obs['backward_count'], obs['optimizer_count'], obs['finalization_count'])
                == (i, case.microbatches, case.microbatches, 1, 1) and obs['optimizer']['update_successful'] is True and
                obs['optimizer']['grad_norm_finite'] is True and math.isfinite(obs['optimizer']['grad_norm']),
                f'step {i}: incomplete work or unsuccessful/non-finite optimizer update')
        loss = obs['memory_loss']
        require(isinstance(loss, dict) and bool(loss) == (candidate['logical_rank'] in case.stage_ranks(case.pp-1))
                and all(type(v) in (int, float) and math.isfinite(v) for v in loss.values()), f'step {i}: missing or non-finite loss')
        require(sorted(obs.get('updated_parameters', [])) == sorted(p['name'] for p in ref['grads_before_optimizer'])
                and bool(obs.get('updated_parameters')), f'step {i}: incomplete optimizer dispatch')
        import torch
        from audit_old_dense_work import tensor_identity
        boundary = obs['returned_loss']
        require(loss.keys() == boundary.keys(), f'step {i}: loss keys differ from returned boundary')
        for key, value in loss.items():
            scalar = torch.tensor(value, dtype=getattr(torch, boundary[key]['dtype'].removeprefix('torch.')), device='cpu')
            require(scalar.item() == value and tensor_identity(scalar) == boundary[key],
                    f'step {i}: scalar loss differs from returned boundary')
        check_pipeline_posts(case, candidate['logical_rank'], obs)
        for recorded, delivered in zip(ref['pipeline'], obs['pipeline'], strict=True):
            for field in ('input', 'output_gradient'):
                require(recorded[field] == delivered[field], f'step {i}: {field} destination differs from native wire')
        for field in fields:
            check_digests(obs[field])
            compare(identity(ref[field]), identity(obs[field]), (field,))
        rank = candidate['logical_rank']
        reductions = obs['memory_reductions']
        require([r['ordinal'] for r in reductions] == list(range(ref['collective_count'])) and
                all(r.get('live_result_matches') is True for r in reductions),
                f'step {i}: incomplete memory reduction evidence')
        loss_outputs = [r for r in reductions if r['role'] == 'loss']
        require(len(loss_outputs) == len(loss) <= 1, 'Missing or extra loss reduction')
        if loss_outputs:
            val = loss_tensor(loss_outputs[0])
            ratio = val[0] / val[1]
            key, = loss
            require(ratio.item() == loss[key] and tensor_identity(ratio) == boundary[key],
                    'Loss reduction ratio differs from returned loss')
        sends = obs.get('context_local_sends', [])
        if case.context_operands:
            from context_operands import audit_receives, audit_sends
            audit_receives(rank, ref['context_exchanges'], obs['context_receives'])
            audit_sends(case, rank, i, sends)
            from context_operands import wire_key
            native_sends = {wire_key(row['endpoint']): row
                            for row in ref['context_exchanges'] if row['endpoint']['comm_func'] == 'isend'}
            for row in sends:
                ep = row['endpoint']
                native = native_sends[wire_key(ep)]
                changed = row['defined_sha256'] != native['defined_sha256']
                require((not changed or row['raw_sha256'] != native['raw_sha256']) and
                        digest(row['defined_sha256']) and changed == ('defined_difference' in row) and
                        (not changed or context_may_differ(ep, changed_weights)), 'Forbidden or missing context difference')
                if changed:
                    # Derive the shape of the defined view without allocating its payload.
                    layout = native['layout']
                    shape = list(spec.defined(torch.empty(ep['input__shape'], device='meta'), ep, layout).shape)
                    check_distance(row['defined_difference'], shape, ep['input__dtype'], slice(None))
                require((row['raw_sha256'] != native['raw_sha256'] and not changed) ==
                        (row.get('only_undefined_or_signed_zero') is True), 'Unexplained context wire fingerprint')
        previous, following = case.pipeline_neighbors(rank)
        observed = [(s['microbatch'], s['field'], s['peer']) for s in obs['pipeline_send_differences']]
        expected = [(j, field, peer) for j, pair in enumerate(zip(ref['pipeline'], obs['pipeline'], strict=True))
                    for field, peer in (('input_gradient', previous), ('output', following)) if peer is not None
                    and identity(pair[0][field]) != identity(pair[1][field])]
        require(sorted(observed) == sorted(expected), f'step {i}: incomplete pipeline send differences')
        for row in obs['pipeline_send_differences']:
            leaf = ref['pipeline'][row['microbatch']][row['field']]
            require(row['step'] == i, 'Misplaced pipeline statistic')
            check_distance({k:v for k,v in row.items() if k not in ('step','microbatch','peer','field')},
                           leaf['shape'], leaf['dtype'], slice(None))
        steps.append(dict(ordinal=i, changed_input_weights=changed_weights, state_differences=differences,
                          reductions=reductions, pipeline_sends=obs['pipeline_send_differences'],
                          context_sends=sends, loss=loss))
        changed_weights = identity(ref['model_weights_after_optimizer']) != identity(obs['model_weights_after_optimizer'])
    return dict(completed_iterations=len(steps), finite=True, steps=steps)


def read_memory(case, rank, artifact, audit, reference, qualification, qualification_sha):
    from context_operands import qualified_reductions, seal
    require_header(case, artifact)
    require(artifact.get('passed') is True and artifact.get('execution_completed') is True and
            artifact.get('case') == case.name and artifact.get('rank') == audit.get('logical_rank') == rank and
            audit.get('case') == reference.get('case') == case.name and reference.get('logical_rank') == rank and
            artifact.get('pilot_steps') == artifact.get('recorded_state_steps') == case.steps and
            artifact.get('qualification_sha256') == qualification_sha and not any(
                k in artifact for k in ('timing_mode', 'comparison', 'attention_replay', 'budget_diagnostic')) and
            artifact.get('pipeline_receives') == case.steps * case.pipeline_receives_per_step(rank),
            'Incomplete or foreign memory pilot')
    require(qualification['attention_settings'][rank] == reference['attention_setting'],
            'Qualified attention setting differs from the native rank audit')
    require(artifact.get('memory_comparison') == compare_memory(reference, audit, case), 'Memory comparison differs from rank audit')
    inventory = qualified_reductions(case, rank, qualification, [s['collective_count'] for s in reference['steps']])
    for expected, step in zip(inventory, audit['steps'], strict=True):
        changed = artifact['memory_comparison']['steps'][step['iteration']]['changed_input_weights']
        for native, actual in zip(expected, step['memory_reductions'], strict=True):
            require(valid_shape(actual.get('shape')) and all(native[k] == actual[k] for k in ('ordinal','op','members','role','dtype','shape')),
                    'Reduction call, role or layout differs from qualification')
            lanes = reduction_lanes(native['role'], changed)
            for operand in ('input', 'output'):
                key = operand + '_sha256'
                stats = actual[operand + '_difference']
                if protected_tail(native['role']) is not None:
                    protected = operand + '_protected_sha256'
                    require(digest(actual.get(protected)) and actual[protected] == native[protected],
                            'Protected reduction lane differs from qualification')
                require(digest(actual[key]) and (stats is None) == (native[key] == actual[key]),
                        'Missing reduction difference or invalid digest')
                if stats is not None:
                    check_distance(stats, native['shape'], native['dtype'], lanes)
            require(actual['input_difference'] is not None or actual['output_difference'] is None,
                    'Unchanged reduction operands gave a different result')
            if native['role'] == 'loss':
                check_loss_reduction(native, actual, rank)
    if case.context_operands:
        inventories = [seal(step['context_exchanges']) for step in reference['steps']]
        require(inventories == qualification['context_manifest']['ranks'][rank]['steps'],
                'Native receiver wires differ from qualified context inventory')
        require(artifact.get('context_manifest_sha256') == seal(qualification['context_manifest']),
                'Memory context manifest differs from qualification')
