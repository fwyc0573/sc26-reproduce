"""Registered CP operand inventory, native wire qualification and replay admission (CPU)."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from target_timing_cases import training_arguments


def seal(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def need(ok, rank, exchange, message):
    if not ok:
        raise ValueError(f'CP rank {rank} exchange {exchange}: {message}')


def source_paths(case, target, packages):
    """Paths frozen together at recording; only arithmetic and wire sources gate later use."""
    h = Path(__file__).resolve().parent
    reported = [h / name for name in ('context_operands.py', 'context_operand_runtime.py', 'target_timing_cases.py',
            'capture_target_native.py', 'target_work_audit.py', 'run_target_overlap_operands.py',
            'qualify_target_dense_operands.py', 'target_dense_fake_work.py', 'target_dense_replay.py',
            'target_reduction_capture.py', 'target_dataloader_flags.py', 'dense_reduction_replay.py', 'audit_old_dense_work.py',
            'compare_dense_work_audits.py')] + [
        h.parents[2] / 'megatron/profiler/core020_capture.py', h.parents[2] / 'megatron/profiler/cp_primitives.py',
        h.parents[2] / 'megatron/profiler/cmd.py']
    gating = [case.configuration.resolve(), target / 'pretrain_gpt.py', target / 'megatron/training/training.py',
        target / 'megatron/core/extensions/transformer_engine.py', target / 'megatron/core/pipeline_parallel/schedules.py',
        packages / 'transformer_engine/pytorch/attention/dot_product_attention/context_parallel.py',
        packages / 'transformer_engine/pytorch/attention/dot_product_attention/backends.py',
        packages / 'transformer_engine/pytorch/attention/dot_product_attention/dot_product_attention.py',
        packages / 'torch/distributed/distributed_c10d.py']
    return dict.fromkeys(reported, 'reported') | dict.fromkeys(gating, 'gating')


class CausalPair:
    """Transport and defined lanes of TE's non-FP8 two-rank causal P2P path."""

    rounds = {'forward': ('kv',), 'backward': ('kv', 'dkv')}

    dtype = 'bfloat16'
    # All other sends compare every lane. Axes index the [K/V, *resolved K shape] view.
    partial_send = {'when': {'pass': 'backward', 'role': 'dkv', 'round': 1}, 'source_group_index': 1,
                    'half_axis': {'sbhd': 1, 'bshd': 2}, 'defined_half': 0}

    @property
    def registration(self):
        return {'protocol': self.case.context_operands, 'partial_local_send': self.partial_send}

    @staticmethod
    def parent(capture, phase, rank, members):
        return capture.ExchangeParent(phase, rank, members)

    @staticmethod
    def intercept(capture, group, exchange):
        return capture.intercept_cp(group, lambda candidate: candidate is group, exchange)

    @staticmethod
    def check_post(rank, where, primitive, endpoints):
        need(primitive == 'batch_isend_irecv' and len(endpoints) == 2, rank, where,
             'registered batched pair required before post')

    @staticmethod
    def layout_and_round(phase, frame):
        # Use the installed invocation's post-reshape dimensions, not the Megatron interface default.
        ctx = frame['ctx']
        def get(name):
            return frame[name] if phase == 'forward' else getattr(ctx, name)
        return {'format': get('qkv_format'), 'k': list(get('k_shape')), 'v': list(get('v_shape')),
                'mask': get('attn_mask_type'), 'a2a_size': get('cp_size_a2a'), 'fp8': get('fp8'),
                'dropout': get('dropout_p'), 'deterministic': get('deterministic'),
                'backend': (str(frame['fused_attn_backend']) if get('use_fused_attention') else
                            'flash4' if get('use_flash_attn_4') else 'flash3' if get('use_flash_attn_3') else 'flash2')}, frame['i']

    def __init__(self, case):
        self.case = case
        argv = training_arguments(case, None)
        number = lambda key: int(argv[argv.index(key) + 1])
        self.invocations = number('--num-layers') // case.pp
        self.batch = number('--micro-batch-size')
        self.sequence = number('--seq-length') // case.cp
        self.heads = number('--num-attention-heads')
        self.channels = number('--hidden-size') // self.heads
        self.elements = 2 * self.batch * self.sequence * self.heads * self.channels
        if not (case.dense_te and case.cp == 2 and case.world == case.cp * case.pp and case.tp == case.ep == 1
                and not case.overlap_grad_reduce and '--bf16' in argv and number('--seq-length') % 4 == 0):
            raise ValueError('Unsupported configuration for the causal BF16 pair')

    def members(self, rank):
        return list(self.case.stage_ranks(rank // self.case.cp))

    def expected(self, rank, step, phase, mb):
        members = self.members(rank)
        local = members.index(rank)
        peer = members[1 - local]
        directions = ('isend', 'irecv') if local == 0 else ('irecv', 'isend')
        for inv in range(self.invocations):
            for turn, role in enumerate(self.rounds[phase]):
                for direction in directions:
                    src, dst = (rank, peer) if direction == 'isend' else (peer, rank)
                    yield {'step': step, 'microbatch': mb, 'group': 'cp', 'comm_func': direction,
                           'primitive': 'batch_isend_irecv', 'pass': phase, 'invocation': inv, 'round': turn,
                           'role': role, 'group_ranks': members, 'source_rank': src, 'destination_rank': dst,
                           'input__shape': [self.elements], 'input__dtype': 'torch.' + self.dtype,
                           'payload_bytes': self.elements * 2}

    def check_layout(self, rank, endpoint, layout):
        fmt = layout.get('format')
        shapes = {'bshd': [self.batch, 2, self.sequence // 2, self.heads, self.channels],
                  'sbhd': [2, self.sequence // 2, self.batch, self.heads, self.channels]}
        need(layout.get('deterministic') is self.case.attention_deterministic, rank, endpoint,
             'attention dispatch setting differs from the case')
        need(fmt in shapes and layout.get('k') == layout.get('v') == shapes[fmt]
             and layout.get('mask') == 'causal' and layout.get('fp8') is False
             and layout.get('a2a_size') == 1 and isinstance(layout.get('backend'), str)
             and type(layout.get('deterministic')) is bool and isinstance(layout.get('dropout'), (float, int)),
             rank, endpoint, f'unsupported resolved layout {layout}')

    def partial(self, endpoint):
        rule = self.partial_send
        return (all(endpoint[k] == v for k, v in rule['when'].items()) and
                endpoint['source_rank'] == endpoint['group_ranks'][rule['source_group_index']])

    def defined(self, tensor, endpoint, layout):
        rule = self.partial_send
        if not self.partial(endpoint):
            return tensor
        # TE context_parallel.py:2962-2967,2993-3021: select the written half of each gradient.
        halves = tensor.view(2, *layout['k'])
        return halves.select(rule['half_axis'][layout['format']], rule['defined_half'])


STRATEGIES = {'p2p_causal_bf16_cp2': CausalPair}


def protocol(case):
    if case.context_operands not in STRATEGIES:
        raise ValueError(f'No context operand registration for {case.name}')
    return STRATEGIES[case.context_operands](case)


def send_inventory(endpoints):
    sends = [ep for ep in endpoints if ep['comm_func'] == 'isend']
    # This protocol posts one batched send/receive pair and returns one Work per batch.
    return dict(bytes=sum(ep['payload_bytes'] for ep in sends), batch_handle_counts={'1': len(sends)})


def expected_sends(spec, rank, ordinal):
    return [ep for phase in spec.rounds for mb in range(spec.case.microbatches)
            for ep in spec.expected(rank, ordinal, phase, mb) if ep['comm_func'] == 'isend']


def wire_key(ep):
    return tuple(ep[k] for k in ('step', 'pass', 'microbatch', 'invocation', 'round', 'role',
                                 'source_rank', 'destination_rank'))


def block_name(ep):
    return ('rank{source_rank}/step{step}/{pass}_mb{microbatch}_i{invocation}_r{round}_'
            '{role}_to{destination_rank}.bin').format_map(ep)


def check_step(spec, rank, step, records):
    """Check order within each independently scheduled parent, including endpoint parity."""
    parents = {(phase, mb): iter(spec.expected(rank, step, phase, mb)) for phase in spec.rounds
               for mb in range(spec.case.microbatches)}
    for row in records:
        ep = row['endpoint']
        key = ep.get('pass'), ep.get('microbatch')
        expected = next(parents.get(key, iter(())), None)
        if ep != expected:
            need(expected is not None, rank, ep, 'unexpected endpoint: extra record')
            fields = ','.join(sorted(k for k in ep.keys() | expected.keys() if k not in ep or k not in expected or ep[k] != expected[k]))
            need(False, rank, ep, f'unexpected endpoint ({fields}); expected {expected}')
        spec.check_layout(rank, ep, row['layout'])
        digest = row.get('raw_sha256')
        need(isinstance(digest, str) and len(digest) == 64, rank, ep, 'missing wire digest')
    for entries in parents.values():
        unused = next(entries, None)
        if unused is not None:
            need(False, rank, unused, f"missing endpoint: {unused['pass']} {unused['role']} {unused['comm_func']}")
    return seal(records)


def read_block(directory, row, rank):
    ep = row['endpoint']
    data = read_payload(directory, ep, rank)
    check_payload(data, row, rank)
    return data


def read_payload(directory, ep, rank):
    path = directory / block_name(ep)
    need(path.is_file() and path.resolve().is_relative_to(directory.resolve()), rank, ep, f'missing block {path}')
    with path.open('rb') as stream:
        data = bytearray(ep['payload_bytes'])
        need(stream.readinto(data) == len(data) and not stream.read(1), rank, ep, f'wrong file extent: {path}')
    return data


def check_payload(data, row, rank):
    ep = row['endpoint']
    need(sha256(data).hexdigest() == row['raw_sha256'], rank, ep, f'changed wire bytes: {block_name(ep)}')


def binding(case, business, business_sha, rank, submitted=(), *, checkout=None):
    """Reconstruct the expected certificate from the published native inventory."""
    import target_dense_timing_matrix as timing
    where = 'manifest binding'
    sources = business.get('context_source_sha256', {})
    paths = source_paths(case, timing.TARGET, Path(timing.PYTHON).parents[1] / 'lib/python3.12/site-packages')
    need(business.get('case') == case.name, rank, where, 'wrong case or pilot native receipt: case mismatch')
    need(business.get('pilot_steps') == case.pilot_steps, rank, where, 'wrong case or pilot native receipt: native window mismatch')
    need('exchanges' not in business or business.get('qualified_native_operands'), rank, where,
         'structural exchange capture has no operand inventory')
    need(business.get('qualified_native_operands'), rank, where, 'native operands not qualified')
    need(business.get('execution_completed') and business.get('source_hashes_unchanged')
         and business.get('total_rank_steps') == case.steps * case.world
         and len(business.get('ranks', [])) == case.world, rank, where, 'incomplete native operand capture')
    gated = {str(p) for p, policy in paths.items() if policy == 'gating'}
    local_sources = checkout.local_sources(sources) if checkout is not None else sources
    verdict, drift = timing.target_source_drift(local_sources, submitted, immutable=gated)
    for path in sorted(gated | verdict.keys()):
        need(verdict.get(path), rank, where, f'missing or changed recorded source: {Path(path).name} at {path}')
    spec = protocol(case)  # Validate the config digest before interpreting its bytes.
    need(business.get('context_registration') == spec.registration, rank, where, 'native protocol or lane rule changed')
    groups = []
    for owner, row in enumerate(business['ranks']):
        steps = row.get('steps', [])
        need(row['rank'] == owner and len(steps) == case.steps, owner, where, 'rank/window mismatch')
        hashes = []
        for i, item in enumerate(steps):
            digest = item.get('context_sha256')
            need(item.get('ordinal') == i and isinstance(digest, str) and len(digest) == 64,
                 owner, f'step {i} binding', 'missing native inventory')
            hashes.append(digest)
        groups.append({'rank': owner, 'group': spec.members(owner), 'steps': hashes, 'audit_sha256': row['report_sha256']})
    return {**spec.registration, 'case': case.name, 'pilot_steps': case.pilot_steps,
            'sources': sources, 'native_business_sha256': business_sha, 'ranks': groups}, drift


def admit(case, business, qualified, business_sha, rank, submitted=(), *, checkout=None):
    where = 'manifest binding'
    need(qualified.get('pilot_steps') == case.pilot_steps, rank, where,
         'missing or stale wire qualification: qualification window mismatch')
    expected, drift = binding(case, business, business_sha, rank, submitted, checkout=checkout)
    manifest = qualified.get('context_manifest')
    need(isinstance(manifest, dict), rank, where, 'missing wire manifest')
    need(qualified.get('passed') and qualified.get('execution_completed'), rank, where, 'incomplete wire qualification')
    need(qualified.get('case') == case.name, rank, where, 'wrong case in wire qualification')
    need(qualified.get('native_business_sha256') == business_sha, rank, where, 'stale wire qualification business digest')
    for field in ('protocol', 'partial_local_send', 'ranks'):
        need(manifest.get(field) == expected[field], rank, where, f'wire manifest mismatch: {field}')
    need(manifest == expected, rank, where, 'wrong wire manifest identity or sources')
    return expected, drift


def qualify(case, business, audits, directory, business_sha, submitted=()):
    cert, drift = binding(case, business, business_sha, 'all', submitted)
    spec = protocol(case)
    for rank in range(case.world):
        audit = audits.get(rank, {})
        need(audit.get('case') == case.name and audit.get('logical_rank') == rank
             and len(audit.get('steps', ())) == case.steps, rank, 'manifest binding', 'wrong native rank audit/window')
    require_defined = case.requires_attention_readback and case.pilot_steps is not None
    if case.pilot_steps is not None and not require_defined:
        from probe_target_model_constructors import PRE_READBACK_RECORDER_SHA256, recorder_pins
        pins = recorder_pins(cert['sources'])
        require_defined = not pins or any(pin not in PRE_READBACK_RECORDER_SHA256 for pin in pins)
    files = set()
    for step in range(case.steps):
        wires = defaultdict(dict)
        for rank in range(case.world):
            records = audits[rank]['steps'][step].get('context_exchanges', [])
            digest = check_step(spec, rank, step, records)
            need(digest == cert['ranks'][rank]['steps'][step], rank, f'step {step} binding', 'changed native inventory')
            for row in records:
                ep = row['endpoint']
                if ep['comm_func'] == 'isend':
                    wire = read_block(directory, row, rank)
                    if require_defined or 'defined_sha256' in row:
                        import torch
                        from context_operand_runtime import defined_digest
                        block = torch.frombuffer(wire, dtype=getattr(torch, spec.dtype))
                        need(row.get('defined_sha256') == defined_digest(spec, block, ep, row['layout']),
                             rank, ep, 'incorrect defined send digest')
                    files.add(block_name(ep))
                wires[wire_key(ep)][ep['comm_func']] = (row['raw_sha256'], row['layout'])
        for key, sides in wires.items():
            need('isend' in sides and sides.get('irecv') == sides['isend'], key[-1], key, 'peer wire mismatch')
    for path in directory.rglob('*'):
        if not path.is_dir():
            name = str(path.relative_to(directory))
            need(name in files, name.split('/')[0].removeprefix('rank'), name, 'unreferenced stored block')
    return cert, drift


def _released_owner(case, owner):
    return (isinstance(owner, dict) and owner.get('case') == case.name
            and owner.get('pilot_steps') == case.pilot_steps
            and owner.get('freeze_released') is True
            and type(owner.get('owner_exit_code')) is int and owner['owner_exit_code'] == 0
            and isinstance(owner.get('terminal'), dict)
            and owner['terminal'].get('phase') == 'Succeeded')


def _check_owner_identity(case, owner):
    from target_timing_cases import check_operand_identity
    check_operand_identity(case, owner)


def require_owner_release(case, owner, rank, *, native_business_sha=None):
    """Validate the historical owner's report independently of a selected CP report.

    Historical reports carry completion flags and source pins; source revalidation
    is recorded on the owner receipt. Compare those recorded pins without requiring
    the historical producer's code to match the current consumer checkout.
    """
    def require(ok, message):
        if not ok:
            if case.context_operands:
                need(False, rank, 'manifest binding', message)
            raise ValueError(f'{case.name} rank {rank}: {message}')

    def digest(value):
        return (isinstance(value, str) and len(value) == 64
                and all(c in '0123456789abcdef' for c in value))

    require(_released_owner(case, owner), 'qualification owner is not independently released')
    require('release_error' not in owner and owner.get('source_hashes_unchanged') is True,
            'qualification owner release failed or sources changed')
    require(rank == 'all' or type(rank) is int and rank in range(case.world),
            'qualification consumer rank is outside the registered world')
    report_path = owner.get('qualification_report')
    require(isinstance(report_path, str) and bool(report_path.strip()), 'missing owner qualification report')
    try:
        raw = Path(report_path).read_bytes()
        report = json.loads(raw)
        # Existing callers without a supplied digest consume the registered native report.
        if native_business_sha is None:
            native_business_sha = sha256(case.evidence()['native_business'].read_bytes()).hexdigest()
    except (OSError, ValueError) as error:
        require(False, f'unreadable owner qualification or native report: {error}')
    require(digest(owner.get('qualification_sha256'))
            and owner['qualification_sha256'] == sha256(raw).hexdigest(), 'owner qualification digest mismatch')
    require(isinstance(report, dict) and report.get('passed') is True
            and report.get('execution_completed') is True and 'release_error' not in report,
            'owner qualification report did not complete successfully')
    _check_owner_identity(case, owner)
    _check_owner_identity(case, report)
    require(report.get('case') == case.name and report.get('pilot_steps') == case.pilot_steps
            and all(type(report.get(k)) is int and report[k] == v for k, v in (
                ('ranks', case.world), ('steps', case.steps), ('total_rank_steps', case.world * case.steps)))
            and report.get('native_directory') == owner.get('native_directory') == str(case.native_directory()),
            'owner qualification case, world or training window mismatch')
    require(digest(native_business_sha)
            and report.get('native_business_sha256') == owner.get('native_business_sha256') == native_business_sha,
            'owner qualification native business digest mismatch')
    sources, reported = owner.get('source_sha256'), report.get('source_sha256')
    require(isinstance(sources, dict) and bool(sources)
            and isinstance(reported, dict) and bool(reported)
            and all(isinstance(p, str) and p and digest(d) and sources.get(p) == d for p, d in reported.items())
            and isinstance(owner.get('native_business'), str)
            and sources.get(owner['native_business']) == native_business_sha,
            'missing or inconsistent owner qualification source evidence')
    evidence = owner.get('source_release_evidence')
    require(isinstance(evidence, dict) and evidence.get('name') == owner.get('name')
            and evidence.get('live_phase') == 'Succeeded' and type(evidence.get('owner_exit_code')) is int
            and evidence['owner_exit_code'] == 0 and evidence.get('source_count') == len(sources)
            and evidence.get('source_mount_verified') is True and evidence.get('image_verified') is True,
            'missing or inconsistent owner source release evidence')
    initial = report.get('initial_states')
    require(isinstance(initial, list) and all(isinstance(row, dict) and type(row.get('rank')) is int for row in initial)
            and [row['rank'] for row in initial] == list(range(case.world)),
            'owner qualification rank inventory mismatch')
    if case.context_operands:
        manifest = report.get('context_manifest')
        require(isinstance(manifest, dict) and manifest.get('protocol') == case.context_operands
                and manifest.get('case') == case.name
                and manifest.get('pilot_steps') == case.pilot_steps
                and manifest.get('native_business_sha256') == native_business_sha,
                'owner wire manifest identity mismatch')
        pins, ranks = manifest.get('sources'), manifest.get('ranks')
        require(isinstance(pins, dict) and bool(pins)
                and all(isinstance(p, str) and p and digest(d) and sources.get(p) == d for p, d in pins.items()),
                'missing or inconsistent owner wire source evidence')
        require(isinstance(ranks, list) and len(ranks) == case.world
                and all(isinstance(row, dict) and type(row.get('rank')) is int and row['rank'] == i
                        and row.get('group') == list(case.stage_ranks(i // case.cp))
                        and digest(row.get('audit_sha256')) and isinstance(row.get('steps'), list)
                        and len(row['steps']) == case.steps and all(digest(d) for d in row['steps'])
                        for i, row in enumerate(ranks)), 'owner wire rank or step window mismatch')


def require_release(case, owner, qualification_sha, rank):
    """Validate an owner whose release is bound to the selected report bytes."""
    released = (_released_owner(case, owner) and owner.get('qualification_sha256') == qualification_sha)
    if released:
        _check_owner_identity(case, owner)
        return
    if case.context_operands:
        need(False, rank, 'manifest binding', 'qualification is not the released CPU wire report')
    raise ValueError(f'{case.name} rank {rank}: qualification is not the released CPU operand report')


def inspect_te_stage(model, pp_rank, config, case):
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from transformer_engine.pytorch import DotProductAttention

    attention = [layer.self_attention.core_attention for layer in model.decoder.layers]
    if not (len(attention) == config.num_layers // config.pipeline_model_parallel_size
            and all(isinstance(core, TEDotProductAttention) and isinstance(core, DotProductAttention)
                    and core.attn_mask_type == "causal" and not core.config.sequence_parallel
                    and core.config.context_parallel_size == case.cp for core in attention)
            and model.pre_process == (pp_rank == 0)
            and model.post_process == (pp_rank == config.pipeline_model_parallel_size - 1)):
        raise ValueError("Constructed GPT stage differs from the registered dense causal TE control")
    return {"pp_rank": pp_rank, "layers": len(attention), "core_attention": type(attention[0]).__module__
            + "." + type(attention[0]).__name__, "mask": attention[0].attn_mask_type,
            "pre_process": model.pre_process, "post_process": model.post_process}


def qualified_reductions(case, rank, qualified, counts):
    """Project the qualified group inventory onto this rank's native call order."""
    reductions = [[] for _ in counts]
    for row in qualified['reductions']:
        if rank in row['members']:
            need(row.get('original_inputs_exact') is True and row.get('completed_outputs_exact') is True
                 and len(row['peer_ordinals']) == len(row['members']) and row['step'] in range(case.steps),
                 rank, row.get('step'), 'reduction lacks qualified inputs, output or peer ordinals')
            ordinal = row['peer_ordinals'][row['members'].index(rank)]
            item = dict(ordinal=ordinal, op=row['op'], members=row['members'])
            if case.is_memory_pilot:
                participants = row['participants']
                item.update(dtype=row['dtype'], shape=row['shape'], **participants[row['members'].index(rank)])
                if item['role'] == 'loss':
                    need(len(participants) == len(row['members']) and all(p['role'] == 'loss' for p in participants),
                         rank, row['step'], 'incomplete qualified loss participants')
                    item['member_input_values'] = [p['input_values'] for p in participants]
                    item['member_input_digests'] = [(p['input_sha256'], p['input_protected_sha256']) for p in participants]
            reductions[row['step']].append(item)
    for i, items in enumerate(reductions):
        items.sort(key=lambda item: item['ordinal'])
        need([item['ordinal'] for item in items] == list(range(counts[i])),
             rank, i, 'qualified reduction inventory differs from native')
    return reductions


def rank_witness(case, rank, qualified, qualification_sha, native_rank):
    """Project completion for this registered window (two pilot steps or the full replay)."""
    manifest = qualified['context_manifest']
    need(qualified.get('case') == manifest.get('case') == case.name, rank, 'manifest', 'foreign qualification case')
    inventory = manifest['ranks'][rank]
    need(inventory['rank'] == native_rank['rank'] == rank and inventory['audit_sha256'] == native_rank['report_sha256']
         and len(inventory['steps']) == len(native_rank['steps']) == case.steps, rank, 'manifest', 'wrong native audit/window')
    spec = protocol(case)
    endpoints = case.microbatches * 2 * spec.invocations * sum(map(len, spec.rounds.values()))
    steps = [dict(ordinal=i, inventory_sha256=digest, endpoints_consumed=endpoints)
             for i, digest in enumerate(inventory['steps'])]
    reductions = qualified_reductions(case, rank, qualified, [s['reductions'] for s in native_rank['steps']])
    return dict(qualification_sha256=qualification_sha, context_manifest_sha256=seal(manifest),
                context_steps=steps, reductions=reductions)


def rank_binding(case, rank, qualified, qualification_path, qualification_sha, native_rank):
    need(case.pilot_steps is None, rank, 'manifest', 'wrong native audit/window')
    spec = protocol(case)
    return dict(**rank_witness(case, rank, qualified, qualification_sha, native_rank),
                sources={str(qualification_path): qualification_sha, native_rank['report']: native_rank['report_sha256']},
                context_attention=dict(cp_comm_type='p2p', num_query_groups=spec.heads, kv_channels=spec.channels))


def report_identity(case, rank, report, binding):
    from probe_target_model_constructors import expected_control
    where = 'ordinary report binding'
    need(binding and case.pilot_steps is None and 'pilot_steps' in report and report['pilot_steps'] is None,
         rank, where, 'missing full-window operand identity')
    for key in ('qualification_sha256', 'context_manifest_sha256'):
        need(report.get(key) == binding[key], rank, where, 'wrong '+key)
    need(all(report.get('source_sha256', {}).get(path) == digest for path, digest in binding['sources'].items()),
         rank, where, 'wrong native audit or qualification source')
    need(report.get('context_attention') == binding['context_attention'], rank, where, 'wrong attention topology')
    need(report.get('arguments') == training_arguments(case, None) and report.get('resolved_configuration') == expected_control(case),
         rank, where, 'wrong resolved configuration or training window')


def audit_receives(rank, native, received):
    """Wait order may vary; each qualified receive must have exactly one full-wire witness."""
    expected = {wire_key(row['endpoint']): row for row in native if row['endpoint']['comm_func'] == 'irecv'}
    for row in received:
        ep = row['endpoint']
        peer = expected.pop(wire_key(ep), None)
        need(peer and ep == peer['endpoint'] and row['raw_sha256'] == peer['raw_sha256'],
             rank, ep, 'CP destination differs from native wire or duplicate receive')
    need(not expected, rank, next(iter(expected), None), 'missing CP destination witness')


def audit_sends(case, rank, ordinal, records):
    """Check every strict local-send fingerprint, including the final gradient round."""
    import re
    spec = protocol(case)
    from itertools import groupby, zip_longest
    counts = dict.fromkeys(spec.rounds, 0)
    def parent(row):
        return row['endpoint'].get('pass'), row['endpoint'].get('microbatch')
    for (phase, mb), rows in groupby(records, parent):
        need(phase in counts and mb == counts[phase] and mb < case.microbatches, rank, (ordinal, phase, mb),
             'out-of-order strict local send parent')
        counts[phase] += 1
        expected = (ep for ep in spec.expected(rank, ordinal, phase, mb) if ep['comm_func'] == 'isend')
        for row, ep in zip_longest(rows, expected):
            need(row is not None, rank, ep, 'missing strict local send')
            need(row['endpoint'] == ep and re.fullmatch('[0-9a-f]{64}', row.get('raw_sha256', '')), rank,
                 row['endpoint'], 'wrong strict local send, order or raw fingerprint')
    need(all(n == case.microbatches for n in counts.values()), rank, ordinal, 'missing strict local send parent')
    return len(records)
