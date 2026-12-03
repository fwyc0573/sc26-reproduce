"""Predeclare matched native forward invocations, independently of acceptance repetitions."""
from hashlib import sha256
import json
from pathlib import Path
import re
from uuid import uuid5, NAMESPACE_URL

from context_budget_protocol import measured_window
from context_operands import protocol, seal
from target_timing_cases import get_case, training_arguments

PURPOSE = 'native-late-peer-order'
CALIBRATION_PURPOSE = 'native-late-peer-calibration'
NCCL_TRANSPORT_ENV = ('NCCL_COMM_BLOCKING', 'NCCL_P2P_DISABLE', 'NCCL_P2P_LEVEL', 'NCCL_SHM_DISABLE', 'NCCL_IB_DISABLE',
                      'NCCL_NET', 'NCCL_PROTO', 'NCCL_ALGO', 'TORCH_NCCL_HIGH_PRIORITY', 'TORCH_NCCL_USE_COMM_NONBLOCKING')
INTERVAL_READER = 'native-work-nsys-v3'
INTERVAL_RULE = 'grouped-work-order-v2'
ATTENTION_ENV = 'NVTE_ALLOW_NONDETERMINISTIC_ALGO'
CONDITIONS = ('undisturbed', 'late-peer', 'sham')
ENV = ('CUDA_DEVICE_MAX_CONNECTIONS', 'TORCH_NCCL_BLOCKING_WAIT', 'NCCL_BLOCKING_WAIT')
DECISION_EXCLUDED_KEYS = ('excluded_runs', 'excluded_sha256')

# Loaded under these names outside the reader's local Python import tree.
READER_HELPERS = {
    'fidelity_nsys_breakdown': 'tests/performance/analyze_nsys_cmd_kernel_breakdown.py',
    'src.core.context_attention': 'megatron-sim-engine/src/core/context_attention.py',
    'src.core.megatron_trace': 'megatron-sim-engine/src/core/megatron_trace.py',
    'src': 'megatron-sim-engine/src/__init__.py',
    'src.core': 'megatron-sim-engine/src/core/__init__.py',
}


def reader_module_paths(entry, required_paths):
    from target_dense_timing_matrix import task_module_sources
    entry = entry.resolve()
    root = entry.parents[3]
    reason = 'changed reader source: unsupported source manifest'
    try:
        local = task_module_sources([entry])
    except (OSError, ValueError) as exc:
        raise ValueError(reason + ': ' + str(exc)) from exc
    helpers = {name: str(root/path) for name, path in READER_HELPERS.items()}
    # The strict walker rejects missing imports itself and also discovers files loaded
    # by path. Each such file must have a named, checked import origin for replay.
    require(all(p.parent == entry.parent or str(p) in helpers.values() for p in local), reason)
    modules = {p.stem: str(p) for p in local if p.parent == entry.parent}
    modules.update(helpers)
    return dict(sorted(modules.items()))


def require(ok, message):
    if not ok:
        raise ValueError('Late peer: ' + message)


def digest(path):
    with Path(path).open('rb') as stream:
        checksum = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            checksum.update(chunk)
        return checksum.hexdigest()


def string_list(value, label):
    require(isinstance(value, list) and all(isinstance(x, str) and x and x == x.strip() for x in value),
            f'invalid {label}')
    return value


def decision_spec(spec):
    return {k: v for k, v in spec.items() if k not in DECISION_EXCLUDED_KEYS}


def decision_spec_sha256(spec):
    return seal(decision_spec(spec))


def registration_spec_path(case_name):
    if case_name == 'dense_te_cp2_s4096_pp4_det':
        return Path(__file__).with_name('frozen_cases') / 'late_peer_s4096_pp4_det.json'


def matches_registration(spec):
    path = registration_spec_path(spec.get('case')) if isinstance(spec, dict) else None
    if path is None:
        return False
    frozen = json.loads(path.read_bytes())
    # Submission may add newly discovered acceptance artifacts to the exclusion lists.
    if not isinstance(spec, dict) or set(spec) != set(frozen):
        return False
    for key, value in frozen.items():
        if key in DECISION_EXCLUDED_KEYS:
            try:
                entries = string_list(spec[key], key)
            except ValueError:
                return False
            if not set(value).issubset(entries):
                return False
        elif type(spec[key]) is not type(value) or spec[key] != value:
            return False
    return True


def design(spec, marker, *, calibration_only=False):
    required = {'case','conditions','microbatch','invocations','delay_ns','signal_timeout_ns','clock_error_ns',
                'control_tolerance_ns','environment','device','te_version','excluded_runs','excluded_sha256'}
    require(isinstance(spec, dict), 'invalid trial spec')
    require(not required.difference(spec), f'missing trial inputs: {sorted(required.difference(spec))}')
    extra = set(spec) - (required | {'rule'})
    require(not extra, f'unknown trial inputs: {sorted(extra)}')
    for key in DECISION_EXCLUDED_KEYS:
        string_list(spec[key], key)
    case = get_case(spec['case'])
    modern = spec.get('rule') == INTERVAL_RULE
    require(modern or ('rule' not in spec and case.name == 'dense_te_cp2'), 'unsupported trial rule for case')
    wire = protocol(case)
    require(re.fullmatch(r'[a-zA-Z0-9_-]+', marker) and marker not in (
        case.marker, case.operand_marker, case.native_marker), 'reserved or invalid marker')
    require(not calibration_only or modern and matches_registration(spec),
            'calibration requires modern frozen registered parameters')
    purpose = CALIBRATION_PURPOSE if calibration_only else PURPOSE
    identity = f'{purpose}/{case.name}/{marker}'
    run = uuid5(NAMESPACE_URL, f'{identity}/{INTERVAL_RULE}/{decision_spec_sha256(spec)}' if modern else identity).hex
    check_exclusions({'spec':spec}, (marker, run))
    conditions, sites, mb = spec['conditions'], spec['invocations'], spec['microbatch']
    require(set(conditions) == set(CONDITIONS) and len(conditions) == len(CONDITIONS)
            and conditions[0] == 'undisturbed', 'need baseline and both controls')
    require(type(mb) is int and mb in range(case.microbatches) and len(sites) >= 2 * case.cp
            and len(sites) % case.cp == 0 and all(type(i) is int and i in range(wire.invocations) for i in sites)
            and all(b-a > 1 for a,b in zip(sites,sites[1:])), 'need sparse repeated pairs in one microbatch')
    require(all(type(spec[k]) is int and spec[k] > 0 for k in
                ('delay_ns','signal_timeout_ns','clock_error_ns','control_tolerance_ns')), 'invalid clock/delay settings')
    require(set(spec['environment']) == set(ENV) and spec['environment'][ENV[0]] == '1' and
            all(spec['environment'][k] in (None,'0','1') for k in ENV[1:]), 'missing/invalid worker settings')
    require(4*spec['clock_error_ns'] < spec['control_tolerance_ns'] < spec['delay_ns'], 'control tolerance must resolve the delay')
    require(spec['device'] and spec['te_version'], 'missing device or TE version')
    start = measured_window(case).start
    trials = []
    for index, condition in enumerate(conditions):
        for stage in range(case.pp):
            members = list(case.stage_ranks(stage))
            for j, inv in enumerate(sites):
                rank = members[j % case.cp]
                peer, = set(members) - {rank}
                trials.append(dict(step=start+index, condition=condition, stage=stage, members=members,
                    receiver=rank, peer=peer, mb=mb, inv=inv, phase='forward', block=0, slot=len(trials)))
    args = training_arguments(case, None)
    args[args.index('--train-iters')+1] = str(start+len(conditions))
    binding = dict(rule=INTERVAL_RULE, attention_environment={ATTENTION_ENV: case.attention_environment},
                   configuration_sha256=digest(case.configuration)) if modern else {}
    if modern:
        binding['registered_policy_eligible'] = not calibration_only and (
            registration_spec_path(case.name) is None or matches_registration(spec))
    return dict(**binding, purpose=purpose, marker=marker, run=run, case=case.name, warmup_steps=start,
                steps=start+len(conditions), trials=trials, arguments=args, spec=spec)


def verify_design(plan, *, allow_calibration=False):
    require(isinstance(plan, dict) and isinstance(plan.get('spec'), dict) and isinstance(plan.get('marker'), str),
            'invalid trial plan')
    calibration = plan.get('purpose') == CALIBRATION_PURPOSE
    if calibration:
        require(allow_calibration and plan.get('registered_policy_eligible') is False,
                'calibration-only plan is not eligible for policy')
    else:
        require(plan.get('registered_policy_eligible', 'rule' not in plan) is True,
                'plan is marked ineligible for registered policy: frozen registered parameters required')
    d = design(plan['spec'], plan['marker'], calibration_only=calibration)
    require(calibration or d.get('registered_policy_eligible', True), 'exploratory plan differs from frozen registered parameters')
    require(all(plan.get(k) == v for k,v in d.items()), 'plan identity or trial schedule differs from registration')
    return get_case(d['case'])


def rank_trials(plan, rank):
    return [t for t in plan['trials'] if rank in t['members']]


def check_attention_path(case, rank, settings):
    from probe_target_model_constructors import check_attention
    setting = settings.get('attention_setting')
    check_attention(case, setting)
    require(setting['environment'] == case.attention_environment and
            settings['environment'][ENV[0]] == '1', 'changed attention/connection environment')
    layout = settings.get('dispatch')
    require(isinstance(layout, dict) and isinstance(layout.get('backend'), str) and
            (layout['backend'].isdecimal() or layout['backend'] in ('flash2', 'flash3', 'flash4')),
            'unresolved native attention backend')
    protocol(case).check_layout(rank, 'observed forward', layout)


def check_exclusions(plan, ids, *, extra_exclusions=None):
    denied = {x for key in DECISION_EXCLUDED_KEYS for x in string_list(plan['spec'][key], key)}
    if extra_exclusions is not None:
        require(isinstance(extra_exclusions, dict), 'invalid exclusions')
        keys = extra_exclusions.keys() & {*DECISION_EXCLUDED_KEYS, 'excluded'}
        require(keys, 'missing exclusions')
        for key in keys:
            denied.update(string_list(extra_exclusions[key], key))
    require(denied.isdisjoint(x for x in ids if x is not None), 'reused acceptance run identity')
    return denied


def check_raw_profiles(raw_sha256, denied, seen):
    require(isinstance(raw_sha256, dict) and raw_sha256 and
            all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in raw_sha256.items()),
            'missing or invalid raw profile digests')
    hashes = raw_sha256.values()
    require(denied.isdisjoint(hashes) and seen.isdisjoint(hashes), 'reused acceptance or duplicate raw profile')
    seen.update(hashes)


def communicator_blocking(option, transport):
    # With an undefined PG option, Torch consults its own fallback before NCCL
    # applies its override. An unset variable is distinct from either explicit mode.
    require(type(option) is int and option in (-2147483648, 0, 1) and
            all(k in transport and transport[k] in (None, '0', '1')
                for k in ('NCCL_COMM_BLOCKING', 'TORCH_NCCL_USE_COMM_NONBLOCKING')),
            'unbound NCCL communicator blocking setting')
    return option


def verify_rank_settings(case, plan, rank, settings, cards, *, modern=False):
    spec = plan['spec']
    require(isinstance(settings, dict) and settings.get('group') == list(case.stage_ranks(rank // case.cp)),
            'wrong rank settings or peer group')
    env = settings.get('environment')
    timeout = settings.get('group_timeout_s')
    require(env == spec['environment'] and settings.get('blocking_wait') is ((env[ENV[1]] or env[ENV[2]] or '0') == '1')
            and settings.get('wait_timeout') == 'kNoTimeout' and isinstance(timeout, (int, float))
            and type(timeout) is not bool and timeout > 0, 'changed wait or connection setting')
    uuid = settings.get('uuid')
    require(isinstance(settings.get('nccl_sha256'), str) and re.fullmatch('[a-f0-9]{64}', settings['nccl_sha256']) and
            settings.get('nccl_build') and settings.get('nccl_runtime') and settings.get('te') == spec['te_version'] and
            isinstance(settings.get('device'), str) and spec['device'] in settings['device'] and
            isinstance(cards, list) and len(cards) == case.world and all(isinstance(c, str) for c in cards) and
            isinstance(uuid, str) and uuid and any(uuid.removeprefix('GPU-').lower() in c.lower() for c in cards),
            'unbound device/build')
    if modern:
        transport = settings.get('transport')
        require(isinstance(transport, dict) and set(transport) == set(NCCL_TRANSPORT_ENV) and
                all(v is None or isinstance(v, str) and v and v == v.strip() and ';' not in v and v != 'None'
                    for v in transport.values()) and all(isinstance(settings[k], list) and
                all(type(n) is int and n >= 0 for n in settings[k]) for k in ('nccl_build','nccl_runtime')),
                'unbound NCCL transport or version')
        communicator_blocking(settings.get('nccl_options_blocking'), transport)
        check_attention_path(case, rank, settings)
        require(settings.get('spec_sha256') == decision_spec_sha256(spec), 'rank decision spec differs from plan')
    return uuid, seal({k: v for k, v in settings.items() if k not in ('group', 'pid', 'uuid')})


def witness_environment(w, rank):
    """Canonical fields a typed measurement must share with every pricing input."""
    data = w['ranks'][rank]; s = data['settings']
    uuid = s['uuid'].lower().removeprefix('gpu-')
    card = [fields for v in w['cards'] if len(fields := v.split(',')) == 4 and uuid and
            fields[1].strip().lower().removeprefix('gpu-') == uuid]
    require(len(card)==1 and len(card[0])==4, 'missing measured peer GPU identity')
    name,uuid,pci,driver = [v.strip() for v in card[0]]
    require(name==s['device'] and 'H800' in name and pci.lower()=='0x232410de' and s['capability']==[9,0],
         'foreign peer hardware')
    priorities = {tuple(r['priorities'][str(k['stream'])] for k in (r['nccl'][0],r['roles']['partial.0'][0],
                  r['roles']['partial.1'][0])) for r in data['invocations'] if r.get('priorities')}
    require(len(priorities)==1 and type(s['high_priority']) is bool and type(s['blocking_wait']) is bool and
         s['blocking_wait'] == ((s['environment']['TORCH_NCCL_BLOCKING_WAIT'] or
         s['environment']['NCCL_BLOCKING_WAIT'] or '0')=='1'), 'unresolved peer wait mode or stream priorities')
    cpu = s.get('cpu', {})
    require(type(cpu.get('affinity_count')) is int and cpu['affinity_count'] > 0 and
         type(cpu.get('torch')) is int and cpu['torch'] > 0 and
         all(k in cpu and (cpu[k] is None or isinstance(cpu[k], str) and cpu[k].strip()) for k in ('omp','mkl')),
         'missing measured CPU thread settings or placement')
    n = str(cpu['torch'])
    threads = n if cpu['omp'] == cpu['mkl'] == n else f"omp={cpu['omp']};mkl={cpu['mkl']};torch={n}"
    return dict(threads=threads, host_placement=f"affinity-count:{cpu['affinity_count']}", device='H800_SXM',driver=driver,torch=s['torch'],torch_commit=s['torch_commit'],cuda=s['cuda'],
                nccl_sha256=s['nccl_sha256'], nccl_build='.'.join(map(str,s['nccl_build'])),
                nccl_runtime='.'.join(map(str,s['nccl_runtime'])),
                nccl_options_blocking=str(communicator_blocking(s.get('nccl_options_blocking'), s['transport'])),
                nccl_transport=';'.join(f'{k}={s["transport"][k]}' for k in NCCL_TRANSPORT_ENV),
                topology=seal(w['topology']), high_priority=str(int(s['high_priority'])),
                stream_priorities=','.join(map(str,priorities.pop())),blocking_wait='blocking' if s['blocking_wait'] else 'stream',
                te=s['te'],connections=s['environment']['CUDA_DEVICE_MAX_CONNECTIONS'],backend=s['dispatch']['backend'],
                layout=s['dispatch']['format'])


def check_stream_priorities(ranks):
    from analyze_nsys_launches import concrete_id
    priorities = set()
    for data in ranks.values():
        for row in data['invocations']:
            if 'unresolved' not in row and all(k in row for k in ('priorities', 'nccl', 'roles')):
                lanes = (row['nccl'][0], row['roles']['partial.0'][0], row['roles']['partial.1'][0])
                # An unidentified stream cannot testify to a priority change. The
                # endpoint ownership check withholds that trial independently.
                if all(concrete_id(k.get('stream')) for k in lanes):
                    priorities.add(tuple(row['priorities'][str(k['stream'])] for k in lanes))
    require(len(priorities) <= 1, 'changed stream priorities')


def capture_plan_sha256(plan):
    # target_dense_timing_matrix.write_json writes the actual capture plan in this encoding.
    return sha256((json.dumps(plan, indent=2, allow_nan=False) + '\n').encode()).hexdigest()


def acquisition_ids(witness):
    return (witness['plan']['run'], witness['plan']['marker'], witness.get('job'), witness.get('plan_sha256'),
            witness.get('profiles_sha256'), witness.get('receipt_sha256'), witness.get('witness_sha256'))


def verify_witness_binding(case, plan, witness, *, exclusions=None):
    require('rule' in plan and (witness.get('reader'), witness.get('rule')) == (INTERVAL_READER, INTERVAL_RULE),
            'witness hash or rule changed')
    excluded = string_list(witness.get('excluded'), 'excluded')
    denied = check_exclusions(plan, ())
    require(denied.issubset(excluded), 'witness omits plan exclusions')
    job = witness.get('job')
    require(isinstance(job, str) and job and job == job.strip(), 'invalid acquisition job')
    for key in ('plan_sha256','profiles_sha256','receipt_sha256','witness_sha256'):
        value = witness.get(key)
        require(isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value), 'invalid acquisition ' + key)
    require(witness['witness_sha256'] == seal({k:v for k,v in witness.items() if k not in ('witness_sha256','verdicts')}),
            'witness hash or rule changed')
    ids = acquisition_ids(witness)
    denied = check_exclusions(plan, ids, extra_exclusions={'excluded': excluded})
    if exclusions is not None:
        denied.update(check_exclusions(plan, ids, extra_exclusions=exclusions))
    ranks = witness.get('ranks')
    require(isinstance(ranks, dict) and set(ranks) == {str(i) for i in range(case.world)}, 'missing interval witness rank')
    seen, uuids, regimes = set(), set(), set()
    for rank in range(case.world):
        data = ranks[str(rank)]
        require(isinstance(data, dict) and isinstance(data.get('invocations'), list), 'invalid rank invocations')
        check_raw_profiles(data.get('raw_sha256'), denied, seen)
        uuid, regime = verify_rank_settings(case, plan, rank, data.get('settings'), witness.get('cards'), modern=True)
        pid = data['settings'].get('pid')
        require(type(pid) is int and pid > 0, 'invalid rank PID')
        raw = data['raw_sha256']
        logs = {k for k in raw if re.fullmatch(rf'nccl\.[^/]+\.{pid}\.log', k)}
        require(len(logs) == 1 and set(raw) == logs | {f'rank{rank}.{ext}' for ext in ('nsys-rep','sqlite','json')}
                and all(re.fullmatch('[a-f0-9]{64}', v) for v in raw.values()), 'incomplete or invalid raw profile inventory')
        trials = {t['slot']: seal(t) for t in rank_trials(plan, rank)}
        rows = data['invocations']
        slots = {r['slot'] for r in rows}
        control_peers = {t['slot'] for t in rank_trials(plan, rank) if t['peer'] == rank and t['condition'] != 'late-peer'}
        # A missing control peer can only produce an unclassified endpoint and a
        # refused trial. Preserve the other endpoints for independent observations.
        require(len(slots) == len(rows) and slots <= trials.keys() and trials.keys() - slots <= control_peers,
                'missing or duplicate trial endpoint')
        settings_hash = seal(data['settings'])
        for row in rows:
            inv = row.get('invocation')
            require(row['rank'] == rank and isinstance(inv, dict) and inv.get('run') == plan['run'] and
                    inv.get('trial') == trials[row['slot']] and inv.get('settings_sha256') == settings_hash,
                    'invocation differs from capture run, trial or settings')
            require(type(inv.get('tid')) is int and (inv['tid'] >> 24) & 0xffffff == pid, 'foreign invocation process')
        uuids.add(uuid)
        regimes.add(regime)
    require(len(uuids) == case.world and len(regimes) == 1, 'duplicate device or inconsistent worker settings')
    require(witness.get('plan_sha256') == capture_plan_sha256(plan), 'attached plan differs from capture digest')
    check_stream_priorities(ranks)
