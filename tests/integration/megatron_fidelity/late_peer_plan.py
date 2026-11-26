"""Predeclare matched native forward invocations, independently of acceptance repetitions."""
from hashlib import sha256
from pathlib import Path
import re
from uuid import uuid5, NAMESPACE_URL

from context_budget_protocol import measured_window
from context_operands import protocol, seal
from target_timing_cases import get_case, training_arguments

PURPOSE = 'native-late-peer-order'
CONDITIONS = ('undisturbed', 'late-peer', 'sham')
ENV = ('CUDA_DEVICE_MAX_CONNECTIONS', 'TORCH_NCCL_BLOCKING_WAIT', 'NCCL_BLOCKING_WAIT')


def require(ok, message):
    if not ok:
        raise ValueError('Late peer: ' + message)


def digest(path):
    with Path(path).open('rb') as stream:
        checksum = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            checksum.update(chunk)
        return checksum.hexdigest()


def design(spec, marker):
    required = {'case','conditions','microbatch','invocations','delay_ns','signal_timeout_ns','clock_error_ns',
                'control_tolerance_ns','environment','device','te_version','excluded_runs','excluded_sha256'}
    require(not required.difference(spec), f'missing trial inputs: {sorted(required.difference(spec))}')
    case = get_case(spec['case'])
    wire = protocol(case)
    require(re.fullmatch(r'[a-zA-Z0-9_-]+', marker) and marker not in (
        case.marker, case.operand_marker, case.native_marker), 'reserved or invalid marker')
    run = uuid5(NAMESPACE_URL, f'{PURPOSE}/{case.name}/{marker}').hex
    require(not {marker, run}.intersection(spec['excluded_runs']), 'reused acceptance run identity')
    conditions, sites, mb = spec['conditions'], spec['invocations'], spec['microbatch']
    require(set(conditions) == set(CONDITIONS) and len(conditions) == len(CONDITIONS)
            and conditions[0] == 'undisturbed', 'need baseline and both controls')
    require(type(mb) is int and mb in range(case.microbatches) and len(sites) >= 2 * case.cp
            and len(sites) % case.cp == 0 and all(type(i) is int and i in range(wire.invocations) for i in sites)
            and all(b-a > 1 for a,b in zip(sites,sites[1:])), 'need sparse repeated pairs in one microbatch')
    require(all(type(spec[k]) is int and spec[k] > 0 for k in
                ('delay_ns','signal_timeout_ns','clock_error_ns','control_tolerance_ns')), 'invalid clock/delay settings')
    require(set(spec['environment']) == set(ENV) and spec['environment'][ENV[0]] and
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
    return dict(purpose=PURPOSE, marker=marker, run=run, case=case.name, warmup_steps=start,
                steps=start+len(conditions), trials=trials, arguments=args, spec=spec)


def verify_design(plan):
    d = design(plan['spec'], plan['marker'])
    require(all(plan.get(k) == v for k,v in d.items()), 'plan identity or trial schedule differs from registration')
    return get_case(d['case'])


def rank_trials(plan, rank):
    return [t for t in plan['trials'] if rank in t['members']]
