"""Clean screen acquisition contract, shared by the real native and singleton replay entries."""
import argparse
from collections import Counter
from contextlib import closing, contextmanager, ExitStack, nullcontext
from dataclasses import replace
from functools import wraps
from importlib.metadata import version
from itertools import count
import json
import math
import os
import platform
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import threading
import time
from unittest.mock import patch
from uuid import uuid4

from late_peer_plan import digest, require, seal, string_list
from probe_target_model_constructors import check_attention, check_qualified_attention, expected_control
from target_timing_cases import ALLOCATION_POLICY, check_operand_identity, get_case, training_arguments

CASE = 'dense_te_cp2_s4096_pp4_det'
PURPOSE = 'non-acceptance-regime-screen'
# Build identity of the released cu130 wheel in the registered worker interpreter.
TORCH_COMMIT = '70d99e998b4955e0049d13a98d77ae1b14db1f45'
TARGET_MODULES = ('pretrain_gpt', 'megatron.training.training', 'megatron.core.pipeline_parallel.schedules',
                  'megatron.core.extensions.transformer_engine')


def target_files(root):
    return [Path(root) / (name.replace('.', '/') + '.py') for name in TARGET_MODULES]


def check_target_sources(child, business):
    command, = business['commands']
    argv = command['command']
    require(argv.count('--target-source') == 1, 'ambiguous released target')
    released = Path(argv[argv.index('--target-source') + 1]); executed = Path(child['target_source'])
    def relative(root, hashes):
        require(root.is_absolute(), 'missing absolute target root')
        return {Path(k).relative_to(root): v for k,v in hashes.items() if Path(k).is_relative_to(root)}
    pins = relative(released, business['context_source_sha256'])
    require(set(target_files('.')).issubset(pins) and all(re.fullmatch('[0-9a-f]{64}', v) for v in pins.values())
            and relative(executed, child['source_sha256']) == pins, 'native target sources differ from release')


def gpu_uuid(uuid):
    value = uuid.lower().removeprefix('gpu-') if isinstance(uuid, str) else ''
    require(re.fullmatch(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', value), 'invalid GPU UUID')
    return value


def parse_bus_location(text):
    # NVML pads the 16-bit PCI domain to eight digits; Nsight normally uses four.
    match = isinstance(text, str) and re.fullmatch(r'(?:0000)?([0-9a-fA-F]{4}):([0-9a-fA-F]{2}):([01][0-9a-fA-F])\.([0-7])', text)
    require(match, f'invalid PCI bus location: {text!r}')
    return tuple(int(field, 16) for field in match.groups())


def normalize_bus_location(text):
    return '%04x:%02x:%02x.%x' % parse_bus_location(text)


def executing_board(uuid):
    lines = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,name,pci.device_id,pci.bus_id,driver_version',
                                     '--format=csv,noheader'], text=True).splitlines()
    matches = []
    for line in lines:
        card, model, pci, bus, driver = (field.strip() for field in line.split(','))
        if gpu_uuid(card) == gpu_uuid(uuid):
            matches.append(dict(uuid=card, model=model, pci_device_id=pci, pci_bus_id=normalize_bus_location(bus), driver=driver))
    require(len(matches) == 1, 'executing GPU missing or ambiguous in driver inventory')
    return matches[0]



def ref(path):
    return dict(path=str(Path(path).resolve()),sha256=digest(path))


def load(ref):
    path = Path(ref['path'])
    require(path.is_file() and digest(path)==ref['sha256'], 'missing or changed acquisition artifact: '+str(path))
    return json.loads(path.read_bytes())


def declaration(reference, case):
    p = load(reference)
    validate_window(p, case)
    cpu = p.get('rank_cpu')
    require(isinstance(cpu, list) and len(cpu) == case.world and all(isinstance(c, dict) and
            c.keys() == {'omp','mkl','torch','affinity_count'} and
            all(isinstance(c[k], str) and re.fullmatch(r'[1-9][0-9]*', c[k]) for k in ('omp','mkl')) and
            all(type(c[k]) is int and c[k] > 0 for k in ('torch','affinity_count')) for c in cpu),
            'missing or invalid per-rank host settings')
    excluded_runs = string_list(p.get('excluded_runs'), 'excluded_runs')
    string_list(p.get('excluded_sha256'), 'excluded_sha256')
    replay_runs = string_list(p.get('replay_runs'), 'replay_runs')
    runs = [p.get('native_run'), *replay_runs]
    require(p['purpose']==PURPOSE and p['case']==case.name==CASE and
            all(isinstance(r,str) and r and r == r.strip() and '|' not in r for r in runs) and
            len(set(runs))==len(runs)==case.world+1 and
            not set(runs).intersection([case.marker,case.native_marker,case.operand_marker,*excluded_runs]),
            'wrong clean acquisition plan, window or run')
    return p


def validate_window(plan, case):
    pilot = plan['pilot_steps']; warmup = plan['warmup_steps']; steps = plan['steps']
    require(plan['purpose'] == PURPOSE and plan['case'] == case.name == CASE and case.attention_deterministic and
            (pilot is None or type(pilot) is int) and pilot == case.pilot_steps and
            type(warmup) is int and 0 <= warmup < case.steps and steps and steps == sorted(set(steps)) and
            all(type(s) is int and warmup <= s < case.steps for s in steps) and
            plan['configuration_sha256'] == digest(case.configuration), 'wrong clean acquisition window or configuration')


def recorded_case(case, business):
    # Wire admission checks absolute immutable paths. Keep its original configuration pin
    # when the released recorder ran in another worktree, after checking both copies.
    pins = [Path(k) for k in business['context_source_sha256'] if Path(k).parts[-2:] == case.configuration.parts[-2:]]
    require(len(pins) == 1 and digest(pins[0]) == digest(case.configuration) == business['context_source_sha256'][str(pins[0])],
            'unbound recorded configuration')
    return replace(case, configuration=pins[0])


def warmed_window(plan):
    return plan['warmup_steps'] == 5 and all(5 <= s <= 14 for s in plan['steps'])


OBSERVER = 'regime-observer-v1'
TRANSPORT = 'regime-transport-v1'
CP_PARTS = ('validate', 'restore', 'retire')


def cp_label(rank, step, phase, mb, invocation, turn, part):
    return (f'scaling_replay_io|rank={rank}|step={step}|cp={phase}:{mb}:{invocation}:{turn}'
            f'|part={part}')


def general_label(rank, step, kind, index):
    return f'scaling_replay_io|rank={rank}|step={step}|kind={kind}|index={index}'


def general_ranges(capture, rank, kind, nvtx):
    """One scope per pipeline boundary / qualified reduction, in its observed CMD."""
    counts = Counter()
    def region():
        sample = capture.current
        if sample is None:
            return nullcontext()
        step = sample['ordinal']
        label = general_label(rank, step, kind, counts[step])
        return bracket(sample, step, label)
    @contextmanager
    def bracket(sample, step, label):
        with nvtx.range(label):
            counts[step] += 1
            command = capture.active_command
            owner = command.cmd_uid if command and command.name_cmd in ('forward_step','backward_step','optimizer_step') else None
            sample.setdefault('restore_owners', {})[label] = owner
            yield
    return region


def qualified_inventory(case, rank, step, sample, expected_digest):
    from context_operands import check_step, protocol
    spec = protocol(case)
    rows = sample['context_exchanges']
    require(check_step(spec, rank, step, rows) == expected_digest, 'qualified exchange inventory changed')
    cuts = {}; payloads = {}; dispatch = {}; calls = Counter()
    for row in rows:
        ep = row['endpoint']; phase = ep['pass']; layout = row['layout']
        require(layout == dispatch.setdefault(phase, layout) and
                (layout['backend'].isdecimal() or layout['backend'] in ('flash2','flash3','flash4')),
                'unresolved or varying qualified TE dispatch')
        if ep['comm_func'] == 'irecv':
            mb = ep['microbatch']; calls[phase] += 1
            for part in CP_PARTS:
                label = cp_label(rank, step, phase, mb, ep['invocation'], ep['round'], part)
                cuts[label] = (phase, mb)
                if part == 'restore':
                    payloads[label] = ep['payload_bytes']
    # The PP wrapper runs once per forward and backward boundary (even at a terminal stage).
    n = sample['collective_count']
    require(type(n) is int and n >= 0, 'invalid native reduction inventory')
    general = {general_label(rank,step,kind,i) for kind,count in
               [('pipeline', 2*case.microbatches), ('reduction', n)] for i in range(count)}
    return dict(dispatch=dispatch, calls=dict(calls), cp=cuts, payloads=payloads, general=general)


def workload(plan,case,rank, *, samples=None, inventory=None):
    """Validate the released inventory offline; producers and receipt readers also reopen the rank audit."""
    from context_operands import require_owner_release
    from target_dense_timing_matrix import check_frozen_native_inputs
    validate_window(plan, case)
    q = load(plan['qualification']); b = load(plan['native_operands']); owner = load(plan['qualification_release'])
    require_owner_release(case, owner, rank, native_business_sha=plan['native_operands']['sha256'])
    native = load(plan['native_release']); verified = load(plan['native_verified'])
    check_operand_identity(case, q, b, native)
    business = plan['native_operands']['sha256']
    files = {key: Path(plan[ref_key]['path']) for key, ref_key in (
        ('native_business', 'native_operands'), ('native_submission', 'native_release'), ('native_verified', 'native_verified'))}
    check_frozen_native_inputs(case, files, native, verified, owner, business_digest=business)
    require(native['case'] == case.name and native['marker'] == case.native_marker and native.get('pilot_steps') == case.pilot_steps and
            native['configuration_sha256'] == plan['configuration_sha256'] and verified.get('pilot_steps') == case.pilot_steps and
            owner['marker'] == case.operand_marker and type(owner['gpu']) is int and owner['gpu'] == 0 and
            owner['native_business_sha256'] == business and
            not {native['name'], owner['name']}.intersection([plan['native_run'], *plan['replay_runs']]),
            'foreign operand release')
    manifest = q['context_manifest']
    require(q['case']==b['case']==manifest['case']==case.name and q['passed'] is True and q['execution_completed'] is True and
            b['qualified_native_operands'] is True and b['execution_completed'] is True and
            q['native_business_sha256']==manifest['native_business_sha256']==business and
            b['configuration_sha256']==plan['configuration_sha256'] and
            q.get('pilot_steps')==b.get('pilot_steps')==manifest['pilot_steps']==case.pilot_steps and
            q['steps']==case.steps and q['ranks']==case.world and q['total_rank_steps']==b['total_rank_steps']==case.world*case.steps and
            training_arguments(case,b)==training_arguments(case,None), 'foreign or incomplete clean workload')
    check_qualified_attention(case,b,q)
    require([v['rank'] for v in manifest['ranks']] == list(range(case.world)) and
            plan['rank_audit_sha256'] == [v['audit_sha256'] for v in manifest['ranks']] == [v['report_sha256'] for v in b['ranks']],
            'foreign workload audit inventory')
    member = b['ranks'][rank]; audit = dict(path=member['report'],sha256=member['report_sha256'])
    require([v['ordinal'] for v in member['steps']] == list(range(case.steps)) and
            manifest['ranks'][rank]['steps'] == [v['context_sha256'] for v in member['steps']], 'foreign rank inventory window')
    if inventory is not None or samples is not None:
        record = load(audit)
        require(record['case']==case.name and record['logical_rank']==record['physical_rank']==rank and record['execution_completed'] is True and
                len(record['steps'])==case.steps and record['attention_setting']==member['attention_setting'], 'foreign workload rank audit')
        if inventory is not None:
            for step in plan['steps']:
                inventory[step] = qualified_inventory(case, rank, step, record['steps'][step], member['steps'][step]['context_sha256'])
        if samples is not None:
            fields = ('iteration','forward_count','backward_count','optimizer_count')
            require(len(samples)==case.steps and all(s['ordinal']==i and s['measured'] is (i >= plan['warmup_steps']) and
                    all(s[k]==reference[k] for k in fields) for i,(s,reference) in enumerate(zip(samples,record['steps']))),
                    'observed workload differs from rank audit')
    return audit['sha256']


def launch_label(binding):
    return 'regime-acquisition-v1|binding='+seal(binding)


def check_binding(binding, plan_ref, plan, case, mode, rank, child):
    require(mode in ('native','replay'), 'unknown clean acquisition mode')
    run = plan['native_run'] if mode=='native' else plan['replay_runs'][rank]
    require(isinstance(child['samples'],list),'missing producer samples')
    inventory = {}
    lineage = workload(plan,case,rank,samples=child['samples'],inventory=inventory)
    require(all(binding.get(k)==v for k,v in dict(plan_sha256=plan_ref['sha256'],purpose=PURPOSE,case=case.name,
            run=run,mode=mode,rank=rank,pilot_steps=case.pilot_steps,warmup_steps=plan['warmup_steps'],steps=plan['steps'],workload_sha256=lineage).items()),
            'foreign acquisition, workload or window')
    observations = child['regime_screen']['dispatch_samples']
    require(set(observations) == {str(i) for i in inventory} and all(
        observations[str(i)] == dict(dispatch=v['dispatch'], calls=v['calls']) and binding['dispatch'] == v['dispatch']
        for i, v in inventory.items()), 'clean resolved TE dispatch differs from qualified exchanges')
    if mode == 'replay':
        for i, v in inventory.items():
            owners = child['samples'][i].get('restore_owners', {})
            require(owners.keys() == v['general'], 'incomplete qualified pipeline or reduction restore inventory')
            v['owners'] = owners
    require(binding['backend']==('nccl' if mode=='native' else 'fake') and binding['logical_world']==case.world and
            binding['logical_rank']==rank and binding['physical_devices']==(case.world if mode=='native' else 1),
            'wrong native or singleton replay launch')
    members=binding['members']; ranks=[x['rank'] for x in members]
    require(ranks==(list(range(case.world)) if mode=='native' else [rank]) and
            len({x['pid'] for x in members})==len({gpu_uuid(x['uuid']) for x in members})==len(ranks) and
            all(type(m['pid']) is int and m['pid'] > 0 and type(m.get('cuda_device')) is int and 0 <= m['cuda_device'] < binding['physical_devices']
                and re.fullmatch('[a-f0-9]{32}',m['process_token']) for m in members) and
            len({m['process_token'] for m in members})==len(ranks) and
            binding['pid']==members[ranks.index(rank)]['pid'], 'ambiguous acquisition membership')
    regime = binding['runtime']
    board = binding['board']; policy = ALLOCATION_POLICY['runtime']; business = load(plan['native_operands'])
    member = members[ranks.index(rank)]
    require(type(binding.get('cuda_device')) is int and binding['cuda_device'] == member['cuda_device'] and
            len({normalize_bus_location(m.get('pci_bus_id')) for m in members}) == len(ranks) and
            normalize_bus_location(board.get('pci_bus_id')) == normalize_bus_location(member['pci_bus_id']),
            'inconsistent executing CUDA device or PCI bus location')
    require(gpu_uuid(board['uuid']) == gpu_uuid(member['uuid']) and
            board['model'] == regime['device'] == policy['model'] and regime['capability'] == [9,0] and
            board['pci_device_id'].lower() == ALLOCATION_POLICY['pci_device_id'].lower() and
            board['driver'] == policy['driver'] and regime['libraries'] == policy['libraries'] and
            regime['interpreter'] == policy['interpreter'] and regime['python'] == policy['python'] and
            regime['torch'] == child['torch'] == business['torch'] == policy['libraries']['torch'] + '+cu130' and
            regime['cuda'] == '13.0' and regime['torch_commit'] == TORCH_COMMIT and
            regime['te'] == policy['libraries']['transformer-engine'], 'wrong executing GPU or runtime build')
    require(binding['cpu'] == plan['rank_cpu'][rank] and
            all(type(binding['cpu'][k]) is int for k in ('torch','affinity_count')), 'wrong per-rank host settings')
    if mode == 'native':
        check_target_sources(child, business)
    require(child.get('pilot_steps') == case.pilot_steps and child['warmup_steps'] == plan['warmup_steps'] and child['execution_completed'] is True and child['case']==case.name and child['rank']==rank and
            child['arguments']==training_arguments(case,None) and child['timing_mode']=='nvtx' and
            child['resolved_configuration']==expected_control(case) and child['attention_setting']==binding['attention_setting'] and
            not {'late_peer','fit_memory','audit','budget_diagnostic','attention_replay'}.intersection(child),
            'foreign producer or model readback')
    check_attention(case,child['attention_setting'])
    expected = training_arguments(case,None)
    require(all(binding['model'][flag]==int(expected[expected.index('--'+flag.replace('_','-'))+1])
                for flag in ('num_layers','hidden_size','ffn_hidden_size','num_attention_heads')),
            'foreign constructed model dimensions')
    require(binding['environment']==dict(CUDA_DEVICE_MAX_CONNECTIONS='1',NVTE_ALLOW_NONDETERMINISTIC_ALGO='0'),
            'foreign clean producer environment')
    if mode=='replay':
        require(child['passed'] and child['qualification_sha256']==plan['qualification']['sha256'] and
                binding['workload_sha256'] in child['source_sha256'].values() and
                child['recorded_steps']==case.steps and child['pipeline_receives']==case.steps*case.pipeline_receives_per_step(rank),
                'unmatched singleton replay operands or schedule')
    return inventory


def dispatch_sites():
    from transformer_engine.pytorch.attention.dot_product_attention import context_parallel as te
    from late_peer_native import pinned_attention
    return te, pinned_attention(te)


@contextmanager
def observe_dispatch(case, rank, step, nvtx, *, native=False):
    """Read the resolved layout at the same TE send/receive sites in both clean jobs."""
    from context_operands import protocol
    spec = protocol(case); te, fn = dispatch_sites()
    phases = {fn.forward.__code__: 'forward', fn.backward.__code__: 'backward'}
    original = te.flash_attn_p2p_communicate
    layouts = {}; calls = Counter(); sequence = count()
    @wraps(original)
    def post(*args, **kwargs):
        coordinate = f'|rank={rank}|step={step}|index={next(sequence)}'
        with nvtx.range(OBSERVER + coordinate):
            frame = sys._getframe(1)
            phase = phases.get(frame.f_code)
            require(phase is not None, 'unknown TE dispatch site')
            layout, _ = spec.layout_and_round(phase, frame.f_locals)
            del frame
            require(layout == layouts.setdefault(phase, layout), 'changed resolved TE dispatch within sample')
            calls[phase] += 1
        if native:
            # This scope is charged to the parent. Its index identifies the call even
            # when unrelated collectives on the same thread also use nccl:coalesced.
            with nvtx.range(TRANSPORT + coordinate):
                return original(*args, **kwargs)
        return original(*args, **kwargs)
    with patch.object(te, 'flash_attn_p2p_communicate', post):
        yield dict(dispatch=layouts, calls=calls)


@contextmanager
def installed(path, case, rank, capture, torch, report, *, replay=None):
    import megatron.training.training as training
    from late_peer_native import calibration_stream, raw_ns, clock_marker, cpu_settings
    reference = ref(path); plan = declaration(reference,case); steps = plan['steps']
    require(capture.timing_mode=='nvtx' and capture.warmup_steps==plan['warmup_steps'], 'clean capture needs measured NVTX steps')
    mode = 'native' if replay is None else 'replay'
    torch.set_num_threads(plan['rank_cpu'][rank]['torch'])  # Before any warmup; read back on the issuing thread.
    inventory = {}
    lineage = workload(plan,case,rank,inventory=inventory)
    if replay is not None:
        require(replay==(plan['qualification']['sha256'],plan['native_operands']['sha256'],lineage),
                'replay did not load the planned operands')
    record = report['regime_screen'] = dict(plan=reference,raw={},dispatch_samples={},raw_resolution_ns=max(1,math.ceil(
        time.clock_getres(time.CLOCK_MONOTONIC_RAW)*1e9)))
    original = training.train_step
    stream = None
    @wraps(original)
    def step(*args,**kwargs):
        nonlocal stream
        ordinal = len(capture.samples)
        if ordinal not in steps:
            return original(*args,**kwargs)
        cuda = torch.cuda; dist = torch.distributed
        run = plan['native_run'] if mode=='native' else plan['replay_runs'][rank]
        if ordinal==steps[0]:
            from megatron.training import get_args
            model_args = get_args()
            model = {k:getattr(model_args,k) for k in ('num_layers','hidden_size','ffn_hidden_size','num_attention_heads')}
            backend = dist.get_backend(); physical = cuda.device_count()
            require(backend==('nccl' if mode=='native' else 'fake') and physical==(case.world if mode=='native' else 1)
                    and dist.get_rank()==rank and dist.get_world_size()==case.world, 'wrong clean process group')
            # PIDs and assigned GPUs can repeat after a worker/container restart.
            cuda_device = int(cuda.current_device())
            stream = stack.enter_context(calibration_stream(cuda, cuda_device))
            props = cuda.get_device_properties(cuda_device)
            board = executing_board(str(props.uuid))
            require((props.pci_domain_id, props.pci_bus_id, props.pci_device_id) == parse_bus_location(board['pci_bus_id'])[:3],
                    'CUDA device PCI location differs from driver inventory')
            packages = {k: version(k) for k in ALLOCATION_POLICY['runtime']['libraries']}
            runtime = dict(interpreter=sys.executable, python=platform.python_version(), libraries=packages, device=props.name, capability=[props.major,props.minor], torch=str(torch.__version__),
                           cuda=torch.version.cuda, torch_commit=torch.version.git_version, te=packages['transformer-engine'])
            member = dict(rank=rank,pid=os.getpid(),process_token=uuid4().hex,uuid=str(props.uuid),
                          cuda_device=cuda_device,pci_bus_id=board['pci_bus_id'])
            members = [member]
            if mode=='native':
                members = [None]*case.world
                dist.all_gather_object(members,member)
            record['binding'] = dict(run=run,rank=rank,steps=steps,pilot_steps=case.pilot_steps,warmup_steps=capture.warmup_steps,runtime=runtime,case=case.name,mode=mode,purpose=PURPOSE,
                plan_sha256=reference['sha256'],workload_sha256=lineage,members=members,pid=os.getpid(),
                board=board,cuda_device=cuda_device,cpu=cpu_settings(torch),
                tid=threading.get_native_id(),logical_rank=dist.get_rank(),logical_world=dist.get_world_size(),
                backend=backend,physical_devices=physical,model=model,dispatch=inventory[ordinal]['dispatch'],attention_setting=report['attention_setting'],
                environment={k:os.environ.get(k) for k in ('CUDA_DEVICE_MAX_CONNECTIONS','NVTE_ALLOW_NONDETERMINISTIC_ALGO')})
        def probe(name):
            with cuda.nvtx.range(f'regime-clock-v1|run={run}|rank={rank}|name={name}'):
                if name in ('train0','train1','held'):
                    with cuda.stream(stream):
                        record['raw'][name] = clock_marker(cuda,stream)
                else:
                    record['raw'][name] = raw_ns()
        if ordinal==steps[0]:
            probe('before'); probe('train0'); probe('pre'); probe('during')
        with observe_dispatch(case, rank, ordinal, cuda.nvtx, native=mode=='native') as observed, cuda.nvtx.range(launch_label(record['binding'])):
            result = original(*args,**kwargs)
        require(observed == {k: inventory[ordinal][k] for k in ('dispatch','calls')},
                'observed TE dispatch or exchange count differs from qualification')
        record['dispatch_samples'][str(ordinal)] = observed
        if ordinal==steps[-1]:
            probe('post'); probe('held'); probe('train1'); probe('after')
        return result
    with ExitStack() as stack, patch.object(training,'train_step',step):
        yield


def scopes(conn, label):
    from late_peer_profile import columns
    lookup = 'textId' in columns(conn,'NVTX_EVENTS')
    text = 'coalesce(n.text,s.value)' if lookup else 'n.text'
    join = 'left join StringIds s on s.id=n.textId' if lookup else ''
    return [dict(start=a,end=b,tid=t) for a,b,t in conn.execute(
        f'select start,end,globalTid from NVTX_EVENTS n {join} where {text}=? and end>start order by start',(label,))]


def clock_input(conn, binding, raw, resolution):
    from late_peer_profile import aligned_gpu_marker, one
    marks={name:one(scopes(conn,f'regime-clock-v1|run={binding["run"]}|rank={binding["rank"]}|name={name}'),
                    'missing clean clock scope') for name in raw}
    anchors=[[marks[n]['start'],marks[n]['end'],raw[n]] for n in ('before','pre','during','post','after')]
    markers={n:dict(raw_ns=raw[n],gpu_ns=aligned_gpu_marker(conn,marks[n],binding['pid'])['gpu_ns'])
             for n in ('train0','held','train1')}
    return dict(anchors=anchors,markers=markers,raw_resolution_ns=resolution,
                span_ns=[marks['pre']['end'],marks['post']['start']])


def make_receipt(child_path, sql, output):
    child_ref = ref(child_path); child = load(child_ref); record=child['regime_screen']; binding=record['binding']
    case=get_case(CASE).operand_window(child.get('pilot_steps')); plan=declaration(record['plan'],case); rank=binding['rank']; mode=binding['mode']
    check_binding(binding,record['plan'],plan,case,mode,rank,child)
    checksum=digest(sql)
    with closing(sqlite3.connect(sql.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as conn:
        evidence=clock_input(conn,binding,record['raw'],record['raw_resolution_ns'])
    clock_path=output.with_suffix('.clock.json')
    with clock_path.open('x') as f:
        json.dump(dict(run=binding['run'],rank=rank,sqlite_sha256=checksum,evidence=evidence),f)
    receipt={k:binding[k] for k in ('purpose','mode','case','rank','pilot_steps','warmup_steps','steps','run','runtime','board','cpu','workload_sha256','environment','attention_setting','dispatch')}
    receipt.update(producer=child_ref,configuration_sha256=digest(case.configuration),gpu=binding['physical_devices'],
        execution_completed=True,timing_mode='nvtx',arguments=child['arguments'],sqlite=str(sql.resolve()),sqlite_sha256=checksum,
        sample_prefix='dense_native_sample',calibration=ref(clock_path))
    with output.open('x') as f:
        json.dump(receipt,f)
    return ref(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('child','sqlite','output'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(make_receipt(args.child,args.sqlite,args.output)))
