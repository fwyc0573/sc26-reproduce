"""Check directed CP endpoints from one coarse forward/backward command across ranks."""

from collections import Counter
from hashlib import sha256
import json
import sys

from target_dense_timing_matrix import ROOT, expected_counts

sys.path.insert(0, str(ROOT / 'megatron-sim-engine'))
from src.core.megatron_trace import parse_megatron_cmd
from src.core.context_trace import AttentionReplay, PARENT_BASIS, capture_memberships, match_exchanges, read_children, trace_fields


def rank_commands(case, rank, raw, commands, *, offsets=None):
    """Read in simulator order. PP writes only TXT; each other CMD also has a sidecar row."""
    inventory = expected_counts(rank, 'on', case)
    pp = inventory['pp_per_measured_step']
    counts = Counter()
    position = 0
    stage = rank // (case.world // case.pp)
    for line_number, line in enumerate(raw.splitlines(), 1):
        try:
            prefix, owner, cmd = line.split(':', 2)
            if prefix != 'rank' or not cmd.endswith(')'):
                raise ValueError('expected rank command')
            owner = int(owner)
            name, fields = parse_megatron_cmd(cmd, rank)
        except ValueError as error:
            raise ValueError(f'Rank {rank} raw line {line_number}: {error}') from error
        where = f'Rank {rank} raw parent {name} at line {line_number}'
        if owner != rank or fields.get('stage_id') != stage:
            raise ValueError(f'{where}: wrong rank {owner} or stage {fields.get("stage_id")}')
        if not isinstance(fields.get('sub_operations'), list) or not all(isinstance(x, str) for x in fields['sub_operations']):
            raise ValueError(f'{where}: invalid sub_operations')
        if name in pp:
            if fields['sub_operations']:
                raise ValueError(f'{where}: unexpected pipeline child 0: {fields["sub_operations"][0]}')
            if (fields.get('group_kind') != 'pp'
                    or fields.get('batch_id') != counts[name] + (offsets or {}).get(name, 0) or counts[name] >= pp[name]):
                raise ValueError(f'{where}: unexpected pipeline record for microbatch {counts[name]}')
        else:
            cmd = commands[position] if position < len(commands) else {}
            if (line != cmd.get('trace') or name != cmd.get('name')
                    or fields['sub_operations'] != cmd.get('sub_operations') or fields.get('duration') != cmd.get('duration_ms')):
                raise ValueError(f'{where}: expected sidecar parent {position}: {cmd.get("name", "<end>")}')
            if name in inventory['coarse_per_measured_step'] and counts[name] == inventory['coarse_per_measured_step'][name]:
                raise ValueError(f'{where}: excess {name} batch {fields.get("batch_id")}')
            position += 1
            if name in ('forward_step', 'backward_step') and not (
                    cmd.get('timing_basis') == fields.get('timing_basis') == PARENT_BASIS):
                raise ValueError(f'{where}: missing inclusive parent timing basis')
        yield name, fields
        counts[name] += 1
    if position != len(commands):
        raise ValueError(f'Rank {rank} raw trace missing sidecar parent {position}: {commands[position]["name"]}')
    expected = inventory['coarse_per_measured_step'] | pp
    if counts != expected:
        raise ValueError(f'Rank {rank} raw parent inventory: expected {expected}, observed {dict(counts)}')


def context_spec(case, settings, expected, arguments):
    from src.core.static_graphs.parallel_group_manager import ParallelGroupManager
    from src.core.static_graphs.rank_manager import RankManager

    groups = ParallelGroupManager(local_size=case.world, world_size=case.world, pp_size=case.pp,
                                  tp_size=case.tp, exp_size=case.ep, cp_size=case.cp)
    ranks = RankManager(groups.get_mpu_info(), case.world, groups.get_all_groups()).get_rank_zoos()
    return dict(context_attention=settings, dtype=expected['params_dtype'],
                invocations=int(arguments[arguments.index('--num-layers') + 1]) // case.pp,
                kv_bytes=2 * expected['micro_batch_size'] * (expected['seq_length'] // case.cp)
                         * settings['num_query_groups'] * settings['kv_channels'] * 2,
                memberships=[capture_memberships(ranks[r]) for r in range(case.world)])


def inspect_capture(case, cloud):
    """Read the single traced step; couple each sample to the actual raw CMD file."""
    from probe_target_model_constructors import expected_control
    from target_timing_cases import training_arguments

    expected = expected_control(case)
    arguments = training_arguments(case, None)
    steps = expected['train_iters']
    commands, ranks = [], []
    for rank in range(case.world):
        path = cloud / 'samples' / f'rank{rank}.json'
        trace = path.with_suffix('.txt')
        sidecar = path.read_bytes()
        report = json.loads(sidecar)
        if not (report['execution_completed'] and report['rank'] == rank and report['case'] == case.name
                and report['arguments'] == arguments and report['resolved_configuration'] == expected
                and report['timing_mode'] == 'on' and len(report['samples']) == steps
                and [s['ordinal'] for s in report['samples'] if s['measured']] == [steps - 1]):
            raise ValueError(f'Incomplete structural capture for rank {rank}')
        from probe_target_model_constructors import check_recorded_attention
        check_recorded_attention(case, report)
        sample = report['samples'][-1]
        if 'capture_error' in sample:
            raise ValueError(f'Rank {rank}: {sample["capture_error"]}')
        raw = trace.read_bytes()
        if rank == 0:
            spec = context_spec(case, report['context_attention'], expected, arguments)
        for name, fields in rank_commands(case, rank, raw.decode(), sample['commands']):
            children = read_children(rank, name, fields, spec['memberships'][rank])
            commands.append((rank, name, fields, children))
        digest = sha256(raw).hexdigest()
        if report.get('trace_sha256') != digest:
            raise ValueError(f'Rank {rank} raw trace SHA-256 differs from its sidecar: {trace.name}')
        ranks.append({'rank': rank, 'report': str(path), 'report_sha256': sha256(sidecar).hexdigest(),
                      'trace': str(trace), 'trace_sha256': digest,
                      **({'attention_setting': report['attention_setting']} if 'attention_setting' in report else {}),
                      'context_attention': report['context_attention']})
    settings = ranks[0]['context_attention']
    if any(row['context_attention'] != settings for row in ranks):
        raise ValueError('Ranks disagree about resolved attention settings')
    sample = AttentionReplay(commands, spec['memberships'], case.microbatches, spec)
    for row in ranks:
        row['bucket_groups'] = [c.fields['group_ranks'] for c in sample.buckets[row['rank']]]
    return ranks, sample.exchange_counts()
