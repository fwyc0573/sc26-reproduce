"""Check directed CP endpoints from one coarse forward/backward command across ranks."""

from collections import Counter
import sys

from target_dense_timing_matrix import ROOT, expected_counts

sys.path.insert(0, str(ROOT / 'megatron-sim-engine'))
from build_active_compute_trace import trace_utils

PARENT_BASIS = 'inclusive_of_exchanges_and_waits'


def parse_megatron_cmd(command, rank):
    # Use the checkout's trace grammar; the CP reader also forbids duplicated fields.
    name, payload = command.split('(', 1)
    if not payload.endswith(')'):
        raise ValueError(f'Rank {rank} parent {name}: incomplete command')
    fields = {}
    for key, value in trace_utils.split_top_level_trace_fields(payload[:-1]):
        if key in fields:
            raise ValueError(f'Rank {rank} parent {name}: duplicate command field {key}')
        fields[key] = trace_utils.parse_trace_value(value)
    return name.strip(), fields


def capture_memberships(placement):
    # Capture calls the dense gradient group (DP including CP) dp.
    return {key: getattr(placement, axis + '_groups') for key, axis in
            (('cp', 'cp'), ('dp', 'dp_cp'), ('tp', 'tp'), ('exp', 'exp'), ('ep', 'ep'), ('mp', 'mp'), ('pp', 'pp'))}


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
