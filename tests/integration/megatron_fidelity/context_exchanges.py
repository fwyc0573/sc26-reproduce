"""Check directed CP endpoints from one coarse forward/backward command across ranks."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math

from capture_target_native import load_module
from target_dense_timing_matrix import ROOT, expected_counts

TRACE_FORMAT = ROOT / 'megatron-sim-engine/tools/data_prep/common/megatron_trace_utils.py'
trace_format = load_module('cp_trace_format', TRACE_FORMAT)
DIRECTIONS = ('isend', 'irecv')
PARENT_BASIS = 'inclusive_of_exchanges_and_waits'


# Each tuple gives the number of KV-sized payloads per round (KV, KV+dKV, dKV).
EXCHANGE_ROUNDS = {"p2p": lambda degree: {
    "forward": (1,) * (degree - 1), "backward": (1,) + (2,) * (degree - 2) + (1,)}}


def trace_fields(child):
    fields = {}
    for key, value in trace_format.split_top_level_trace_fields(child):
        if key in fields:
            raise ValueError(f"duplicate child field {key}")
        fields[key] = value if key in ("duration", "timestamp") else trace_format.parse_trace_value(value)
    return fields


def is_exchange(row):
    return (row.get('group') == 'cp' or row.get('comm_func') in DIRECTIONS or row.get('trace_src_func') in DIRECTIONS
            or row.get('primitive') in (*DIRECTIONS, 'batch_isend_irecv')
            or any(k in row for k in ('destination_rank', 'invocation', 'round')))


def paired_exchanges(children, members, phase, cp_comm_type, invocations, kv_bytes, dtype):
    """Check observed order, ring geometry, byte counts and a bijection of remote endpoints.

    children is indexed by the *report's* global rank; never infer the reporting rank
    from the endpoint under test. The caller selects one step, microbatch and CP group.
    """
    degree = len(members)
    if degree < 2 or len(set(members)) != degree or set(children) != set(members):
        raise ValueError(f"Cannot determine CP group: expected {members}, reports {list(children)}")
    if dtype != "torch.bfloat16":
        raise ValueError(f"Unsupported CP ring payload dtype: {dtype}")
    if cp_comm_type not in EXCHANGE_ROUNDS or invocations < 1 or kv_bytes <= 0:
        raise ValueError(f"Cannot determine CP count for {cp_comm_type}, {invocations=}, {kv_bytes=}")
    rounds = EXCHANGE_ROUNDS[cp_comm_type](degree)[phase]
    stride = 1 if phase == "forward" else -1
    channels = defaultdict(lambda: {op: [] for op in DIRECTIONS})
    for pos, rank in enumerate(members):
        counts = Counter()
        for row in children[rank]:
            op, turn, index = (row.get(k) for k in ('comm_func', 'round', 'invocation'))
            src, dst = row.get('source_rank'), row.get('destination_rank')
            endpoint = f"CP rank {rank} {phase} invocation {index} round {turn} {op} {src}->{dst}"
            if (op not in DIRECTIONS or row.get('trace_src_func') != op
                    or row.get('primitive') not in (op, 'batch_isend_irecv')
                    or row.get('op_semantics') != 'async_launch'):
                raise ValueError(endpoint + ": invalid direction, primitive or op_semantics")
            if (type(index) is not int or index not in range(invocations)
                    or type(turn) is not int or turn not in range(len(rounds))):
                raise ValueError(endpoint + ": unexpected endpoint")
            if counts[index, op] != turn:
                raise ValueError(endpoint + f": unmatched endpoint; next round was {counts[index, op]}")
            counts[index, op] += 1
            peer = members[(pos + (stride if op == 'isend' else -stride)) % degree]
            if (type(src) is not int or type(dst) is not int
                    or (src, dst) != ((rank, peer) if op == 'isend' else (peer, rank))
                    or row.get('group') != 'cp' or row.get('group_ranks') != list(members)
                    or any(type(r) is not int for r in row['group_ranks']) or row.get('pass') != phase):
                raise ValueError(endpoint + f": unmatched endpoint; expected peer {peer} in {members}")
            shape, size = row.get('input__shape'), row.get('payload_bytes')
            if not (row.get('input__dtype') == dtype and type(size) is int and size == rounds[turn] * kv_bytes
                    and isinstance(shape, list) and shape and all(type(n) is int and n > 0 for n in shape)
                    and size == math.prod(shape) * 2):  # The admitted ring is BF16.
                raise ValueError(endpoint + f": unexpected payload {shape}, {row.get('input__dtype')}, {size} bytes")
            start, end = row.get('launch_start_ms'), row.get('launch_return_ms')
            stamp = trace_format.parse_trace_value(str(row.get('timestamp')))
            if not (row.get('duration') == '0.0' and all(type(t) in (int, float) and math.isfinite(t)
                    for t in (start, end, stamp)) and 0 <= start <= end and stamp == round(start, 2)):
                raise ValueError(endpoint + ": invalid host launch interval")
            channels[src, dst][op].append(row)
        for index in range(invocations):
            for op in DIRECTIONS:
                turn = counts[index, op]
                if turn < len(rounds):
                    peer = members[(pos + (stride if op == 'isend' else -stride)) % degree]
                    src, dst = (rank, peer) if op == 'isend' else (peer, rank)
                    raise ValueError(f"CP rank {rank} {phase} invocation {index} round {turn}: missing {op} {src}->{dst}")
    for (src, dst), posts in channels.items():
        for ordinal, (send, recv) in enumerate(zip(posts['isend'], posts['irecv'], strict=True)):
            index, turn = divmod(ordinal, len(rounds))
            if (any(send[k] != recv[k] for k in ('invocation', 'round', 'input__shape', 'payload_bytes'))
                    or (send['invocation'], send['round']) != (index, turn)):
                raise ValueError(f"CP rank {dst} {phase} invocation {index} round {turn}: unmatched irecv {src}->{dst}; "
                                 f"channel post {ordinal}: rank {src} sent {send}, rank {dst} received {recv}")
            yield send, recv


def match_exchanges(children, members, phase, cp_comm_type, invocations, kv_bytes, dtype):
    transfers = sent = 0
    for send, _ in paired_exchanges(children, members, phase, cp_comm_type, invocations, kv_bytes, dtype):
        transfers += 1
        sent += send['payload_bytes']
    return {"matched_transfers": transfers, "sent_bytes": sent}


def rank_commands(case, rank, raw, commands):
    """Read in simulator order. PP writes only TXT; each other CMD also has a sidecar row."""
    inventory = expected_counts(rank, 'on', case)
    pp = inventory['pp_per_measured_step']
    counts = Counter()
    position = 0
    stage = rank // (case.world // case.pp)
    for line_number, line in enumerate(raw.splitlines(), 1):
        try:
            owner, name, fields = trace_format.parse_trace_line(line)
        except ValueError as error:
            raise ValueError(f'Rank {rank} raw line {line_number}: {error}') from error
        where = f'Rank {rank} raw parent {name} at line {line_number}'
        if owner != rank or fields.get('stage_id') != stage:
            raise ValueError(f'{where}: wrong rank {owner} or stage {fields.get("stage_id")}')
        if not isinstance(fields.get('sub_operations'), list) or not all(isinstance(x, str) for x in fields['sub_operations']):
            raise ValueError(f'{where}: invalid sub_operations')
        if name in pp:
            if (fields.get('group_kind') != 'pp' or fields.get('sub_operations') != []
                    or fields.get('batch_id') != counts[name] or counts[name] >= pp[name]):
                raise ValueError(f'{where}: unexpected pipeline record for microbatch {counts[name]}')
        else:
            cmd = commands[position] if position < len(commands) else {}
            if (line != cmd.get('trace') or name != cmd.get('name')
                    or fields['sub_operations'] != cmd.get('sub_operations') or fields.get('duration') != cmd.get('duration_ms')):
                raise ValueError(f'{where}: expected sidecar parent {position}: {cmd.get("name", "<end>")}')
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


def bucket_members(row, members, where):
    identity = row.get('bucket_id')
    shape = row.get('input__shape')
    if not (row.get('group') == 'dp' and row.get('group_ranks') == members
            and all(type(r) is int for r in row['group_ranks']) and row.get('comm_func') == 'allreduce'
            and row.get('trace_src_func') == 'all_reduce' and row.get('async_op') is False
            and type(identity) is int and identity >= 0 and type(row.get('bucket_offset')) is int
            and row['bucket_offset'] >= 0 and type(row.get('bucket_numel_unpadded')) is int
            and isinstance(shape, list) and len(shape) == 1 and type(shape[0]) is int
            and 0 < row['bucket_numel_unpadded'] <= shape[0] and row.get('input__dtype') in
            ('torch.float32', 'torch.bfloat16') and row.get('reduce_op') in ('RedOpType.SUM', 'RedOpType.AVG')):
        raise ValueError(f'{where} bucket {identity}: invalid dense reduction; expected group=dp, members {members}: {row}')
    return row['group_ranks']


def inspect_capture(case, cloud):
    """Read the single traced step; couple each sample to the actual raw CMD file."""
    from probe_target_model_constructors import expected_control
    from target_timing_cases import training_arguments

    expected = expected_control(case)
    arguments = training_arguments(case, None)
    layers = int(arguments[arguments.index('--num-layers') + 1]) // case.pp
    steps = expected['train_iters']
    by_rank, ranks = {}, []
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
        sample = report['samples'][-1]
        if 'capture_error' in sample:
            raise ValueError(f'Rank {rank}: {sample["capture_error"]}')
        raw = trace.read_bytes()
        parsed = {phase: {} for phase in ('forward', 'backward')}
        buckets = []
        members = list(case.stage_ranks(rank // (case.world // case.pp)))
        for name, fields in rank_commands(case, rank, raw.decode(), sample['commands']):
            where = f'Rank {rank} parent {name} batch {fields.get("batch_id")}'
            phase = name.removesuffix('_step')
            if phase in parsed:
                batch = fields.get('batch_id')
                if type(batch) is not int or batch not in range(case.microbatches) or batch in parsed[phase]:
                    raise ValueError(f'{where}: missing or duplicate microbatch')
                parsed[phase][batch] = []
            for ordinal, text in enumerate(fields['sub_operations']):
                try:
                    row = trace_fields(text)
                except (ValueError, TypeError) as error:
                    raise ValueError(f'{where} child {ordinal}: {text}: {error}') from error
                if is_exchange(row):
                    if phase not in parsed:
                        raise ValueError(f'{where}: unexpected CP endpoint {row}')
                    parsed[phase][batch].append(row)
                elif any(k.startswith('bucket_') for k in row) or (name == 'dp_allreduce' and row.get('group') == 'dp'):
                    if name != 'dp_allreduce':
                        raise ValueError(f'{where}: unexpected bucket {row}')
                    buckets.append(bucket_members(row, members, where))
                elif 'comm_func' in row and not row.get('group'):
                    raise ValueError(f'{where}: unlabelled communication child {ordinal}: {row}')
        if not buckets:
            raise ValueError(f'Rank {rank} dp_allreduce missing dense bucket membership {members}')
        digest = sha256(raw).hexdigest()
        if report.get('trace_sha256') != digest:
            raise ValueError(f'Rank {rank} raw trace SHA-256 differs from its sidecar: {trace.name}')
        spec = report['context_attention']
        by_rank[rank] = parsed
        ranks.append({'rank': rank, 'report': str(path), 'report_sha256': sha256(sidecar).hexdigest(),
                      'trace': str(trace), 'trace_sha256': digest, 'bucket_groups': buckets,
                      'context_attention': spec})
    totals = Counter()
    for stage in range(case.pp):
        members = list(case.stage_ranks(stage))  # TP1, DP1: the stage is precisely its CP group.
        spec = ranks[members[0]]['context_attention']
        if any(ranks[r]['context_attention'] != spec for r in members):
            raise ValueError(f'Inconsistent resolved attention settings for CP group {members}')
        kv_bytes = (2 * expected['micro_batch_size'] * (expected['seq_length'] // case.cp)
                    * spec['num_query_groups'] * spec['kv_channels'] * 2)  # BF16 keys and values
        for phase in ('forward', 'backward'):
            for microbatch in range(case.microbatches):
                children = {r: by_rank[r][phase][microbatch] for r in members}
                totals.update(match_exchanges(children, members, phase, spec['cp_comm_type'], layers,
                                              kv_bytes, expected['params_dtype']))
    return ranks, dict(totals)
