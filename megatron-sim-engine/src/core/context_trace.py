"""Intake for a captured context-parallel step. No scheduler or device dependencies."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math

from src.utils.message_size_calculator import get_tensor_data_size

from .context_attention import ATTENTION_STRATEGIES, CP_DIRECTIONS, CP_PASSES, AttentionGraph, Endpoint, Transfer, cell_key
from .megatron_trace import parse_megatron_cmd, split_fields, trace_value

DIRECTIONS = tuple(CP_DIRECTIONS)
PARENT_BASIS = 'inclusive_of_exchanges_and_waits'


def typed_fields(raw):
    return {k: v if k in ('duration', 'timestamp') else trace_value(v) for k, v in raw.items()}


def child_fields(text):
    raw = {}
    for key, value in split_fields(text):
        if key in raw:
            raise ValueError(f'duplicate child field {key}')
        raw[key] = value
    return raw


def trace_fields(text):
    return typed_fields(child_fields(text))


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
    if cp_comm_type not in ATTENTION_STRATEGIES or invocations < 1 or kv_bytes <= 0:
        raise ValueError(f"Cannot determine CP count for {cp_comm_type}, {invocations=}, {kv_bytes=}")
    stride, rounds = ATTENTION_STRATEGIES[cp_comm_type].rounds(degree, phase)
    channels = defaultdict(lambda: {op: [] for op in DIRECTIONS})
    for pos, rank in enumerate(members):
        counts = Counter()
        for position, row in enumerate(children[rank]):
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
            stamp = trace_value(str(row.get('timestamp')))
            if not (row.get('duration') == '0.0' and all(type(t) in (int, float) and math.isfinite(t)
                    for t in (start, end, stamp)) and 0 <= start <= end and stamp == round(start, 2)):
                raise ValueError(endpoint + ": invalid host launch interval")
            channels[src, dst][op].append(position)
        for index in range(invocations):
            for op in DIRECTIONS:
                turn = counts[index, op]
                if turn < len(rounds):
                    peer = members[(pos + (stride if op == 'isend' else -stride)) % degree]
                    src, dst = (rank, peer) if op == 'isend' else (peer, rank)
                    raise ValueError(f"CP rank {rank} {phase} invocation {index} round {turn}: missing {op} {src}->{dst}")
    for (src, dst), posts in channels.items():
        for ordinal, (i, j) in enumerate(zip(posts['isend'], posts['irecv'], strict=True)):
            send, recv = children[src][i], children[dst][j]
            index, turn = divmod(ordinal, len(rounds))
            if (any(send[k] != recv[k] for k in ('invocation', 'round', 'input__shape', 'payload_bytes'))
                    or (send['invocation'], send['round']) != (index, turn)):
                raise ValueError(f"CP rank {dst} {phase} invocation {index} round {turn}: unmatched irecv {src}->{dst}; "
                                 f"channel post {ordinal}: rank {src} sent {send}, rank {dst} received {recv}")
            yield src, i, dst, j


def match_exchanges(children, members, phase, cp_comm_type, invocations, kv_bytes, dtype):
    transfers = sent = 0
    for src, i, _, _ in paired_exchanges(children, members, phase, cp_comm_type, invocations, kv_bytes, dtype):
        transfers += 1
        sent += children[src][i]['payload_bytes']
    return {"matched_transfers": transfers, "sent_bytes": sent}


def bucket_members(row, members, where):
    identity = row.get('bucket_id')
    shape = row.get('input__shape')
    if not (members and len(members) > 1 and row.get('group') == 'dp' and row.get('group_ranks') == members
            and all(type(r) is int for r in row['group_ranks']) and row.get('comm_func') == 'allreduce'
            and row.get('trace_src_func') == 'all_reduce' and row.get('async_op') is False
            and type(identity) is int and identity >= 0 and type(row.get('bucket_offset')) is int
            and row['bucket_offset'] >= 0 and type(row.get('bucket_numel_unpadded')) is int
            and isinstance(shape, list) and len(shape) == 1 and type(shape[0]) is int
            and 0 < row['bucket_numel_unpadded'] <= shape[0] and row.get('input__dtype') in
            ('torch.float32', 'torch.bfloat16') and row.get('reduce_op') in ('RedOpType.SUM', 'RedOpType.AVG')):
        raise ValueError(f'{where} bucket {identity}: invalid dense reduction; expected group=dp, members {members}: {row}')
    return row['group_ranks']


@dataclass(frozen=True)
class TraceChild:
    rank: int
    parent: str
    batch: int
    parent_uid: str
    ordinal: int
    kind: str
    signature: str  # Immutable typed operand, including nested shapes and memberships.
    shape_text: str | None

    @property
    def fields(self):
        return json.loads(self.signature)

    @property
    def key(self):
        return self.rank, self.parent, self.batch, self.parent_uid, self.ordinal

    @property
    def location(self):
        return f'rank {self.rank} parent {self.parent} batch {self.batch} child {self.ordinal}'


# Frozen dense capture: producer, group, communication name and native primitive.
CAPTURE_CALLS = {
    ('get_batch', 'tp', 'broadcast', 'broadcast'): 'singleton',
    ('forward_step', 'tp', 'allreduce', 'all_reduce'): 'singleton',
    ('dp_allreduce', 'tp', 'allreduce', 'all_reduce'): 'singleton',
    ('dp_allreduce', 'dp', 'allreduce', 'all_reduce'): 'dense_bucket',
    ('dp_allreduce', 'ep', 'allreduce', 'all_reduce'): 'collective',
    ('optimizer_step', 'mp', 'allreduce', 'all_reduce'): 'collective',
    **{(parent, 'cp', op, op): 'endpoint' for parent in CP_PASSES for op in DIRECTIONS},
}


def capture_memberships(placement):
    # The capture labels the dense gradient group (DP including CP) as dp.
    return {key: getattr(placement, axis + '_groups', None) for key, axis in (
        ('cp', 'cp'), ('dp', 'dp_cp'), ('tp', 'tp'), ('exp', 'exp'),
        ('ep', 'ep'), ('mp', 'mp'), ('pp', 'pp'))}


def read_children(rank, parent, fields, memberships):
    """Classify every row, including rows of commands the dimension gate would skip."""
    children = []
    cp_members = memberships.get('cp') or ()
    batch, uid = fields.get('batch_id'), fields.get('cmd_uid')
    for ordinal, text in enumerate(fields.get('sub_operations') or ()):
        where = f'CP rank {rank} parent {parent} batch {batch} child {ordinal}'
        try:
            raw = child_fields(text)
            row = typed_fields(raw)
        except (ValueError, TypeError) as error:
            raise ValueError(f'{where}: {error}: {text}') from error
        group, members = row.get('group'), row.get('group_ranks')
        primitive = row.get('trace_src_func')
        call = row.get('comm_func')
        kind = CAPTURE_CALLS.get((parent, group, call, primitive)) if len(cp_members) > 1 else 'legacy'
        if is_exchange(row):
            if len(cp_members) <= 1 or parent not in CP_PASSES:
                raise ValueError(f'{where}: unexpected CP endpoint for group {cp_members}: {row}')
            if kind != 'endpoint' or members != cp_members or row.get('pass') != CP_PASSES[parent]:
                reason = ('invalid direction, primitive or op_semantics' if primitive != call else 'unmatched endpoint')
                raise ValueError(f"{where}: {call} {row.get('source_rank')}->{row.get('destination_rank')}: {reason}: {row}")
        elif len(cp_members) <= 1:
            kind = 'legacy'
            row = raw  # Keep legacy profile fields (including their literal spelling) unchanged.
        elif kind == 'dense_bucket' or any(k.startswith('bucket_') for k in row):
            bucket_members(row, memberships['dp'], where)
            if kind != 'dense_bucket':
                raise ValueError(f'{where}: unexpected dense bucket {row}')
        else:
            resolved = memberships.get(group)
            if (kind is None or not resolved or members != resolved or any(type(r) is not int for r in members)
                    or (kind == 'singleton' and len(resolved) != 1)):
                raise ValueError(f'{where}: unsupported {group} child; resolved members {resolved}: {row}')
            if call == 'broadcast' and row.get('source_rank') != resolved[0]:
                raise ValueError(f'{where}: broadcast source {row.get("source_rank")} differs from root {resolved[0]}')
            if len(resolved) == 1:
                kind = 'singleton'
        children.append(TraceChild(rank, parent, batch, uid, ordinal, kind, json.dumps(row), raw.get('input__shape')))
    return children


def bucket_inventory(children):
    keys = ('bucket_id', 'bucket_offset', 'bucket_numel_unpadded', 'input__shape', 'input__dtype', 'reduce_op')
    return [tuple(child.fields[k] for k in keys) for child in children]


@dataclass(frozen=True)
class PhysicalOperand:
    members: tuple
    shape: tuple
    dtype: str
    reduction: str | None

    @classmethod
    def from_row(cls, members, row):
        return cls(tuple(members), tuple(row['input__shape']), row['input__dtype'], row.get('reduce_op'))

    @property
    def nbytes(self):
        return get_tensor_data_size(list(self.shape), self.dtype)

    def agreement(self, pipeline):
        return self.members, self.shape if pipeline else math.prod(self.shape), self.dtype, self.reduction


def pipeline_cut(lane, rank, name, where):
    """Physical endpoints in stage order; a terminal rank cannot wrap around the lane."""
    if name in ('send_forward', 'recv_backward'):
        cut = lane.index(rank)
    elif name in ('recv_forward', 'send_backward'):
        cut = lane.index(rank) - 1
    else:
        raise ValueError(f'{where}: unknown pipeline direction {name}')
    if cut not in range(len(lane) - 1):
        raise ValueError(f'{where}: no pipeline peer in that direction')
    return lane[cut:cut + 2]


class AttentionReplay:
    """Validate the source first; bind only scheduled parents, never caller-supplied pairs."""

    def __init__(self, commands, memberships, microbatches, spec):
        self.spec = spec
        self.children = {}
        self.operands = {}  # source identity -> location and immutable operand
        physical_calls = defaultdict(dict)
        command_ordinals = Counter()
        self._pairs = {}
        self.buckets = defaultdict(list)
        self.parents = {}
        self.graphs = []
        self.pending = set()
        self._uids = {}
        groups = list(dict.fromkeys(tuple(m['cp']) for m in memberships))
        ranks = [r for group in groups for r in group]
        if not ranks or len(set(ranks)) != len(ranks) or microbatches < 1:
            raise ValueError(f'Invalid context attention groups {groups} or microbatches {microbatches}')
        endpoints = defaultdict(list)
        strategy = spec['context_attention']['cp_comm_type']
        if strategy not in ATTENTION_STRATEGIES:
            raise ValueError(f'Unsupported context attention strategy: {strategy}')
        self.strategy = ATTENTION_STRATEGIES[strategy]
        for rank, name, fields, children in commands:
            batch = fields.get('batch_id')
            if rank not in ranks or len(children) != len(fields['sub_operations']):
                raise ValueError(f'CP rank {rank} parent {name} batch {batch}: unclassified source children or wrong group')
            ordinal = command_ordinals[rank]
            command_ordinals[rank] += 1
            if fields.get('group_kind') == 'pp':
                lane = memberships[rank]['pp']
                where = f'rank {rank} parent {name} batch {batch} command ordinal {ordinal}'
                operand = PhysicalOperand.from_row(pipeline_cut(lane, rank, name, where), fields)
                participants = physical_calls['pp', operand.members, name.split('_')[1], batch]
                if rank in participants:
                    raise ValueError(f'{where}: duplicate pipeline endpoint on cut {operand.members}')
                self.operands[rank, name, batch, fields['cmd_uid']] = where, operand
                participants[rank] = where, operand
            if name in CP_PASSES:
                key = rank, CP_PASSES[name], batch
                if (type(batch) is not int or batch not in range(microbatches) or key in self._uids
                        or fields.get('timing_basis') != PARENT_BASIS or not fields.get('cmd_uid')):
                    raise ValueError(f'CP rank {rank} parent {name} batch {batch}: duplicate or invalid parent')
                self._uids[key] = fields['cmd_uid']
            occurrences = Counter()
            for child in children:
                if child.key in self.children:
                    raise ValueError(f'{child.location}: duplicate source child {child.fields}')
                self.children[child.key] = child
                if child.kind == 'endpoint':
                    endpoints[key].append(child)
                elif child.kind in ('dense_bucket', 'collective'):
                    row = child.fields
                    operand = PhysicalOperand.from_row(row['group_ranks'], row)
                    self.operands[child.key] = child.location, operand
                    group = row['group']
                    physical_calls[group, operand.members, name, batch, occurrences[group]][rank] = child.location, operand
                    occurrences[group] += 1
                    if child.kind == 'dense_bucket':
                        self.buckets[rank].append(child)
        # Compare the participants' source operands before the first physical prediction.
        for (group, members, *_), participants in physical_calls.items():
            first_where, first = next(iter(participants.values()))
            if set(members) != participants.keys():
                raise ValueError(f'{first_where}: expected members {members}, observed {list(participants)}')
            for where, other in participants.values():
                if other.agreement(group == 'pp') != first.agreement(group == 'pp'):
                    raise ValueError(f'{first_where}: {first} disagrees with {where}: {other}')
        for members in groups:
            for rank in members:
                buckets = self.buckets[rank]
                if not buckets:
                    raise ValueError(f'CP rank {rank} parent dp_allreduce: missing dense bucket membership {members}')
                if bucket_inventory(buckets) != bucket_inventory(self.buckets[members[0]]):
                    raise ValueError(f'CP rank {rank} parent dp_allreduce: dense buckets {bucket_inventory(buckets)} '
                                     f'differ from rank {members[0]}: {bucket_inventory(self.buckets[members[0]])}')
            for phase in CP_PASSES.values():
                for batch in range(microbatches):
                    reports = {}
                    for rank in members:
                        key = rank, phase, batch
                        if key not in self._uids:
                            raise ValueError(f'CP rank {rank} missing {phase} parent for microbatch {batch}')
                        reports[rank] = endpoints[key]
                    try:
                        rows = {r: [c.fields for c in cs] for r, cs in reports.items()}
                        pairs = paired_exchanges(rows, members, phase, strategy, spec['invocations'],
                                                 spec['kv_bytes'], spec['dtype'])
                        self._pairs[tuple(members), phase, batch] = tuple((reports[s][i], reports[d][j])
                                                                         for s, i, d, j in pairs)
                    except ValueError as error:
                        raise ValueError(f'parent {phase}_step batch {batch}: {error}') from error

    def exchange_counts(self):
        return dict(matched_transfers=sum(len(pairs) for pairs in self._pairs.values()),
                    sent_bytes=sum(s.fields['payload_bytes'] for pairs in self._pairs.values() for s, _ in pairs))

    @classmethod
    def from_rank_traces(cls, traces, placements, microbatches, spec):
        # Intake the digest-checked capture, before even the profile reader's initial cost estimates.
        memberships = [capture_memberships(placements[r]) for r in range(len(placements))]

        def commands():
            for rank, raw in traces.items():
                for line in raw.splitlines():
                    _, _, cmd = line.split(':', 2)  # The raw-to-prepared binding checked the owner.
                    name, fields = parse_megatron_cmd(cmd, rank)
                    yield rank, name, fields, read_children(rank, name, fields, memberships[rank])

        return cls(commands(), memberships, microbatches, spec)

    def bind(self, operations):
        parents = {}
        for op in operations:
            key = op.wrank_id, op.attention_phase, op.batch_id
            if key in parents or key not in self._uids or self._uids[key] != op.cmd_uid:
                raise ValueError(f'CP rank {op.wrank_id} parent {op.name} batch {op.batch_id}: unexpected {op.cmd_uid}')
            parents[key] = op
        if missing := self._uids.keys() - parents.keys():
            raise ValueError(f'Missing scheduled CP parents (rank, phase, batch): {sorted(missing)}')
        if self.graphs:
            raise ValueError('Context attention parents are already bound')
        for (members, phase, batch), pairs in self._pairs.items():
            prefix = f"rep{self.spec['repetition']}/sample{self.spec['ordinal']}/{phase}/mb{batch}/cp" + ','.join(map(str, members))
            costs = {}
            for position, rank in enumerate(members):
                stage = parents[rank, phase, batch].stage_id
                for role in self.strategy.roles(phase, len(members)):
                    key = cell_key(stage, position, phase, role)
                    if 'budget_cells' in self.spec:
                        value = self.spec['budget_cells'].get(key)
                    else:
                        # The explicitly structural API retains its original three assumptions.
                        legacy = {'before': 'remainder_ms', 'partial': 'partial_ms', 'correction': 'correction_ms'}
                        old = legacy.get(role.split('.')[0])
                        value = self.spec['compute_costs'][phase].get(old) if old else 0.
                    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                        raise ValueError(f'{prefix}: missing or invalid compute budget {key}: {value}')
                    costs[rank, role] = value
            graph = AttentionGraph(prefix, {r: parents[r, phase, batch] for r in members},
                                   lambda r, role, table=costs: table[r, role])
            invocations = defaultdict(lambda: defaultdict(list))
            for send, recv in pairs:
                index, turn = send.fields['invocation'], send.fields['round']
                identity = f'{prefix}/inv{index}/round{turn}/{send.rank}->{recv.rank}'
                edge = Transfer(identity, Endpoint.from_launch(graph.parents[send.rank], send),
                                Endpoint.from_launch(graph.parents[recv.rank], recv))
                invocations[index][turn].append(edge)
            self.strategy.build(graph, phase, invocations)
            for rank in members:
                self.parents[rank, phase, batch] = graph
            self.graphs.append(graph)
            self.pending.add(graph.identity)
        return self

    def arrive(self, operation, start, predict, mpu):
        graph = self.parents[operation.wrank_id, operation.attention_phase, operation.batch_id]
        graph.arrivals[operation.wrank_id] = start
        if graph.arrivals.keys() != graph.parents.keys():
            return None
        graph.schedule(predict, mpu)
        self.pending.remove(graph.identity)
        return graph

    def operand_for(self, op):
        if op.group_kind == 'pp':
            key = op.wrank_id, op.name, op.batch_id, op.cmd_uid
        else:
            key = op.wrank_id, op.parent_name, op.batch_id, op.parent_uid, op.child_ordinal
        return self.operands[key]

    def prediction_bytes(self, operations, members):
        sizes = []
        for op in operations:
            where, operand = self.operand_for(op)
            shape = trace_value(op.tensor_shape) if isinstance(op.tensor_shape, str) else op.tensor_shape
            if (tuple(members), tuple(shape), op.tensor_dtype, op.trace_metadata.get('reduce_op')) != (
                    operand.members, operand.shape, operand.dtype, operand.reduction):
                raise ValueError(f'{where}: scheduled {op.name} differs from agreed operand {operand}')
            sizes.append(operand.nbytes)
        # The frozen fused PP call has one backend request shared by both directions.
        if len(set(sizes)) != 1:
            raise ValueError(f'{where}: a single {op.name} prediction cannot price operand byte counts {sizes}')
        return sizes[0]

    def reconcile(self, timelines):
        """Compare the unfiltered source to completed endpoint/collective views and local calls."""
        observed = Counter()
        for rank, timeline in timelines.items():
            for op in timeline.final_merge_timeline:
                for local in getattr(op, 'local_calls', ()):
                    owner = getattr(op, 'logical_owner', (op.wrank_id, op.name, op.batch_id, op.cmd_uid))
                    if (local.rank != rank or local.key[:-1] != owner or self.children.get(local.key) != local
                            or local.kind != 'singleton'):
                        raise ValueError(f'{local.location}: singleton carried by {op.name} with logical owner {owner}')
                    observed[local.key] += 1
            for op in timeline.comm_timeline:
                if op.group_kind != 'cp':
                    where, operand = self.operand_for(op)
                    if (op.prediction_bytes, tuple(op.prediction_group)) != (operand.nbytes, operand.members):
                        raise ValueError(f'{where}: priced {op.prediction_bytes} bytes on {op.prediction_group}; '
                                         f'expected {operand.nbytes} bytes on {operand.members}')
                if op.group_kind == 'pp':  # Top-level pipeline commands have no source child.
                    continue
                if not hasattr(op, 'child_ordinal'):
                    raise ValueError(f'CP rank {rank}: {op.name} has no source parent or child ordinal: {op.trace_metadata}')
                key = rank, op.parent_name, op.batch_id, op.parent_uid, op.child_ordinal
                child = self.children.get(key)
                if child is None:
                    raise ValueError(f'Unexpected scheduled child {key}: {op.name}')
                row = child.fields
                if child.kind == 'endpoint':
                    graph = self.parents[rank, CP_PASSES[child.parent], child.batch]
                    request = graph.requests[op.transfer_id]
                    expected = ('send_cp', 'cp', (row['source_rank'], row['destination_rank']), row['group_ranks'],
                                tuple(row['input__shape']), row['input__dtype'], row['payload_bytes'])
                    priced = (request.op_name, request.group_kind, request.comm_group, request.metadata['group_ranks'],
                              request.tensor_shape, request.tensor_dtype, request.data_size_bytes)
                    if expected != priced:
                        raise ValueError(f'{child.location}: transfer {op.transfer_id} priced {priced}, expected {expected}')
                    matches = (op.name == CP_DIRECTIONS[row['comm_func']][0] and op.trace_metadata == row
                               and op.tensor_shape == row['input__shape'] and op.tensor_dtype == row['input__dtype'])
                else:
                    matches = (op.name == f"{row['group']}_{row['comm_func']}" and
                               list(op.prediction_group) == row['group_ranks'] and op.tensor_shape == child.shape_text and
                               op.tensor_dtype == row['input__dtype'] and all(op.trace_metadata.get(k) == row[k]
                               for k in ('bucket_id', 'bucket_offset', 'bucket_numel_unpadded', 'reduce_op') if k in row))
                if not matches:
                    raise ValueError(f'{child.location}: scheduled {op.name} differs from {row}')
                observed[key] += 1
        counts = Counter()
        for key, child in self.children.items():
            if observed[key] != 1:
                raise ValueError(f'{child.location}: expected one {child.kind}, scheduled {observed[key]}: {child.fields}')
            counts[child.kind] += 1
        return dict(source_children=len(self.children), accounted_children=sum(observed.values()),
                    scheduled_endpoints=counts['endpoint'], scheduled_dense_buckets=counts['dense_bucket'],
                    scheduled_other_collectives=counts['collective'], local_singletons=counts['singleton'])
