"""Schedule matched context attention exchanges on the participating ranks' clocks."""
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from heapq import heappop, heappush
from collections.abc import Callable
import math


CP_PASSES = {'forward_step': 'forward', 'backward_step': 'backward'}
# Wire direction -> (operation, remote operation); these also feed the engine's op tables.
CP_DIRECTIONS = {'isend': ('send_cp', 'recv_cp'), 'irecv': ('recv_cp', 'send_cp')}
CP_OPERATIONS = dict(CP_DIRECTIONS.values())


def reject_unpaired_endpoint(operation):
    if operation.name in CP_OPERATIONS or operation.group_kind == 'cp':
        raise ValueError(f'Rank {operation.wrank_id} {operation.name}: CP needs a matched directed transfer')


@dataclass(frozen=True)
class Endpoint:
    rank: int
    name: str
    parent_uid: str
    reference_ms: tuple
    launch: dict
    child_ordinal: int

    @classmethod
    def from_launch(cls, parent, child):
        rank, launch = child.rank, child.fields
        end = parent.end_timestamp
        start = end - parent.trace_metadata['duration']
        return cls(rank, CP_DIRECTIONS[launch['comm_func']][0], parent.cmd_uid, (start, end), launch, child.ordinal)


@dataclass(frozen=True)
class Transfer:
    identity: str
    send: Endpoint
    recv: Endpoint

    def request(self, mpu):
        from src.core.cc_backend import CommunicationPredictionRequest

        row = self.send.launch
        return CommunicationPredictionRequest.from_raw(
            comm_group=[self.send.rank, self.recv.rank], op_name=self.send.name,
            data_size_bytes=row['payload_bytes'], group_kind='cp', domain_dims=('CP',),
            tensor_shape=row['input__shape'], tensor_dtype=row['input__dtype'], mpu_info=mpu,
            metadata={'transfer_id': self.identity, 'group_ranks': list(row['group_ranks']),
                      'p2p_src_index': 0, 'p2p_dst_index': 1, 'p2p_direction': '0->1'})


class ForwardLanes(str, Enum):
    INDEPENDENT = 'independent-streams'
    ORDERED = 'serial-in-issue-order/queue-held'
    READY = 'serial-in-issue-order/ready-stream'


@dataclass(frozen=True)
class PeerHolds:
    """Bound CP2 dependencies on completion of the rank's grouped exchange."""
    partial_start: bool = False
    drain_return: bool = False


class AttentionGraph:
    """One forward or backward parent per rank. Edges, not host timestamps, set readiness."""

    def __init__(self, identity, parents, costs, *, forward_lanes=None):
        self.identity = identity
        self.parents = parents
        self.costs = costs
        self.forward_lanes = None if forward_lanes is None else ForwardLanes(forward_lanes)
        self.landmarks = {}
        self._submissions = {}
        self.nodes = self._submissions
        self.transfers = {}
        self.requests = {}
        self.joins = {}
        self.arrivals = {}

    def node(self, kind, rank, suffix, predecessors, cost=0., *, identity=None):
        key = identity or f'{self.identity}/r{rank}/{suffix}/{kind}'
        if key in self.nodes:
            raise ValueError(f'Duplicate attention node {key}')
        self.nodes[key] = dict(id=key, kind=kind, rank=rank,
                               predecessors=list(dict.fromkeys(predecessors)), duration_ms=cost)
        if rank is not None:
            parent = self.parents[rank]
            self.nodes[key].update(parent_uid=parent.cmd_uid, phase=parent.attention_phase)
        return key

    def schedule(self, predict, mpu):
        serial = (self.forward_lanes in (ForwardLanes.ORDERED, ForwardLanes.READY)
                  and any(p.attention_phase == 'forward' for p in self.parents.values()))
        # Resource edges belong to this schedule. A different release can reverse them
        # without changing any submitted work or stream dependency.
        nodes = ({k: dict(n, issue_index=i) for i, (k, n) in enumerate(self._submissions.items())}
                 if serial else self._submissions)
        self.nodes = nodes

        def ready(node):
            return (max(nodes[p]['finish_ms'] for p in node['predecessors'])
                    if node['predecessors'] else self.arrivals[node['rank']])

        last_compute = {}
        def resource(node):
            if serial and 'stream_slot' in node and node['phase'] == 'forward':
                return last_compute.get(node['rank'])
            return None

        def finish(key):
            node = nodes[key]
            if key in self.transfers:
                request = self.transfers[key].request(mpu)
                node['duration_ms'] = predict(request)
                self.requests[key] = request
                if not math.isfinite(node['duration_ms']) or node['duration_ms'] <= 0:
                    raise ValueError(f'Invalid predicted transfer duration for {key}: {node["duration_ms"]}')
            if prior := resource(node):
                node['resource_predecessor'] = prior
                if prior not in node['predecessors']:
                    node['predecessors'] = [*node['predecessors'], prior]
            if 'stream_slot' in node:
                last_compute[node['rank']] = key
            start = ready(node)
            node.update(ready_ms=start, finish_ms=start + node['duration_ms'])

        if not serial or self.forward_lanes is not ForwardLanes.READY:
            for key in nodes:
                finish(key)
            return

        # A stream-enqueued wait can leave a later submission runnable. Order runnable
        # nodes by earliest service time; TE issue order breaks ties on a free resource.
        children = defaultdict(list)
        remaining = {}; queue = []; ordered = {}
        for issue, (key, node) in enumerate(nodes.items()):
            remaining[key] = len(node['predecessors'])
            for pred in node['predecessors']:
                children[pred].append((issue, key))
            if not remaining[key]:
                heappush(queue, (ready(node), issue, key))
        while queue:
            t, issue, key = heappop(queue)
            prior = resource(nodes[key])
            if prior and nodes[prior]['finish_ms'] > t:
                heappush(queue, (nodes[prior]['finish_ms'], issue, key))
                continue
            finish(key)
            ordered[key] = nodes[key]
            for child_issue, child in children[key]:
                remaining[child] -= 1
                if not remaining[child]:
                    heappush(queue, (ready(nodes[child]), child_issue, child))
        if len(ordered) != len(nodes):
            raise ValueError(f'{self.identity}: cyclic attention dependencies')
        self.nodes = ordered


def cell_key(stage, position, phase, role):
    return f'stage={stage}/position={position}/pass={phase}/role={role}'


def block_role(kind, block):
    return f'{kind}.{block}'


def ring_roles(phase, degree):
    return ('before', 'between', 'after', 'setup', *(('finish',) if phase == 'forward' else ()),
            *(block_role(kind, i) for i in range(degree) for kind in ('partial', 'correction')))


def matched_posts(graph, suffix, use, exchanges):
    posts, handles = defaultdict(list), defaultdict(list)
    for edge in exchanges:
        pair = []
        for endpoint in (edge.send, edge.recv):
            post = graph.node('post', endpoint.rank, f'{suffix}/{endpoint.name}', [use[endpoint.rank]])
            posts[endpoint.rank].append(post)
            pair.append(post)
        link = graph.node('transfer', None, suffix, pair, identity=edge.identity)
        graph.transfers[link] = edge
        for endpoint in (edge.send, edge.recv):
            handles[endpoint.rank].append(link)
    return posts, handles


def p2p_attention(graph, phase, invocations, *, degree=None, post=matched_posts, price=None,
                  forward_lanes=None, peer_holds=PeerHolds()):
    """Emit TE sweeps in issue order, retaining each stream's real dependencies."""
    members = graph.parents
    degree = len(members) if degree is None else degree
    forward = phase == 'forward'
    if forward:
        if forward_lanes is not None:
            graph.forward_lanes = ForwardLanes(forward_lanes)
        if peer_holds != PeerHolds() and degree != 2:
            raise ValueError('Peer holds are only defined for CP2 forward attention')

    index = 0
    def work(kind, rank, suffix, dependencies, role):
        duration = graph.costs(rank, role) if price is None else price(index, role)
        node = graph.node(kind, rank, suffix, dependencies, duration)
        graph.nodes[node]['budget_role'] = role
        return node

    previous = {r: work('non_attention', r, 'parent', [], 'before') for r in members}
    for index, exchanges in sorted(invocations.items()):
        if index:
            previous = {r: work('non_attention', r, f'inv{index}/gap', [previous[r]], 'between') for r in members}
        previous = {r: work('attention_setup', r, f'inv{index}', [previous[r]], 'setup') for r in members}
        stream = {r: [previous[r], previous[r]] for r in members}
        handles = defaultdict(list)
        correction = previous.copy()
        partial = {}
        drain_return = {}
        for sweep in range(degree + int(forward)):
            if sweep < degree:
                slot = sweep % 2 if forward else 0
                suffix = f'inv{index}/block{sweep}'
                use = {r: graph.node('first_use', r, suffix, [stream[r][slot], *handles[r]]) for r in members}
                if forward and sweep == 1 and peer_holds.drain_return:
                    # The first drain waits on the Work returned by the *preceding* post.
                    drain_return = {r: graph.node('drain_return', r, f'inv{index}/block0', handles[r]) for r in members}
                posts, handles = post(graph, suffix, use, exchanges.get(sweep, ()))
                for r in members:
                    deps = [use[r], *posts[r]]
                    if forward and sweep == 0 and peer_holds.partial_start:
                        deps.extend(handles[r])  # Both directions of this post, not the peer's post time.
                    partial[r, sweep] = work('partial_attention', r, suffix, deps, block_role('partial', sweep))
                    graph.nodes[partial[r, sweep]]['stream_slot'] = slot
                    if sweep in exchanges:
                        graph.landmarks[r, index, sweep] = dict(post=use[r], local_ready=use[r] if forward else partial[r, sweep])
                        if forward:
                            graph.landmarks[r, index, sweep]['partial_start'] = partial[r, sweep]
            block = sweep - int(forward)
            if block >= 0:
                for r in members:
                    deps = [partial[r, block], correction[r]]
                    if block == 0 and drain_return:
                        # Issue can proceed on host return, even while partial.1 is in service.
                        deps.append(graph.node('correction_issue', r, f'inv{index}/block0', [drain_return[r]]))
                    if not forward:
                        deps.extend(handles[r])  # dQ is in the partial; dKV consumes this drain.
                    correction[r] = work('correction', r, f'inv{index}/block{block}', deps, block_role('correction', block))
                    if forward and block in exchanges:
                        graph.landmarks[r, index, block]['correction_start'] = correction[r]
                    slot = block % 2 if forward else 0
                    graph.nodes[correction[r]]['stream_slot'] = slot
                    stream[r][slot] = correction[r]
        previous = {r: graph.node('join', r, f'inv{index}', [*stream[r], correction[r], *handles[r]]) for r in members}
        if forward:
            for r in members:
                for block in exchanges:
                    graph.landmarks[r, index, block]['join'] = previous[r]
            previous = {r: work('attention_finish', r, f'inv{index}', [previous[r]], 'finish') for r in members}
    graph.joins = {r: work('non_attention', r, 'tail', [previous[r]], 'after') for r in members}


@dataclass(frozen=True)
class AttentionStrategy:
    rounds: Callable
    build: Callable
    roles: Callable
    description: str


def ring_rounds(degree, phase):
    """Neighbor stride and number of KV-sized blocks in each exchange."""
    return {'forward': (1, (1,) * (degree - 1)),
            'backward': (-1, (1,) + (2,) * (degree - 2) + (1,))}[phase]


ATTENTION_STRATEGIES = {'p2p': AttentionStrategy(ring_rounds, p2p_attention, ring_roles,
    "Transformer Engine 2.20.2 causal BF16 p2p readiness graph; waits and first use are modeled. "
    "Backward partial_ms includes the local query-gradient update before the current exchange wait; "
    "correction_ms covers only the key/value-gradient correction after that wait. "
    "Forward CP2 peer holds gate local partial service or host return at the first drain when bound; posts and issue have no launch cost.")}
