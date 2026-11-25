"""Schedule matched context attention exchanges on the participating ranks' clocks."""
from collections import defaultdict
from dataclasses import dataclass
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


class AttentionGraph:
    """One forward or backward parent per rank. Edges, not host timestamps, set readiness."""

    def __init__(self, identity, parents, costs):
        self.identity = identity
        self.parents = parents
        self.costs = costs
        self.nodes = {}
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
        for key, node in self.nodes.items():
            if key in self.transfers:
                request = self.transfers[key].request(mpu)
                node['duration_ms'] = predict(request)
                self.requests[key] = request
                if not math.isfinite(node['duration_ms']) or node['duration_ms'] <= 0:
                    raise ValueError(f'Invalid predicted transfer duration for {key}: {node["duration_ms"]}')
            starts = [self.nodes[p]['finish_ms'] for p in node['predecessors']]
            ready = max(starts) if starts else self.arrivals[node['rank']]
            node.update(ready_ms=ready, finish_ms=ready + node['duration_ms'])


def p2p_attention(graph, phase, invocations):
    """TE's causal BF16 ring: alternating forward streams, synchronous dKV correction in backward."""
    members = graph.parents
    previous = {r: graph.node('non_attention', r, 'parent', [], graph.costs['remainder_ms']) for r in members}
    for index, exchanges in sorted(invocations.items()):
        stream = {r: [previous[r], previous[r]] for r in members}
        handles = {r: [] for r in members}
        correction = previous.copy()
        # One partial per KV block, including the block this rank owns.
        for block in range(len(members)):
            slot = block % 2 if phase == 'forward' else 0
            suffix = f'inv{index}/block{block}'
            use = {r: graph.node('first_use', r, suffix, [stream[r][slot], *handles[r]]) for r in members}
            posts = defaultdict(list)
            current = defaultdict(list)
            for edge in exchanges.get(block, ()):
                pair = []
                for endpoint in (edge.send, edge.recv):
                    post = graph.node('post', endpoint.rank, f'{suffix}/{endpoint.name}', [use[endpoint.rank]])
                    posts[endpoint.rank].append(post)
                    pair.append(post)
                link = graph.node('transfer', None, suffix, pair, identity=edge.identity)
                graph.transfers[link] = edge
                for endpoint in (edge.send, edge.recv):
                    current[endpoint.rank].append(link)
            for rank in members:
                partial = graph.node('partial_attention', rank, suffix, [use[rank], *posts[rank]], graph.costs['partial_ms'])
                # Forward merges the two streams' partial results in block order. Backward also
                # drains both current Work handles before correcting/forwarding the dKV buffer.
                drain = current[rank] if phase == 'backward' else []
                correction[rank] = graph.node('correction', rank, suffix,
                    [partial, correction[rank], *drain], graph.costs['correction_ms'])
                stream[rank][slot] = correction[rank]
            handles = current
        previous = {r: graph.node('join', r, f'inv{index}', [*stream[r], correction[r], *handles[r]]) for r in members}
    graph.joins = previous


@dataclass(frozen=True)
class AttentionStrategy:
    rounds: Callable
    build: Callable
    description: str


def ring_rounds(degree, phase):
    """Neighbor stride and number of KV-sized blocks in each exchange."""
    return {'forward': (1, (1,) * (degree - 1)),
            'backward': (-1, (1,) + (2,) * (degree - 2) + (1,))}[phase]


ATTENTION_STRATEGIES = {'p2p': AttentionStrategy(ring_rounds, p2p_attention,
    "Transformer Engine 2.20.2 causal BF16 p2p readiness graph; waits and first use are modeled. "
    "Backward partial_ms includes the local query-gradient update before the current exchange wait; "
    "correction_ms covers only the key/value-gradient correction after that wait. "
    "Posts do not model host issue order or charge launch intervals.")}
