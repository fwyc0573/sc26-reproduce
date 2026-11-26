"""CPU sensitivity fixture: add submission dependencies to the production CP parent graph.

Only the issuer is new. Matching, device/stream arbitration, arrival, join, and the
engine's parent completion marker are production operations. No budget is installed.
"""
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
import math
from types import SimpleNamespace

from context_budget import ATTENTION_STRATEGIES, AttentionGraph, ForwardLanes, PeerHolds
from context_budget_analysis import interval_clock
from cp2_placement_inputs import require
from src.core.context_attention import Endpoint, Transfer
from src.core.context_trace import AttentionReplay
from src.core.simu_engine import IndividualTimeline, Operation, TimelinesManager


@dataclass(frozen=True)
class Placement:
    boundary: str
    distribution: str
    total_ms: float

    def increments(self, n, phase, weights=None):
        require(math.isfinite(self.total_ms) and self.total_ms >= 0, 'invalid issue duration')
        require(self.distribution in ('first', 'last', 'uniform', 'profile'), 'unknown issue distribution')
        if self.distribution == 'profile':
            require(weights is not None and len(weights) == n and all(math.isfinite(x) and x >= 0 for x in weights)
                    and math.isclose(sum(weights), self.total_ms), 'incomplete per-invocation spacing')
        increments = {}
        for i in range(n):
            q = (weights[i] if self.distribution == 'profile' else self.total_ms *
                 {'first': int(i == 0), 'last': int(i == n - 1), 'uniform': 1 / n}[self.distribution])
            inv = f'inv{i}'
            if self.boundary == 'surround':
                # Enqueue the initial non-attention work first. Gate the following setup,
                # intervening non-attention submissions and tail; never put a residual at entry.
                if self.distribution == 'profile':
                    # Half on either side of this invocation (shared gap between neighbors).
                    for site in [(f'inv{i}/gap', 'non_attention') if i else ('inv0', 'attention_setup'),
                                 (f'inv{i+1}/gap', 'non_attention') if i + 1 < n else ('tail', 'non_attention')]:
                        increments[site] = increments.get(site, 0.) + q / 2
                elif self.distribution == 'uniform':
                    increments['inv0', 'attention_setup'] = self.total_ms / (n + 1)
                    if i:
                        increments[f'{inv}/gap', 'non_attention'] = self.total_ms / (n + 1)
                    increments['tail', 'non_attention'] = self.total_ms / (n + 1)
                else:
                    increments[('inv0', 'attention_setup') if self.distribution == 'first' else
                               ('tail', 'non_attention')] = self.total_ms
            elif self.boundary == 'join':
                increments[inv, 'join'] = q
            else:
                blocks = 1 if phase == 'forward' else 2
                for b in range(blocks):
                    suffix = f'{inv}/block{b}'
                    site = {'post': (suffix, 'group_post'), 'local': (suffix, 'partial_attention'),
                            'dependent': (f'{inv}/block1', 'partial_attention') if phase == 'forward'
                            else (suffix, 'correction')}[self.boundary]
                    increments[site] = q / blocks
        require(math.isclose(sum(increments.values()), self.total_ms, abs_tol=1e-12), 'issue not conserved')
        return increments


class IssueGraph(AttentionGraph):
    def __init__(self, parents, costs, increments, serial_example=None):
        super().__init__('probe', parents, costs)
        self.increments = {r: dict(inc) for r, inc in increments.items()}
        self.cursor = {}; self.local = {}; self.submitted = {}
        self.serial_example = serial_example

    def node(self, kind, rank, suffix, predecessors, cost=0., *, identity=None):
        emit = super().node
        if rank is None:
            return emit(kind, rank, suffix, predecessors, cost, identity=identity)
        phase = self.parents[rank].attention_phase
        cursor = [self.cursor[rank]] if rank in self.cursor else []
        is_recv_use = phase == 'forward' and suffix.endswith('/block1')
        # The stream can reach the wait independent of the current handles. Observe
        # that frontier before a blocking drain return or a delay at dependent issue.
        if (kind == 'first_use' and is_recv_use) or (kind == 'correction' and phase == 'backward'):
            loc = [p for p in predecessors if p not in self.transfers]
            self.local[rank, suffix] = emit('uncensored_local', rank, suffix, [*loc, *cursor])
        site = (suffix, kind)
        if kind == 'post':  # one host batch, two endpoint views
            site = (suffix.rsplit('/', 1)[0], 'group_post')
        delay = self.increments[rank].pop(site, 0.)
        if delay:
            self.cursor[rank] = emit('host_issue', rank, suffix + '/' + kind, cursor, delay)
            cursor = [self.cursor[rank]]
        if rank == 0 and self.serial_example and (suffix, kind) == self.serial_example:
            # Reviewer fixture only: six prescribed ms strictly in series with the parent.
            cursor = [emit('example_serial_local', rank, suffix, [*predecessors, *cursor], 6.)]
            self.cursor[rank] = cursor[0]
        if (kind == 'partial_attention' and is_recv_use) or (kind == 'correction' and phase == 'backward'):
            self.submitted[rank, suffix] = emit('dependent_submission', rank, suffix, cursor)
        key = emit(kind, rank, suffix, [*predecessors, *cursor], cost, identity=identity)
        if kind == 'drain_return':
            # Only this explicitly selected policy blocks later host submissions.
            self.cursor[rank] = key
        return key


@cache
def transfers(spec, phase, members, n, batch):
    rounds = defaultdict(lambda: defaultdict(list)); pending = defaultdict(dict)
    for rank in members:
        for ordinal, row in enumerate(spec.expected(rank, 1, phase, batch)):
            i, b = row['invocation'], row['round']
            if i >= n:
                continue
            src, dst = row['source_rank'], row['destination_rank']
            direction = row['comm_func']
            pending[i, b, src, dst][direction] = Endpoint(rank, 'send_cp' if direction == 'isend' else 'recv_cp',
                                                        str(rank), (), row, ordinal)
    for (i, b, src, dst), pair in pending.items():
        send, recv = pair['isend'], pair['irecv']
        require(send.launch['payload_bytes'] == recv.launch['payload_bytes'], 'unmatched extent')
        rounds[i][b].append(Transfer(f'x/{i}/{b}/{src}->{dst}', send, recv))
    return rounds


def schedule_parent(spec, phase, batch, prices, arrivals, increments, *, lanes, holds, backend, n, serial_example=None):
    require(phase in spec.rounds and 0 < n <= spec.invocations and arrivals, 'incomplete parent')
    members = tuple(spec.members(next(iter(arrivals))))
    require(set(members) == prices.keys() == arrivals.keys() == increments.keys(), 'incomplete CP peer inputs')
    strategy = ATTENTION_STRATEGIES['p2p']
    for r in members:
        require(set(strategy.roles(phase, len(members))) == prices[r].keys() and
                all(math.isfinite(x) and x >= 0 for x in (*prices[r].values(), arrivals[r], *increments[r].values())),
                f'incomplete or invalid {phase} service/issue r{r}')
    parents = {r: Operation(phase + '_step', batch_id=batch, wrank_id=r, stage_id=r // 2,
                            op_kind='comp', cmd_uid=f'{r}/{phase}/{batch}') for r in members}
    for parent in parents.values():
        parent.attention_phase = phase
    g = IssueGraph(parents, lambda r, role: prices[r][role], increments, serial_example)
    rounds = transfers(spec, phase, members, n, batch)
    strategy.build(g, phase, rounds, forward_lanes=lanes, peer_holds=holds)
    require(not any(g.increments.values()), 'unknown submission boundary')

    # This harness supplies one parent rather than fabricating the missing PP, DP,
    # optimizer and other stage's commands. Exercise the engine's actual arrival,
    # transfer requests, timelines, completion registry and successor-release point.
    replay = AttentionReplay.__new__(AttentionReplay)
    replay.parents = {(r, phase, batch): g for r in members}; replay.pending = {g.identity}
    manager = TimelinesManager.__new__(TimelinesManager)
    manager.attention = replay; manager.cc_backend = backend; manager.mpu_info = None
    manager.completed_cmd_operations_by_uid = {}; manager.global_finished_operations = {}
    manager.stages_timeline_process_dict = {
        r: IndividualTimeline(SimpleNamespace(wrank_id=r, stage_id=r // 2, pre_stage=None, post_stage=None,
                                               rank=None, operations_list=[])) for r in members}
    for r in members:
        manager._schedule_context_parent(manager.stages_timeline_process_dict[r], parents[r], arrivals[r])
    require(not replay.pending and len(g.requests) == len(g.transfers) == n * len(spec.rounds[phase]) * 2,
            'incomplete transfer accounting')
    end = {r: p.finish_time for r, p in parents.items()}
    device = {}
    for r, p in parents.items():
        intervals = [(op.join_time, op.finish_time) for op in manager.stages_timeline_process_dict[r].comp_timeline
                     if hasattr(op, 'attention_node_id')]
        device[r] = interval_clock(intervals)(end[r])
        require(p in manager.completed_cmd_operations_by_uid.values() and p.duration == 0 and
                p.finish_time == g.nodes[g.joins[r]]['finish_ms'], 'missing engine completion')
    rows = []
    for i, blocks in rounds.items():
        for b, edges in blocks.items():
            release = max(g.nodes[e.identity]['finish_ms'] for e in edges)
            for r in members:
                suffix = f'inv{i}/block{1 if phase == "forward" else b}'
                prefix = f'{g.identity}/r{r}/'
                first = suffix + ('/partial_attention' if phase == 'forward' else '/correction')
                post = g.nodes[f'{prefix}inv{i}/block{b}/send_cp/post']['finish_ms']
                local = g.nodes[g.local[r, suffix]]['finish_ms']
                rows.append((r, i, b, post, local, g.nodes[g.submitted[r, suffix]]['finish_ms'], release,
                             g.nodes[prefix + first]['ready_ms'], max(0., release - local),
                             g.nodes[f'{prefix}inv{i}/join']['finish_ms'], end[r], max(end.values())))
    return end, rows, device


FIELDS = ('rank', 'inv', 'block', 'post', 'local_ready', 'dependent_submission', 'release', 'first_use',
          'exposed_wait', 'join', 'parent_completion', 'pair_parent_max')


def counterexample(spec):
    rows = []
    prices = {role: {'partial.0': 4., 'partial.1': 3., 'correction.0': 2., 'correction.1': 1.}.get(role, 0.)
              for role in ATTENTION_STRATEGIES['p2p'].roles('forward', 2)}
    for arrival in (0., 12.):
        for label, site in [('before', ('inv0/block0', 'first_use')), ('after', ('tail', 'non_attention'))]:
            ends, boundaries, _ = schedule_parent(spec, 'forward', 0, dict.fromkeys((0, 1), prices), {0: 0., 1: arrival},
                {0: {}, 1: {}}, lanes=ForwardLanes.ORDERED, holds=PeerHolds(),
                backend=SimpleNamespace(predict=lambda request: 1.), n=1, serial_example=site)
            rows.append(dict(peer_arrival=arrival, position=label, completion=ends, max_ms=max(ends.values()),
                             boundaries=[dict(zip(FIELDS, b, strict=True)) for b in boundaries]))
    return rows


def replay_floor(spec, phase, rank, prices, increments):
    """Optimistic replay completion: no charged transport, no peer holds, free lanes.

    Removing resource constraints and handles only deletes constraints. This is a
    lower bound for the candidate on the retained CMD clock, not its replay price.
    """
    n = spec.invocations
    parent = SimpleNamespace(cmd_uid='floor', attention_phase=phase)
    g = IssueGraph({rank: parent}, lambda r, role: prices[role], {rank: increments})

    def instant(graph, suffix, use, exchanges):
        posts = [graph.node('post', rank, suffix + '/send_cp', [use[rank]])] if exchanges else []
        return {rank: posts}, {rank: posts}

    rounds = {i: {b: [True] for b in range(len(spec.rounds[phase]))} for i in range(n)}
    ATTENTION_STRATEGIES['p2p'].build(g, phase, rounds, degree=2, post=instant, forward_lanes=ForwardLanes.INDEPENDENT)
    require(not g.increments[rank], 'unapplied replay issue')
    g.arrivals[rank] = 0.
    g.schedule(None, None)
    return g.nodes[g.joins[rank]]['finish_ms']
