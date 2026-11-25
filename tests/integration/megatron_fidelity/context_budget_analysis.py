"""Resolve qualified replay launches to occurrences of the roles serialized by the ring graph."""
from bisect import bisect_right
from collections import defaultdict

from analyze_nsys_launches import breakdown
from context_budget_diagnostic import PROTOCOL
from src.core.context_attention import block_role


def require(ok, detail):
    if not ok:
        raise ValueError('CP budget: ' + detail)


class CausalPairInvocation:
    def __init__(self, phase, marks, where):
        self.phase, self.where = phase, where
        self.posts, self.drains, self.lanes = {}, {}, []
        for m in marks:
            f = m['fields']
            if f['event'] == 'lane':
                self.lanes.append((m['start'], m['end'], int(f['sweep']), int(f['slot'])))
            else:
                table = {'post': self.posts, 'drain': self.drains}[f['event']]
                index = int(f['block'])
                require(index not in table, f'{where}: duplicate logical {f["event"]} {index}')
                table[index] = m
        rounds = set(range(1 if phase == 'forward' else 2))
        require(self.posts.keys() == self.drains.keys() == rounds, f'{where}: incomplete posts/drains')
        for index in rounds:
            require(self.posts[index]['end'] <= self.drains[index]['start'], f'{where}: reversed drain {index}')
        if phase == 'forward':
            require([(i, s) for _, _, i, s in self.lanes] == [(0, 0), (1, 1), (1, 0), (2, 1)],
                    f'{where}: unexpected forward stream scopes')
        else:
            require(not self.lanes and self.drains[0]['end'] <= self.posts[1]['start'],
                    f'{where}: backward post before dKV drain')
        self.streams = defaultdict(set)

    def lane(self, launch):
        return next(((i, s) for start, end, i, s in self.lanes if start <= launch < end), None)

    def observe_stream(self, row):
        lane = self.lane(row['launch_ns'])
        if lane is not None and lane[0] != 1:
            self.streams[row['stream']].add(lane[1])

    def role(self, row):
        t = row['launch_ns']
        if t < self.posts[0]['start']:
            return 'setup'
        require(not any(m['start'] <= t < m['end'] for m in (*self.posts.values(), *self.drains.values())),
                f'{self.where}: unexpected compute inside post/wait, correlation {row["correlation_id"]}')
        if self.phase == 'backward':
            block = int(t >= self.posts[1]['start'])
            return block_role('partial' if t < self.drains[block]['start'] else 'correction', block)
        if t >= self.lanes[-1][1]:
            return 'finish'
        lane = self.lane(t)
        if self.lanes[1][0] <= t < self.lanes[2][1]:
            # The same host sweep can issue both roles: only the correlated stream selects one.
            slots = self.streams[row['stream']]
            require(len(slots) == 1, f'{self.where}: unknown or ambiguous mixed stream for correlation {row["correlation_id"]}')
            return block_role('partial', 1) if slots == {1} else block_role('correction', 0)
        require(lane is not None, f'{self.where}: no forward lane for correlation {row["correlation_id"]}')
        sweep, slot = lane
        # The two unmixed sweeps must agree with their stream anchors.
        slots = self.streams[row['stream']]
        require(slots == {slot}, f'{self.where}: ambiguous stream {row["stream"]}, correlation {row["correlation_id"]}')
        return block_role('partial', sweep) if sweep < 2 and slots == {sweep % 2} else block_role('correction', sweep - 1)


def forward_overlap(groups, uid, i):
    def intervals(role):
        return [(r['start_ns'], r['end_ns']) for r in groups[uid, i, role]]
    local = intervals('partial.0') + intervals('correction.0')
    remote = intervals('partial.1')
    a, b = map(breakdown.merged_length_ns, (local, remote))
    require(min(a, b) > 0, f'{uid}/inv{i}: no positive forward lane activity')
    intersection = a + b - breakdown.merged_length_ns(local + remote)
    return dict(invocation=i, lane0_active_ms=a/1e6, lane1_active_ms=b/1e6,
                overlap_ms=intersection/1e6, fraction_of_shorter=intersection/min(a, b))


def attribute_step(step, marks, diagnostic, summarize):
    """One pass over joined activities; device times are only used to measure the selected work."""
    ordinal = int(step['label'].split('sample=')[-1]); rank = diagnostic['rank']
    require(f'|rank={rank}|' in step['label'], 'profile rank differs from diagnostic replay')
    parents = defaultdict(list)
    owners = {}
    local_marks = defaultdict(list)
    for m in marks:
        local_marks[m['tid']].append(m)
    consumed = 0
    for tid, rows in local_marks.items():
        active = None
        for m in rows:
            f = m['fields']
            if f['event'] == 'invocation':
                require(f['run'] == diagnostic['run'] and (int(f['rank']), int(f['step'])) == (rank, ordinal),
                        f'rank {rank} step {ordinal}: wrong diagnostic replay identity')
                require(active is None or active['end'] <= m['start'], 'nested attention invocations')
                active = dict(m, marks=[], work=[])
                parents[f['uid']].append(active)
            else:
                require(active and active['start'] <= m['start'] < m['end'] <= active['end'],
                        f'unowned {f["event"]} on launch thread {tid}')
                active['marks'].append(m)
            consumed += 1
    observed = set()
    windows = defaultdict(list)
    for row in step['phase_ranges']:
        f = row['fields']
        if f.get('op') in ('forward_step', 'backward_step') and f.get('phase') == 'compute' and f.get('cmd_uid'):
            windows[f['cmd_uid']].append(row)
    require(windows.keys() == parents.keys(), f'rank {rank} step {ordinal}: missing CMD or invocation landmarks')
    for uid, invs in parents.items():
        invs.sort(key=lambda m: m['start'])
        f = invs[0]['fields']; phase, mb = f['phase'], int(f['mb'])
        require((phase, mb) not in observed and len(invs) == diagnostic['invocations'],
                f'{uid}: missing or duplicate parent/invocation')
        observed.add((phase, mb))
        for index, inv in enumerate(invs):
            q = inv['fields']
            require((q['phase'], int(q['mb']), int(q['inv'])) == (phase, mb, index) and
                    (index == 0 or invs[index-1]['end'] <= inv['start']) and any(
                        w['tid'] == inv['tid'] and w['start'] <= inv['start'] < inv['end'] <= w['end']
                        and w['fields']['op'] == phase + '_step' for w in windows[uid]),
                    f'{uid}: invalid invocation {index} or missing launch-thread CMD provenance')
            inv['strategy'] = diagnostic['strategy'].classifier(phase, inv['marks'], f'{uid}/inv{index}')
        owners[uid] = (phase, mb, [m['start'] for m in invs])
    require(observed == {(p, mb) for p in ('forward', 'backward') for mb in range(diagnostic['microbatches'])},
            'incomplete forward/backward parent inventory')
    groups = defaultdict(list)
    excluded = defaultdict(list)
    copies = defaultdict(list)
    def assign(row, uid, index, role):
        groups[uid, index, role].append(row)
        phase, mb, _ = owners[uid]
        row['budget_owner'] = dict(rank=rank, step=ordinal, phase=phase, mb=mb, cmd_uid=uid, invocation=index,
                                   block=int(role.split('.')[1]) if '.' in role else None, role=role)
    for row in step['activities']:
        uid, t = row['launch_parent'], row['launch_ns']
        if row['in_replay_io'] or row['kind'] == 'comm' or uid not in parents:
            # Outside the graph we still need a launch-thread owner. The step range owns
            # top-level boilerplate only on its own thread and outside all attention CMDs.
            step_owned = row['launch_tid'] == step['global_tid'] and not any(
                w['start'] <= t < w['end'] for spans in windows.values() for w in spans)
            other_op = row['op'] and row['op'] not in ('forward_step', 'backward_step')
            require(row['in_replay_io'] or row['kind'] == 'comm' or other_op or step_owned,
                    f'missing launch provenance for correlation {row["correlation_id"]} tid {row["launch_tid"]}')
            reason = 'replay_io' if row['in_replay_io'] else 'communication' if row['kind'] == 'comm' else 'outside_parent'
            row['budget_owner'] = dict(role=reason, rank=rank, step=ordinal, op=row['op'], cmd_uid=uid,
                                       provenance=row['kind'] or 'launch-thread step')
            if reason == 'replay_io' and uid in parents:
                index = bisect_right(owners[uid][2], t) - 1
                if index >= 0:
                    inv = parents[uid][index]
                    for block, post in inv['strategy'].posts.items():
                        if post['tid'] == row['launch_tid'] and post['start'] <= t < post['end']:
                            copies[uid, index, block].append(row)
                            row['budget_owner'].update(phase=owners[uid][0], mb=owners[uid][1], invocation=index, block=block)
            excluded[reason].append(row)
            continue
        require(row['kind'] == 'compute', f'missing compute provenance for correlation {row["correlation_id"]}')
        phase, mb, starts = owners[uid]
        index = bisect_right(starts, t) - 1
        invs = parents[uid]
        if index >= 0 and t < invs[index]['end']:
            inv = invs[index]
            require(row['launch_tid'] == inv['tid'], f'no invocation provenance for correlation {row["correlation_id"]}')
            inv['strategy'].observe_stream(row)
            inv['work'].append(row)
        else:
            role = 'before' if index < 0 else 'after' if index == len(invs)-1 else 'between'
            assign(row, uid, min(index + 1, len(invs)-1), role)
    samples = []
    for uid, invs in parents.items():
        phase, mb, _ = owners[uid]
        occurrence = []
        parent_roles = defaultdict(list)
        parent_work = []
        for i, inv in enumerate(invs):
            strategy = inv['strategy']
            for row in inv['work']:
                assign(row, uid, i, strategy.role(row))
            for role in diagnostic['strategy'].graph.roles(phase, diagnostic['degree']):
                if role == 'before' and i or role == 'after' and i != len(invs)-1 or role == 'between' and not i:
                    continue
                rows = groups[uid, i, role]
                if role.startswith(('partial.', 'correction.')):
                    require(rows, f'{uid}/inv{i}: missing GPU activity for {role}')
                occurrence.append(dict(invocation=i, role=role, count=len(rows), **summarize(rows)))
                parent_work.extend(rows)
                parent_roles[role].extend(rows)
        # The copy completion is an external readiness observation. Use a clock which advances
        # only during actual compute or replay-copy activity; host dispatch gaps cost nothing.
        from itertools import chain
        transfers = [(i, b, copies[uid, i, b]) for i, inv in enumerate(invs) for b in inv['strategy'].posts]
        all_rows = parent_work + list(chain.from_iterable(rows for _, _, rows in transfers))
        intervals = sorted((r['start_ns'], r['end_ns']) for r in all_rows)
        starts, ends, totals = [], [], []
        for a, b in intervals:
            if ends and a <= ends[-1]:
                ends[-1] = max(ends[-1], b)
            else:
                totals.append(totals[-1] + ends[-1] - starts[-1] if starts else 0)
                starts.append(a); ends.append(b)

        def clock(t):
            j = bisect_right(starts, t) - 1
            return (totals[j] + min(ends[j], t) - starts[j]) / 1e6 if j >= 0 else 0.
        waits = []
        for i, b, rows in transfers:
            require(rows, f'{uid}/inv{i}/post{b}: no qualified replay copy launch')
            if phase == 'backward':
                predecessor = groups[uid, i, block_role('partial', b)]
            else:
                # The second lane starts with the invocation's initial ready edge (before post).
                predecessor = [r for r in parent_work if r['launch_ns'] < invs[i]['strategy'].posts[0]['start']]
            ready = clock(max(r['end_ns'] for r in rows))
            local = clock(max((r['end_ns'] for r in predecessor), default=0))
            waits.append(dict(invocation=i, block=b, copy_ready_ms=ready, local_ready_ms=local,
                              exposed_ms=max(0., ready-local), copy_active_ms=summarize(rows)['active_ms']))
        overlap = [forward_overlap(groups, uid, i) for i in range(len(invs))] if phase == 'forward' else []
        samples.append(dict(phase=phase, mb=mb, cmd_uid=uid, roles=occurrence, waits=waits, forward_overlap=overlap,
            role_totals={role: dict(count=len(rows), **summarize(rows)) for role, rows in parent_roles.items()},
            count=len(parent_work), **summarize(parent_work)))
    require(sum(len(rows) for rows in (*groups.values(), *excluded.values())) == len(step['activities']),
            'activity conservation failed')
    step_roles = defaultdict(lambda: defaultdict(list))
    for (uid, _, role), rows in groups.items():
        step_roles[owners[uid][0]][role].extend(rows)
    compute = [r for rows in groups.values() for r in rows]
    return dict(rank=rank, step=ordinal, parents=samples, landmark_count=consumed,
                compute=dict(count=len(compute), **summarize(compute)),
                roles={phase: {role: dict(count=len(rows), **summarize(rows)) for role, rows in by_role.items()}
                       for phase, by_role in step_roles.items()},
                exclusions={key: dict(count=len(rows), **summarize(rows)) for key, rows in excluded.items()})
