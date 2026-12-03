"""Resolve qualified replay launches to occurrences of the roles serialized by the ring graph."""
from bisect import bisect_right
from collections import defaultdict
from itertools import groupby
import re

from analyze_nsys_launches import breakdown, cmd_identity, innermost, launch_phase
from context_budget_diagnostic import PROTOCOL
from src.core.context_attention import block_role
from target_dense_residuals import diagnostic_bookkeeping


def require(ok, detail):
    if not ok:
        raise ValueError('CP budget: ' + detail)


def launch_ownership(enclosing, explicit_commands, uid_uses, prefix, diagnostic, step, ordinal, pid, tid, correlation, *, bookkeeping=()):
    """Validate every owning phase before selecting a classification at the innermost entered CMD."""
    def contains(outer, inner):
        return outer['start'] <= inner['start'] and inner['end'] <= outer['end']

    def conflict(detail):
        raise ValueError(f'Conflicting launch owners for correlation {correlation} tid {tid}: {detail}')

    coordinate = str(diagnostic['rank']), str(diagnostic['rank'] // diagnostic['degree']), str(ordinal)
    explicit = [r for r in enclosing if r['text'].startswith(prefix + '|')]
    parents = [r for r in enclosing if 'phase' not in r['fields']]
    entered = [r for r in parents if r in explicit and 'autograd_node' not in r['fields']]
    nodes = [r for r in parents if 'autograd_node' in r['fields']]
    levels = sorted(entered or nodes, key=lambda r: r['end'] - r['start'])
    for p in levels:
        f = p['fields']
        if not f.get('cmd_uid') or (f['rank'], f['stage'], f['iter']) != coordinate:
            conflict(f'command outside diagnostic coordinate: {f}')
    for inner, outer in zip(levels, levels[1:]):
        if not contains(outer, inner) or (contains(inner, outer) and cmd_identity(inner) != cmd_identity(outer)):
            conflict('ambiguous entered commands')
    for r in nodes:
        owner = innermost(p for p in entered if contains(p, r))
        if (pid, cmd_identity(r)) not in explicit_commands or (entered and (not owner or cmd_identity(owner) != cmd_identity(r))):
            conflict('autograd provenance does not identify an entered command')

    parent = levels[0] if levels else innermost(parents)
    io = innermost(r for r in enclosing if r['fields'].get('phase') == 'replay_io')
    child = None
    applicable = [r for r in enclosing if r not in explicit and (not parent or contains(parent, r))]
    for r in explicit:
        f = r['fields']
        if 'phase' not in f:
            continue
        owner = next((p for p in levels if contains(p, r)), None)
        if levels and (not owner or (owner is not parent and not contains(r, parent))):
            conflict(f'phase crosses an entered command: {f}')
        if f['phase'] not in ('comm', 'compute'):
            conflict(f'unknown CMD phase: {f}')
        if owner and cmd_identity(r) == cmd_identity(owner):
            if cmd_identity(owner) == cmd_identity(parent):
                applicable.append(r)
            continue
        # observed() constructs a fresh command for each call and emits only its phase.
        observed = (diagnostic.get('observed_phases') and uid_uses[pid, f.get('cmd_uid')] == 1
                    and f.keys() == {'rank', 'stage', 'iter', 'op', 'cmd_uid', 'phase', 'state', 'batch'}
                    and re.fullmatch('cmd-[0-9a-f]{12}', f.get('cmd_uid', '')) and f['batch'] == 'None'
                    and f['state'] in ('None', 'warmup', 'steady', 'cooldown')
                    and (f['rank'], f['stage'], f['iter']) == coordinate
                    and step['start'] <= r['start'] and r['end'] <= step['end'])
        if observed and f['phase'] == 'comm' and f['op'] in ('all_reduce', 'broadcast'):
            if not owner and not (not parent and tid == step['tid'] and
                                  ((io and contains(r, io)) or f['cmd_uid'] in bookkeeping)):
                conflict(f'collective lacks an entered issuer or standalone replay I/O: {f}')
            if owner is parent:
                if child:
                    conflict('multiple phase-only collective identities')
                child = r
        elif (observed and diagnostic.get('standalone_pp') and not parent and tid == step['tid']
              and f['op'] == '_communicate' and f['phase'] == 'comm' and not child):
            child = r
        elif (observed and not parent and tid == step['tid'] and f['op'] == 'optimizer_step'
              and f['phase'] == 'compute' and f['state'] == 'None'):
            applicable.append(r)  # The capture labels zero_grad without entering a command.
        else:
            conflict(f'phase {f}, parent {owner and owner["fields"]}')
    if io:
        rank_label = f'scaling_replay_io|rank={diagnostic["rank"]}'
        labeled_screen_cut = diagnostic.get('mode') == 'replay' and io['text'].startswith(rank_label + '|step=')
        if (io['text'] != rank_label and not labeled_screen_cut) or (not parent and tid != step['tid']):
            conflict('replay I/O without rank and launch-thread provenance')
    operation = {k: child['fields'][k] for k in ('op', 'cmd_uid')} if child else None
    return parent, io or child or launch_phase(applicable), operation


def role_at(role, i, count):
    return ((role != 'before' or i == 0) and (role != 'after' or i == count-1) and (role != 'between' or i > 0))


class CausalPairInvocation:
    def __init__(self, phase, marks, where, *, report_only=False, allow_missing_forward_drain=False):
        self.report_only = report_only
        self.lane_scopes_complete = True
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
        require(self.posts.keys() == rounds and (self.drains.keys() == rounds or
                allow_missing_forward_drain and phase == 'forward' and not self.drains), f'{where}: incomplete posts/drains')
        for index in self.drains:
            require(self.posts[index]['end'] <= self.drains[index]['start'], f'{where}: reversed drain {index}')
        if phase == 'forward':
            self.lane_scopes_complete = [(i, s) for _, _, i, s in self.lanes] == [(0, 0), (1, 1), (1, 0), (2, 1)]
            require(self.lane_scopes_complete or report_only,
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

    def observe_known_stream(self, stream, slot):
        require(not (self.streams.get(stream, set()) - {slot}) and
                not any(slot in slots and other != stream for other, slots in self.streams.items()),
                f'{self.where}: conflicting stream {stream} for slot {slot}')
        self.streams[stream].add(slot)

    def role(self, row):
        t = row['launch_ns']
        if t < self.posts[0]['start']:
            return 'setup'
        require(not any(m['start'] <= t < m['end'] for m in (*self.posts.values(), *self.drains.values())),
                f'{self.where}: unexpected compute inside post/wait, correlation {row["correlation_id"]}')
        if self.phase == 'backward':
            block = int(t >= self.posts[1]['start'])
            return block_role('partial' if t < self.drains[block]['start'] else 'correction', block)
        if not self.lane_scopes_complete:
            return 'unresolved_lane'
        if t >= self.lanes[-1][1]:
            return 'finish'
        lane = self.lane(t)
        if self.lanes[1][0] <= t < self.lanes[2][1]:
            # The same host sweep can issue both roles: only the correlated stream selects one.
            slots = self.streams[row['stream']]
            if self.report_only and len(slots) != 1:
                return 'unresolved_lane'
            require(len(slots) == 1, f'{self.where}: unknown or ambiguous mixed stream for correlation {row["correlation_id"]}')
            return block_role('partial', 1) if slots == {1} else block_role('correction', 0)
        require(lane is not None, f'{self.where}: no forward lane for correlation {row["correlation_id"]}')
        sweep, slot = lane
        # The two unmixed sweeps must agree with their stream anchors.
        slots = self.streams[row['stream']]
        if self.report_only and slots != {slot}:
            return 'unresolved_lane'
        require(slots == {slot}, f'{self.where}: ambiguous stream {row["stream"]}, correlation {row["correlation_id"]}')
        return block_role('partial', sweep) if sweep < 2 and slots == {sweep % 2} else block_role('correction', sweep - 1)


FORWARD_ISSUE = ('setup', 'partial.0', 'partial.1', 'correction.0', 'correction.1')


def lane_verdict(row):
    expected = [*FORWARD_ISSUE, *(['finish'] if 'finish' in row['times'] else [])]
    if (row['missing'] or row['role_runs'] != expected or any(len(s) != 1 for s in row['streams'])
            or len(row['streams']) != 2 or row['streams'][0] == row['streams'][1]):
        return 'refused'
    if row['overlap_ms'] > 0:
        return 'overlapping'
    if all(row['times'][a]['last_end_ns'] <= row['times'][b]['first_launch_ns'] for a,b in zip(expected, expected[1:])):
        return 'serial-in-issue-order'
    return 'refused'


def forward_overlap(groups, i, missing_roles, scopes_complete):
    roles = {k: groups.get(k, []) for k in (*FORWARD_ISSUE, 'finish')}
    local = roles['partial.0'] + roles['correction.0']
    remote = roles['partial.1'] + roles['correction.1']

    def measure(select):
        a, b = ([(r['start_ns'], r['end_ns']) for r in lane if select(r)] for lane in (local, remote))
        x, y = map(breakdown.merged_length_ns, (a, b))
        both = x + y - breakdown.merged_length_ns(a + b)
        return dict(lane0_active_ms=x/1e6, lane1_active_ms=y/1e6, overlap_ms=both/1e6 if x and y else None,
                    fraction_of_shorter=both/min(x, y) if x and y else None)

    missing = list(missing_roles)
    missing.extend(k for k in FORWARD_ISSUE if not roles[k] and k not in missing)
    if not scopes_complete: missing.append('lane scopes')
    if groups.get('unresolved_lane'): missing.append('unresolved stream')
    if any(r['stream'] is None for r in local + remote): missing.append('missing stream ID')
    streams = [sorted({r['stream'] for r in lane if r['stream'] is not None}) for lane in (local, remote)]
    if any(len(s) != 1 for s in streams) or streams[0] == streams[1]:
        missing.append('two distinct streams')
    ordered = sorted((r for rows in roles.values() for r in rows), key=lambda r: (r['launch_ns'], r['correlation_id']))
    if any(not r['launch_ns'] <= r['start_ns'] < r['end_ns'] for r in ordered):
        missing.append('launch/device times')
    runs = [k for k, _ in groupby(r['budget_owner']['role'] for r in ordered)]
    times = {k: dict(first_launch_ns=min(r['launch_ns'] for r in rows), last_launch_ns=max(r['launch_ns'] for r in rows),
                     first_start_ns=min(r['start_ns'] for r in rows), last_end_ns=max(r['end_ns'] for r in rows))
             for k, rows in roles.items() if rows}
    gaps = {f'{a}->{b}': times[b]['first_launch_ns'] - times[a]['last_end_ns']
            for a, b in zip(runs, runs[1:])}
    work = measure(lambda _: True)
    row = dict(invocation=i, missing=missing, streams=streams, role_runs=runs, times=times,
               issue_gaps_ns=gaps, **work, kernels=measure(lambda r: r['activity']=='kernel'),
               memory=measure(lambda r: r['activity']!='kernel'))
    row['verdict'] = lane_verdict(row)
    return row


def interval_clock(intervals):
    """Cumulative union up to a timestamp, in the units of the intervals."""
    starts, ends, totals = [], [], []
    for a, b in sorted(intervals):
        if ends and a <= ends[-1]:
            ends[-1] = max(ends[-1], b)
        else:
            totals.append(totals[-1] + ends[-1] - starts[-1] if starts else 0)
            starts.append(a); ends.append(b)
    def clock(t):
        j = bisect_right(starts, t) - 1
        return totals[j] + min(ends[j], t) - starts[j] if j >= 0 else 0.
    return clock


def active_clock(rows):
    clock = interval_clock((r['start_ns'], r['end_ns']) for r in rows)
    return lambda ns: clock(ns) / 1e6


def attribute_step(step, marks, diagnostic, summarize, commands):
    """One pass over joined activities; device times are only used to measure the selected work."""
    ordinal = int(step['label'].split('sample=')[-1]); rank = diagnostic['rank']
    require(f'|rank={rank}|' in step['label'], 'profile rank differs from diagnostic replay')
    report_only = diagnostic.get('report_only', False)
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
            inv['strategy'] = diagnostic['strategy'].classifier(phase, inv['marks'], f'{uid}/inv{index}', report_only=report_only)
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
    residuals = [r for r in step['activities'] if not (r['in_replay_io'] or r['launch_parent'] or r['op'])]
    bookkeeping = diagnostic_bookkeeping(step, commands, residuals, diagnostic)
    collectives = []
    for row in step['activities']:
        uid, t = row['launch_parent'], row['launch_ns']
        if 'bookkeeping' in row:
            row['budget_owner'] = dict(role='step_bookkeeping', rank=rank, step=ordinal, **row['bookkeeping'])
            excluded['step_bookkeeping'].append(row)
            continue
        if row['in_replay_io'] or row['kind'] == 'comm' or uid not in parents:
            op = row['launch_op'] or row['op']
            other_op = op and op not in ('forward_step', 'backward_step')
            require(row['in_replay_io'] or (row['kind'] == 'comm' and (uid in parents or other_op)) or other_op,
                    f'missing launch provenance for correlation {row["correlation_id"]} tid {row["launch_tid"]}')
            reason = 'replay_io' if row['in_replay_io'] else 'communication' if row['kind'] == 'comm' else 'outside_parent'
            row['budget_owner'] = dict(role=reason, rank=rank, step=ordinal, op=op, cmd_uid=uid or row['cmd_uid'],
                                       provenance='replay_io' if row['in_replay_io'] else op)
            if 'collective' in row:
                issuer = dict(op=op, cmd_uid=uid) if uid else None
                row['budget_owner'].update(issuer=issuer, collective=row['collective'])
                collectives.append(dict(role=reason, issuer=issuer, collective=row['collective'], **{key: row[key]
                    for key in ('activity', 'activity_id', 'correlation_id', 'launch_tid', 'launch_ns', 'start_ns', 'end_ns')}))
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
        require(row['kind'] == 'compute', f'missing compute provenance for correlation {row["correlation_id"]} tid {row["launch_tid"]}')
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
        overlap = []
        for i, inv in enumerate(invs):
            strategy = inv['strategy']
            for row in inv['work']:
                assign(row, uid, i, strategy.role(row))
            roles = diagnostic['strategy'].graph.roles(phase, diagnostic['degree'])
            if groups[uid, i, 'unresolved_lane']:
                roles = (*roles, 'unresolved_lane')
            missing = []
            for role in roles:
                if not role_at(role, i, len(invs)):
                    continue
                rows = groups[uid, i, role]
                if role.startswith(('partial.', 'correction.')) and not rows:
                    require(report_only and phase == 'forward', f'{uid}/inv{i}: missing GPU activity for {role}')
                    missing.append(role)
                occurrence.append(dict(invocation=i, role=role, count=len(rows), **summarize(rows)))
                parent_work.extend(rows)
                parent_roles[role].extend(rows)
            if phase == 'forward':
                row = forward_overlap({role: groups[uid, i, role] for role in roles}, i, missing, strategy.lane_scopes_complete)
                require(report_only or not row['missing'], f'{uid}/inv{i}: {row["missing"]}')
                post, drain = strategy.posts[0], strategy.drains[0]
                copy = copies[uid, i, 0]
                row['peer'] = dict(post_host_ns=[post['start'], post['end']], drain_host_ns=[drain['start'], drain['end']],
                                   copy_first_launch_ns=min((r['launch_ns'] for r in copy), default=None),
                                   copy_last_end_ns=max((r['end_ns'] for r in copy), default=None))
                overlap.append(row)
        # The copy completion is an external readiness observation. Use a clock which advances
        # only during actual compute or replay-copy activity; host dispatch gaps cost nothing.
        from itertools import chain
        transfers = [(i, b, copies[uid, i, b]) for i, inv in enumerate(invs) for b in inv['strategy'].posts]
        all_rows = parent_work + list(chain.from_iterable(rows for _, _, rows in transfers))
        clock = active_clock(all_rows)
        compute_clock = active_clock(parent_work)
        waits = []
        for i, b, rows in transfers:
            require(rows, f'{uid}/inv{i}/post{b}: no qualified replay copy launch')
            post_start = invs[i]['strategy'].posts[b]['start']
            # The post follows previously issued parent work. It is independent of when
            # the copy finishes (which can hide a misplaced post from the first-use check).
            post = max((r['end_ns'] for r in parent_work if r['launch_ns'] < post_start), default=0)
            local = post if phase == 'forward' else max(r['end_ns'] for r in groups[uid, i, block_role('partial', b)])
            times = dict(post=post, local_ready=local)
            if phase == 'forward' and not overlap[i]['missing']:
                # Match p2p_attention's join of the two corrected lanes before attention_finish.
                for role, landmark in [('partial', 'partial_start'), ('correction', 'correction_start')]:
                    times[landmark] = min(r['start_ns'] for r in groups[uid, i, block_role(role, b)])
                times['join'] = max(r['end_ns'] for role in ('partial.0', 'correction.0', 'partial.1', 'correction.1')
                                    for r in groups[uid, i, role])
            ready = clock(max(r['end_ns'] for r in rows))
            waits.append(dict(invocation=i, block=b, copy_ready_ms=ready, local_ready_ms=clock(local),
                              exposed_ms=max(0., ready-clock(local)), copy_active_ms=summarize(rows)['active_ms'],
                              positions={k: clock(v) for k, v in times.items()},
                              compute_positions={k: compute_clock(v) for k, v in times.items()}))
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
                step_bookkeeping=bookkeeping, collectives=collectives,
                exclusions={key: dict(count=len(rows), **summarize(rows)) for key, rows in excluded.items()})
