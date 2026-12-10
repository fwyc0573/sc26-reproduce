"""Identify scalar bookkeeping between the final commands of an Expert overlap step."""

from bisect import bisect_right
import re

from target_dense_residuals import provenance_stack


# The fixed training call sequence is established independently for the native and
# replay checkouts. The two trailing reads of the norm come from the same function.
ROLES = {'rerun': ('int', 4), 'sample_count': ('long', 8),
         'update_ok': ('int', 4), 'grad_norm': ('float', 4)}
STACKS = {('aten::fill_', 'aten::empty_strided', 'aten::_to_copy', 'aten::to'): 'fill',
          ('aten::copy_', 'aten::_to_copy', 'aten::to'): 'write',
          ('aten::_local_scalar_dense', 'aten::item'): 'read'}
GAPS = ((('rerun', 'fill'), ('rerun', 'write')),
        (('rerun', 'read'), ('sample_count', 'fill'), ('sample_count', 'write')),
        (('sample_count', 'read'),),
        (('update_ok', 'fill'), ('update_ok', 'write')),
        (('update_ok', 'read'), ('grad_norm', 'fill'), ('grad_norm', 'write')),
        (('grad_norm', 'read'), ('grad_norm', 'read')))


def scalar_witness(connection, step, commands):
    """Return row identities only if every scalar matches its source, device and gap."""
    coordinate = re.fullmatch(r'dense_native_sample\|rank=([0-7])\|sample=(\d+)', step['label'])
    if not coordinate:
        return {}
    rank, ordinal = coordinate.groups()
    stage = str(int(rank) // 4)
    tid, lo, hi = step['global_tid'], step['start_ns'], step['end_ns']
    outer, active = [], []
    for scope in sorted(commands, key=lambda s: (s['start'], -s['end'])):
        a, b, f = scope['start'], scope['end'], scope['fields']
        if (scope['tid'] != tid or not lo <= a < b <= hi or not f.get('cmd_uid')
                or (f.get('rank'), f.get('stage'), f.get('iter')) != (rank, stage, ordinal)):
            return {}
        while active and active[-1][1] <= a:
            active.pop()
        if active and (b > active[-1][1] or (a, b) == active[-1]):
            return {}
        if not active:
            outer.append(scope)
        active.append((a, b))
    tail = [i for i, s in enumerate(outer) if s['fields']['op'] == 'dp_allreduce']
    if len(tail) != 1:
        return {}
    edges = outer[tail[0]:]
    ops = ['dp_allreduce', 'all_reduce', 'broadcast', 'optimizer_step', 'all_reduce', 'all_reduce']
    if stage == '1':
        ops.append('all_reduce')  # Last-stage loss reporting follows the MAX for the norm.
    if ([s['fields']['op'] for s in edges] != ops
            or len({s['fields']['cmd_uid'] for s in edges}) != len(ops)):
        return {}
    starts = [s['start'] for s in edges] + [hi]
    observed = [[] for _ in GAPS]
    for row in sorted(step['unknown_activities'], key=lambda e: e['launch_ns']):
        stack = provenance_stack(row, step)
        action = STACKS.get(tuple(stack[:-1])) if stack and stack[-1] == step['label'] else None
        if action is None:
            continue
        at = row['launch_ns']
        i = bisect_right(starts, at) - 1
        if not 0 <= i < len(GAPS) or len(observed[i]) >= len(GAPS[i]):
            return {}
        role, expected = GAPS[i][len(observed[i])]
        scopes = row['enclosing_nvtx'][:-1]
        if (action != expected or not edges[i]['end'] <= at < starts[i+1]
                or any(not edges[i]['end'] <= s['start'] < s['end'] <= starts[i+1] for s in scopes)
                or any(not b['start'] <= a['start'] < a['end'] <= b['end'] for a, b in zip(scopes, scopes[1:]))
                or (observed[i] and observed[i][-1][0] == at)):
            return {}
        dtype, width = ROLES[role]
        activity, rowid = row['activity'], row['activity_id']
        if action == 'fill' and activity == 'kernel':
            physical = connection.execute('SELECT s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k '
                'JOIN StringIds s ON s.id=k.demangledName WHERE k.rowid=?', (rowid,)).fetchone()
            if not physical or f'FillFunctor<{dtype}>' not in physical[0]:
                return {}
        elif action in ('read', 'write') and activity == 'memcpy':
            physical = connection.execute('SELECT copyKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE rowid=?',
                                          (rowid,)).fetchone()
            # CUPTI_ACTIVITY_MEMCPY_KIND_HTOD=1, DTOH=2.
            if physical != (1 if action == 'write' else 2, width):
                return {}
        else:
            return {}
        observed[i].append((at, (activity, rowid), role))
    if any(len(rows) != len(spec) for rows, spec in zip(observed, GAPS)):
        return {}
    return {identity: role for rows in observed for _, identity, role in rows}
