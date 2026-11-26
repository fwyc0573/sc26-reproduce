"""Read the placement study inputs. Run `markers` with the pilot's bound reader on PYTHONPATH."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


def require(ok, message):
    if not ok:
        raise ValueError(message)


def marker_aggregates(directory):
    from attention_elapsed_plan import read_plan
    from report_attention_landmarks import read_business, read_ledger

    plan, digest = read_plan(directory / 'plan.json')
    require(plan['case'] == 'dense_te_cp2' and plan['pilot_steps'] == 2, 'wrong marker pilot')
    result = []
    for slot in plan['launches']:
        if slot['purpose'] != 'marker-free':
            continue
        path = directory / 'receipts' / f"rank{slot['rank']}" / slot['slot'] / 'business.json'
        _, _, cells, _ = read_business(path, plan, digest, slot)
        # read_business checks rank, phase, microbatch, timing basis and measured ordinals.
        result.append(dict(**slot, sha256=sha256(path.read_bytes()).hexdigest(), parents=[
            dict(step=s, phase=p, mb=b, ms=ms) for (s, p, b), ms in cells.items()]))
    require(Counter(r['rank'] for r in result) == {0: 12, 3: 12}, 'incomplete marker-free inventory')
    # An independent scale for a perturbation, never a host cost estimate. Sum
    # within-role spacings only; never bridge a post, a drain or two different roles.
    spacings = {}
    for rank in plan['ranks']:
        groups = read_ledger(plan, rank)
        per_inv = defaultdict(float)
        for (step, phase, mb, inv, role), rows in groups.items():
            if role in ('before', 'between', 'after'):
                continue
            require(step == 1, 'foreign ordinal in pilot ledger')
            times = [r['launch_ns'] for r in rows]
            if times:
                per_inv[phase, mb, inv] += (max(times) - min(times)) / 1e6
        require(set(per_inv) == {(p, b, i) for p in plan['phases'] for b in range(plan['microbatches'])
                                for i in range(16)}, 'incomplete per-invocation diagnostic issue inventory')
        spacings[rank] = {f'{phase}/{mb}': [per_inv[phase, mb, i] for i in range(16)]
                          for phase in plan['phases'] for mb in range(plan['microbatches'])}
    return dict(case=plan['case'], plan_sha256=digest, qualification_sha256=plan['qualification_sha256'],
                manifest=plan['manifest'], steps=plan['measured'], runs=result,
                spacing_ms=spacings, ledger_sha256={r: v[1] for r, v in plan['ledgers'].items()})


def pilot_roles(report, spec):
    from context_budget import STRATEGIES, inventory
    from context_budget_analysis import role_at

    case = spec.case
    require(report['kind'] == 'diagnostic_report_only' and report['case'] == case.name and
            report['pilot_steps'] == 2, 'expected a report-only pilot diagnostic')
    sample, = report['samples']
    rank = report['rank']
    require(sample['rank'] == rank and sample['step'] == 1, 'wrong diagnostic coordinates')
    require(report['sqlite_sha256'] == sample['lane_capture']['sqlite_sha256'], 'wrong diagnostic capture')
    inventory(((p['phase'], p['mb']) for p in sample['parents']),
              ((p, b) for p in spec.rounds for b in range(case.microbatches)), 'diagnostic parents')
    cells = defaultdict(lambda: defaultdict(list))
    for p in sample['parents']:
        phase = p['phase']
        roles = STRATEGIES[case.context_operands].graph.roles(phase, case.cp)
        inventory(((x['invocation'], x['role']) for x in p['roles']), ((i, role)
                  for i in range(spec.invocations) for role in roles if role_at(role, i, spec.invocations)),
                  f"rank {rank} {phase} mb {p['mb']} role occurrences")
        for x in p['roles']:
            require(0 <= x['active_ms'] <= x['gpu_activity_ms'] + 1e-12 and
                    math.isclose(x['kernel_ms'] + x['memory_ms'], x['gpu_activity_ms'], abs_tol=1e-12),
                    'device accounting mismatch')
            require(x['count'] > 0 or (x['active_ms'] == 0 and not x['role'].startswith(('partial', 'correction'))),
                    'unresolved device occurrence')
            cells[phase][x['role']].append(x)
    return {p: {k: dict(occurrences=len(rows), activities=sum(x['count'] for x in rows),
                         **{f: median(x[f] for x in rows) for f in ('active_ms', 'gpu_activity_ms')})
                for k, rows in by_role.items()} for p, by_role in cells.items()}


def compatible_runs(floors, runs):
    """Necessary replay-only check for a proposal of minimum local issue times (ms).

    Compare an entire launch, including the sum of its actual CMDs per phase. A short
    floor is not an elapsed prediction. No residual is inferred from this inequality.
    """
    require(bool(runs) and bool(floors), 'missing aggregate inputs')
    matches = []
    for run in runs:
        values = {(x['phase'], x['mb']): x['ms'] for x in run['parents']}
        require(len(values) == len(run['parents']) and values.keys() == floors.keys(), 'incomplete marker-free parent')
        require(all(math.isfinite(x) and x >= 0 for x in (*values.values(), *floors.values())), 'invalid aggregate')
        # CMD producer rounds to .01 ms. The phase sum is of these same CMDs,
        # not four independently selectable draws or a second independent clock.
        phases = {p for p, _ in values}
        if all(floors[k] <= v + .005 + 1e-12 for k, v in values.items()) and all(
                sum(floors[k] - v for k, v in values.items() if k[0] == p) <=
                .005 * sum(k[0] == p for k in values) + 1e-12 for p in phases):
            matches.append(run['slot'])
    return matches


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pilot', type=Path)
    # Use -m with the capture checkout first: executing this file by path would
    # put its own integration directory before the capture reader.
    print(json.dumps(marker_aggregates(parser.parse_args().pilot), allow_nan=False))
