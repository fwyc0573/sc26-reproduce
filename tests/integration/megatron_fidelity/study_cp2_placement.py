"""Report-only dense_te_cp2 placement sweep. Never a formal budget or a native step reader."""
import argparse
import csv
from dataclasses import asdict
import gzip
from itertools import product
import json
from pathlib import Path

from context_budget import budget_windows, digest, get_case, protocol
from src.core.cc_backend.analytical_backend import AnalyticalCCBackend
from cp2_placement_graph import (FIELDS, ForwardLanes, PeerHolds, Placement, counterexample,
                                 replay_floor, schedule_parent)
from cp2_placement_inputs import compatible_runs, pilot_roles, require


BOUNDARIES = ('post', 'local', 'dependent', 'join', 'surround')


def candidates():
    yield 'post', 'uniform', 0.
    yield from product(BOUNDARIES, ('first', 'uniform', 'last'), (16., 48., 96.))
    for boundary in BOUNDARIES:
        yield boundary, 'profile', None  # each parent keeps its diagnostic per-invocation spacings


def span(values):
    return [min(values), max(values)]


def marker_summary(runs):
    cells = {}; phase_sums = {}
    for run in runs:
        sums = {}
        for x in run['parents']:
            p = x['phase']; cells.setdefault(f"{p}/mb{x['mb']}", []).append(x['ms'])
            sums[p] = sums.get(p, 0) + x['ms']
        for p, v in sums.items():
            phase_sums.setdefault(p, []).append(v)
    return dict(parents={k: span(v) for k, v in cells.items()}, phases={k: span(v) for k, v in phase_sums.items()})


def coverage(case, diagnostic_steps, marker_steps):
    pool, held = budget_windows(case)
    missing = {}
    for rank in range(case.world):
        missing[rank] = {
            'pool_device': sorted(set(pool) - diagnostic_steps.get(rank, set())),
            'held_device': sorted(set(held) - diagnostic_steps.get(rank, set())),
            'held_markers': sorted(set(held) - marker_steps.get(rank, set())),
        }
    return missing


def study(diag, reports, markers, raw_pilot, output):
    case = get_case('dense_te_cp2'); spec = protocol(case)
    pooling, held = budget_windows(case)
    evidence = json.loads(markers.read_bytes())
    require(evidence['case'] == case.name and evidence['steps'] == [1] and
            evidence['plan_sha256'] == digest(raw_pilot / 'plan.json'), 'foreign marker summary')
    for rec in evidence['runs']:
        require(rec['purpose'] == 'marker-free' and rec['sha256'] == digest(
            raw_pilot / 'receipts' / f"rank{rec['rank']}" / rec['slot'] / 'business.json'), 'marker receipt changed')
    result = dict(case=case.name, report_only=True, formal_eligible=False, formal_pool=list(pooling),
                  formal_held=list(held), observed_ordinals=evidence['steps'],
                  marker_plan_sha256=evidence['plan_sha256'], report_sha256=list(map(digest, reports)),
                  counterexample=counterexample(spec), ranks={})
    backend = AnalyticalCCBackend(None)
    output.mkdir(exist_ok=False)
    with gzip.open(output / 'boundaries.csv.gz', 'wt', compresslevel=1, newline='') as detail:
        writer = csv.writer(detail)
        writer.writerow(('scenario', 'source_rank', 'phase', 'mb', 'arrival', *FIELDS))
        index = 0
        for path in reports:
            summary = json.loads(path.read_bytes()); r = summary['rank']; peer, = set(spec.members(r)) - {r}
            business = diag / f'rank{r}/samples/business.json'
            require(summary['business_sha256'] == digest(business) and summary['sqlite_sha256'] == digest(
                diag / f'rank{r}/diagnostic.sqlite'), 'foreign diagnostic summary')
            binding = json.loads(business.read_bytes())['budget_diagnostic']
            require(all(binding[k] == evidence[k] for k in ('qualification_sha256', 'manifest')), 'different operands')
            roles = pilot_roles(summary, spec)
            # Deliberate controlled endpoint: posts and dependencies, no local payload work.
            # Never silently impute its values to the missing case rank.
            prices = {p: {r: {k: x['active_ms'] for k, x in table.items()}, peer: dict.fromkeys(table, 0.)}
                      for p, table in roles.items()}
            runs = [rec for rec in evidence['runs'] if rec['rank'] == r]
            orders = {tuple((x['phase'], x['mb']) for x in rec['parents']) for rec in runs}
            require(len(runs) == 12 and len(orders) == 1 and r not in result['ranks'], 'incomplete pilot/order')
            order, = orders
            require(len(order) == len(set(order)) == 8 and set(order) == {
                (p, mb) for p in spec.rounds for mb in range(case.microbatches)}, 'incomplete parent chain')
            record = result['ranks'][r] = dict(roles=roles, observed=marker_summary(runs), order=order,
                missing_peer=peer, diagnostic_ordinal=summary['samples'][0]['step'],
                lane_verdict=next(iter(summary['forward_overlap'].values()))['verdict'],
                parent_union={p: [x['active_ms'] for x in summary['samples'][0]['parents'] if x['phase'] == p]
                              for p in spec.rounds}, candidates=[], scenarios=[])
            spacing = evidence['spacing_ms'][str(r)]
            record['spacing_ms'] = spacing
            record['ledger_sha256'] = evidence['ledger_sha256'][str(r)]
            for boundary, distribution, total in candidates():
                incs = {}; floors = {}
                for p, mb in order:
                    weights = spacing[f'{p}/{mb}'] if distribution == 'profile' else None
                    placement = Placement(boundary, distribution, sum(weights) if weights is not None else total)
                    incs[p, mb] = placement.increments(spec.invocations, p, weights)
                    floors[p, mb] = replay_floor(spec, p, r, prices[p][r], incs[p, mb])
                matches = compatible_runs(floors, runs)
                candidate = len(record['candidates'])
                record['candidates'].append(dict(boundary=boundary, distribution=distribution, total_ms=total,
                    floor_ms={f'{p}/{mb}': v for (p, mb), v in floors.items()}, compatible_slots=matches,
                    survives=len(matches) == len(runs)))
                for late, lanes, partial, drain in product((0., 12.), (ForwardLanes.ORDERED, ForwardLanes.READY),
                                                           (False, True), (False, True)):
                    arrivals = {r: 0., peer: late}; holds = PeerHolds(partial, drain)
                    scenario = dict(id=index, candidate=candidate, peer_arrival_ms=late, lanes=lanes.value,
                                    holds=asdict(holds), parents=[])
                    record['scenarios'].append(scenario)
                    for p, mb in order:
                        ends, rows, device = schedule_parent(spec, p, mb, prices[p], arrivals,
                            {r: incs[p, mb], peer: {}},
                            n=spec.invocations, lanes=lanes, holds=holds, backend=backend)
                        scenario['parents'].append(dict(phase=p, mb=mb, arrival=arrivals, end=ends, pair_max=max(ends.values()),
                                                        device_union_ms=device))
                        for row in rows:
                            writer.writerow((index, r, p, mb, round(arrivals[row[0]], 9), *row[:3],
                                             *(round(v, 9) for v in row[3:])))
                        arrivals = ends
                    scenario.update(end=ends, pair_max=max(ends.values()))
                    index += 1
    require(set(result['ranks']) == {0, 3}, 'incomplete pilot inventory')
    result['missing_ordinals'] = coverage(case, {r: {x['diagnostic_ordinal']} for r, x in result['ranks'].items()},
        {r: {x['step'] for run in evidence['runs'] if run['rank'] == r for x in run['parents']} for r in result['ranks']})
    (output / 'study.json').write_text(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diag', type=Path, required=True)
    parser.add_argument('--reports', type=Path, nargs=2, required=True)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--markers', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='fresh output directory')
    a = parser.parse_args()
    study(a.diag, a.reports, a.markers, a.pilot, a.output)
