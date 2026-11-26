"""Reduce study_cp2_placement outputs only at identical source/side/CMD/invocation/block coordinates."""
import argparse
from collections import defaultdict
import csv
import gzip
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from cp2_placement_graph import FIELDS
from cp2_placement_inputs import require


METRICS = FIELDS[3:]


def bounds(array, group, table):
    if group not in table:
        table[group] = [array.copy(), array.copy()]
    else:
        lo, hi = table[group]
        np.minimum(lo, array, out=lo)
        np.maximum(hi, array, out=hi)


def step_span(rows, rank, peer):
    def extrema(values):
        a, lo = min(values); b, hi = max(values)
        return dict(min_ms=a, max_ms=b, width_ms=b-a, relative_to_min=(b-a)/a, min_id=lo, max_id=hi)
    return {side: extrema([(s['pair_max'] if key is None else s['end'][key], s['id']) for s in rows])
            for side, key in [('local', rank), ('controller', peer), ('pair', None)]}


def summarize(directory):
    study = json.loads((directory / 'study.json').read_bytes())
    ranks = study['ranks']
    scenarios = {s['id']: (r, t, s) for r, t in ranks.items() for s in t['scenarios']}
    envelopes = {}; summary = {}; coordinates = {}; row_count = 0
    with gzip.open(directory / 'boundaries.csv.gz', 'rt', newline='') as stream:
        reader = csv.reader(stream)
        require(tuple(next(reader)) == ('scenario', 'source_rank', 'phase', 'mb', 'arrival', *FIELDS), 'wrong columns')
        seen = set()
        for scenario, raw in groupby(reader, key=lambda row: int(row[0])):
            r, t, s = scenarios[scenario]; candidate = t['candidates'][s['candidate']]
            require(scenario not in seen, 'repeated scenario'); seen.add(scenario)
            arrivals = {(p['phase'], str(p['mb'])): min(p['arrival'].values()) for p in s['parents']}
            coordinates.setdefault(r, [(p, str(mb), str(side), str(i), str(b)) for p, mb in t['order']
                for i in range(16) for b in range(1 if p == 'forward' else 2)
                for side in sorted([int(r), t['missing_peer']])])
            values = []; origins = []; pair_origins = []
            for coord, row in zip(coordinates[r], raw, strict=True):
                _, source, p, mb, arrival, side, i, b, *times = row
                require(source == r and coord == (p, mb, side, i, b), 'foreign boundary coordinate')
                values.append(times); origins.append(float(arrival)); pair_origins.append(arrivals[p, mb])
            row_count += len(values)
            # Times within a parent, except the wait length which is already a duration.
            # Pair completion is relative to the earlier participant's arrival in this CMD.
            times = np.array(values, dtype=float); origins = np.array(origins)
            times -= origins[:, None]
            times[:, METRICS.index('exposed_wait')] += origins
            times[:, METRICS.index('pair_parent_max')] += origins - pair_origins
            groups = ['all']
            if candidate['survives']:
                groups.append('screened')
                if candidate['distribution'] == 'profile':
                    groups.append('profile')
            for g in groups:
                bounds(times, (r, g), envelopes)
        require(seen == scenarios.keys(), 'missing scenario')
    with gzip.open(directory / 'spreads.csv.gz', 'xt', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('source', 'cohort', 'phase', 'mb', 'rank', 'inv', 'block', 'metric', 'min_ms', 'max_ms', 'spread_ms'))
        for (r, cohort), (lo, hi) in envelopes.items():
            t = ranks[r]; peer = str(t['missing_peer']); candidates = t['candidates']
            def select(s):
                c = candidates[s['candidate']]
                return cohort == 'all' or (c['survives'] and (cohort != 'profile' or c['distribution'] == 'profile'))
            selected = [s for s in t['scenarios'] if select(s)]
            cell = summary.setdefault(r, {})[cohort] = dict(scenarios=len(selected),
                placements=len({s['candidate'] for s in selected}), step=step_span(selected, r, peer), largest_width={})
            widths = np.maximum(0., hi - lo)
            for coord, a, b, w in zip(coordinates[r], lo, hi, widths, strict=True):
                for j, m in enumerate(METRICS):
                    writer.writerow((r, cohort, *coord, m, round(a[j], 9), round(b[j], 9), round(w[j], 9)))
            for side in [r, peer]:
                for phase in ('forward', 'backward'):
                    mask = [c[0] == phase and c[2] == side for c in coordinates[r]]
                    cell['largest_width'][side + '/' + phase] = dict(zip(METRICS, widths[mask].max(axis=0), strict=True))
            cell['device_union_ms_per_phase'] = {phase: [fn(
                sum(p['device_union_ms'][r] for p in s['parents'] if p['phase'] == phase) for s in selected)
                for fn in (min, max)] for phase in ('forward', 'backward')}
            # Isolate placement: same amount in every parent, same peer arrival, lane, holds.
            # Isolate release: same placement and lane, vary only arrival or the two holds.
            by_placement = defaultdict(list); by_policy = defaultdict(list); by_arrival = defaultdict(list)
            for s in selected:
                c = candidates[s['candidate']]
                by_placement[c['total_ms'], s['peer_arrival_ms'], s['lanes'], tuple(s['holds'].values())].append(s)
                by_policy[s['candidate'], s['peer_arrival_ms']].append(s)
                by_arrival[s['candidate'], s['lanes'], tuple(s['holds'].values())].append(s)
            for name, groups in [('placement_only', by_placement), ('policy_only', by_policy), ('arrival_only', by_arrival)]:
                spans = [step_span(v, r, peer) for v in groups.values()]
                cell[name] = {k: max((v[k] for v in spans), key=lambda x: x['width_ms']) for k in ('local', 'controller', 'pair')}
    result = dict(rows=row_count, ranks=summary)
    with (directory / 'spreads.json').open('x') as out:
        json.dump(result, out, allow_nan=False, indent=2); out.write('\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    summarize(parser.parse_args().directory)
