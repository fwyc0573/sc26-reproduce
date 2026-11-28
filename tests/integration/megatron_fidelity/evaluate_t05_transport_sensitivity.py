"""Ticket 05 spending screen only. Run the PP4 scheduler without opening a formal price slot."""

import argparse
from dataclasses import replace
from decimal import Decimal
from itertools import product
import json
import math
from pathlib import Path
import tempfile

from context_readiness import ReadinessBudget, cell_key, protocol, readiness_roles, transport_statistics
from cp_p2p_protocol import (
    A,
    B,
    C,
    D,
    CASE,
    PAIRS,
    SIZE,
    SPREAD_NS,
    interval,
    require,
    schedule,
    service_interval,
    simultaneous,
)
from simulate_trace_step import _run_scheduler, nccl_comm
from src.core.context_attention import ForwardLanes, matched_posts
from target_dense_timing_matrix import TASK, sha256, write_json
from target_timing_cases import get_case
import t05_spending_evidence as evidence


class MissingBound(ValueError):
    pass


def needed(ok, what):
    if not ok:
        raise MissingBound('missing measured bound: ' + what)


def finite(v):
    return type(v) in (float, int) and math.isfinite(v)


def bounds(v, name, *, signed=False):
    needed(
        isinstance(v, list)
        and len(v) == 2
        and all(map(finite, v))
        and v[0] <= v[1]
        and (signed or v[0] >= 0),
        name,
    )
    return v


def reopen_analysis(index_dir, ref, report):
    """A JSON export alone is not a hardware observation. Reopen its registered originals."""
    from analyze_cp_p2p_benchmark import analyze

    needed(
        isinstance(ref, dict) and all(ref.get(k) for k in ('path', 'plan_sha256', 'inventory_sha256')),
        'independent acquisition reference',
    )
    directory = index_dir / ref['path']
    needed(
        ref['inventory_sha256'] == report.get('inventory_sha256') == sha256(directory / 'inventory.json')
        and ref['plan_sha256'] == report.get('registration'),
        'registered hardware acquisition',
    )
    rebuilt = analyze(directory, ref['plan_sha256'])
    needed(json.loads(json.dumps(rebuilt)) == report, 'analysis reproduced from original profiles')


def check_acquisition(report):
    """An H800 price cannot come from the smaller CPU fixture or a cherry-picked wave."""
    from analyze_cp_p2p_benchmark import wave_outcome

    needed(
        report.get('format') == 't05-p2p-analysis-v1'
        and len(report.get('registration', '')) == 64
        and len(report.get('inventory_sha256', '')) == 64,
        'frozen hardware analysis',
    )
    actual = report.get('waves', [])
    expected = list(schedule())
    needed(len(actual) == len(expected), 'full preregistered hardware schedule')
    directed = []
    grouped = []
    for spec, w in zip(expected, actual):
        needed(all(w.get(k) == v for k, v in spec.items()), 'registered wave identity')
        needed(w.get('incomplete') is False, 'complete trace slots including warmups')
        if spec['trial'] < 0:
            continue
        ranks = {r for pair in spec['groups'] for r in pair}

        def endpoints(field):
            items = {int(k): v for k, v in w[field].items()}
            needed(items.keys() == ranks, 'scheduled endpoints')
            return items

        outcome = wave_outcome(spec, endpoints('endpoints'), endpoints('minimal'))
        needed(
            'rows' in outcome and 'rejected' not in w and w.get('rows') == outcome['rows'],
            'admitted interval evidence for every retained wave',
        )
        (directed if spec['stratum'] in (A, B) else grouped).extend(outcome['rows'])
    needed(
        report['directed']['trials'] == directed and report['grouped'] == grouped,
        'unmodified analysis trial export',
    )


def transport(report):
    wire = protocol(get_case(CASE))
    results = {}
    needed(
        report.get('case') == CASE and report.get('complete') is True, 'complete matched A/B/C/D acquisition'
    )
    if report.get('domain') == 'H800_SXM':
        check_acquisition(report)
    for direct, control in ((A, C), (B, D)):
        stats = transport_statistics(wire, report['directed'], stratum=direct)
        by_src = {k[1]: v for k, v in stats.items()}
        residual = {r: [] for r in range(8)}
        checks = []
        waves = {}
        for row in report['grouped']:
            require(
                row['stratum'] in (C, D)
                and row['grouped_completion'] is True
                and row['bytes'] == SIZE
                and row['primitive'] == 'batch_isend_irecv'
                and row['clock'] == 'common_aligned_ns'
                and row['start'] == 'effective_posts'
                and row['end'] == 'usable_release',
                'wrong grouped release control',
            )
            if row['stratum'] != control:
                continue
            waves.setdefault(row['wave_id'], []).append(row)
        for wave in waves.values():
            if control == D:
                simultaneous(wave, D)
            else:
                require(
                    len(wave) == 2
                    and wave[0]['group'] == wave[1]['group']
                    and tuple(wave[0]['group']) in PAIRS
                    and {r['dst'] for r in wave} == set(wave[0]['group']),
                    'incomplete isolated grouped wave',
                )
            for r in wave:
                members = r['group']
                dst = r['dst']
                require(sorted([dst, r['src']]) == members, 'wrong grouped endpoints')
                post = r['post_bounds_ns']
                group = service_interval(post, r['release_bounds_ns'])

                # Translate both measured post intervals to a common later-post origin. For a native
                # batch the two directions share its two effective posts; retain signed skew by rank.
                def skew(p):
                    return [p[1][0] - p[0][1], p[1][1] - p[0][0]]

                lo, hi = skew(post)
                predictions = []
                for src in members:
                    samples = []
                    for t in by_src[src]['trials']:
                        a, b = skew(t['raw']['post_bounds_ns'])
                        if max(lo, a) <= min(hi, b) and max(hi - a, b - lo) <= SPREAD_NS:
                            samples.append((t['lower_ns'], t['upper_ns']))
                    needed(samples, f'{control} wave {r["wave_id"]} matched post skew for {src}')
                    predictions.append([min(s[0] for s in samples), max(s[1] for s in samples)])
                predicted = list(map(max, zip(*predictions)))
                observed = [group['lower_ns'], group['upper_ns']]
                # Retain the *signed* difference even if the intervals intersect; consistency does not prove zero.
                clean = interval(r['minimal_service_ns'], 'minimal grouped service')
                low = min(observed[0], clean[0])
                high = max(observed[1], clean[1])
                residual[dst].append([(low - predicted[1]) / 1e6, (high - predicted[0]) / 1e6])
                checks.append(
                    dict(
                        wave_id=r['wave_id'],
                        rank=dst,
                        post_skew_ns=[lo, hi],
                        observed_ns=observed,
                        predicted_max_ns=predicted,
                        consistent=max(observed[0], predicted[0]) <= min(observed[1], predicted[1]),
                        clean_envelope_ns=clean,
                        comparison_resolved=r['minimal_comparison_resolved'],
                        residual_ms=residual[dst][-1],
                    )
                )
        needed(all(residual.values()), 'group release for every endpoint in ' + control)
        prices = {point: {} for point in ('lower', 'median', 'upper')}
        for key, v in stats.items():
            clean = [
                interval(t['raw']['minimal_service_ns'], 'minimal directed service') for t in v['trials']
            ]
            prices['lower'][key] = min(v['lower_ms'], min(a for a, _ in clean) / 1e6)
            prices['median'][key] = v['median_ms']
            prices['upper'][key] = max(v['upper_ms'], max(b for _, b in clean) / 1e6)
        results[direct] = dict(
            prices=prices,
            checks=checks,
            residual={r: [min(a for a, _ in x), max(b for _, b in x)] for r, x in residual.items()},
            statistics=stats,
        )
    return results


def alternatives(data):
    needed(
        data.get('case') == CASE and data.get('purpose') == 't05-independent-bounds',
        'deterministic case alternatives',
    )
    roles = {
        cell_key(r // 2, r % 2, p, k)
        for r in range(8)
        for p in ('forward', 'backward')
        for k in readiness_roles(p, 2)
    }
    device = {k for k in roles if '/role=issue.' not in k}
    issue = roles - device
    for name, keys in [('device_ms', device), ('issue_ms', issue)]:
        tables = data.get(name)
        needed(isinstance(tables, list) and tables, name)
        for table in tables:
            needed(
                isinstance(table, dict)
                and table.keys() == keys
                and all(finite(x) and x >= 0 for x in table.values()),
                name + ' all rank/phase/role cells',
            )
    for key in ('post_lag_ms', 'lane_regimes'):
        needed(isinstance(data.get(key), list) and data[key], key)
    for lags in data['post_lag_ms']:
        needed(len(lags) == 8 and all(finite(x) and x >= 0 for x in lags), 'all-rank effective post lags')
    for lane in data['lane_regimes']:
        needed(
            lane.get('policy') in [e.value for e in ForwardLanes]
            and set(lane.get('peer_holds', {})) == {'partial_start', 'drain_return'}
            and all(type(b) is bool for b in lane['peer_holds'].values()),
            'lane arbitration and host/partial holds',
        )
    # A/B are empirical endpoints. Other traffic mixes/skews need an independently assessed residual
    # at group release, not an implicit assertion that their prices interpolate between A and B.
    bounds(data.get('traffic_residual_ms'), 'mixed traffic / post skew', signed=True)
    return product(data['device_ms'], data['issue_ms'], data['post_lag_ms'], data['lane_regimes'])


class ScreenBudget(ReadinessBudget):
    """Counterfactual release at a grouped drain. Directed service itself stays separately visible."""

    def bind_strategy(self, strategy):
        def post(graph, suffix, use, edges):
            if not edges:
                return matched_posts(graph, suffix, use, edges)
            issued = {r: [graph.node('issued_post', r, suffix, [u])] for r, u in use.items()}
            local = {
                r: graph.node('effective_post', r, suffix, posts, self.lag[r]) for r, posts in issued.items()
            }
            _, handles = matched_posts(graph, suffix, local, edges)
            if self.group_delta is not None:
                for r in local:
                    delta = self.group_delta[r]
                    if delta >= 0:
                        gate = graph.node('group_release', r, suffix, handles[r], delta)
                    else:
                        # A negative discrepancy can only be represented by a separate grouped
                        # release model, not by subtracting it from both measured directed prices.
                        cost = max(self.service(e) for e in edges) + delta
                        gate = graph.node('group_release', r, suffix, list(local.values()), max(0.0, cost))
                    graph.nodes[gate]['directed_ids'] = list(handles[r])
                    handles[r] = [gate]
            return issued, handles

        bound = super().bind_strategy(strategy)

        def build(*args, **kwargs):
            return bound.build(*args, post=post, **kwargs)

        return replace(bound, build=build)

    def service(self, edge):
        return super().service(edge) + (self.epsilon if edge.identity in self.probe else 0.0)


def graph_from_capture(directory, scratch, graph_index=None):
    from analyze_target_dense_q6 import prepare_sample, bind_structural_sample
    from probe_target_model_constructors import check_recorded_attention

    release_digest = None
    if graph_index is None:
        # This released default-attention graph is useful for the counterfactual, but its
        # non-CP times cannot qualify a deterministic spending decision.
        case = get_case('dense_te_cp2_s4096_pp4')
        stem = 'target_dense_te_cp2_s4096_pp4_exchanges'
        marker = '20261126cp2s4096pp4inputs'
        business = TASK / f'{stem}_business_{marker}.json'
        verified = json.loads((TASK / f'{stem}_{marker}_verified.json').read_bytes())
        require(
            verified['passed'] and verified['business_sha256'] == sha256(business), 'unreleased PP4 structure'
        )
        rows = json.loads(business.read_bytes())['ranks']
        reports = TASK / f'{stem}_{marker}_plan.structural/samples'
    else:
        case = get_case(CASE)
        index = json.loads(graph_index.read_bytes())
        needed(index.get('case') == CASE and index.get('domain') == 'H800_SXM', 'matched deterministic graph')
        rows = index['ranks']
        reports = directory
    require([row['rank'] for row in rows] == list(range(8)), 'incomplete or duplicate PP4 graph rank')
    lines = {}
    sidecars = {}
    for row in rows:
        rank = row['rank']
        name = f'rank{rank}'
        txt = directory / (name + '.txt')
        if graph_index is None and not txt.exists():
            txt = directory / ('structural_' + name + '.txt')
        report = reports / (name + '.json')
        require(
            sha256(txt) == row['trace_sha256'] and sha256(report) == row['report_sha256'],
            'foreign PP4 graph rank',
        )
        check_recorded_attention(case, json.loads(report.read_bytes()))
        lines[rank] = txt.read_text().splitlines()
        sidecars[rank] = report
    if graph_index is not None and 'release' in index:
        release_digest = evidence.deterministic_capture(
            graph_index.parent, index['release'], case, rows, sidecars
        )
    traces, sched = prepare_sample(lines, scratch, case)
    spec = bind_structural_sample(
        case, lines, sidecars, traces, 0, case.steps - 1, {'basis': 'Ticket 05 external cells only'}
    )
    path = scratch / 'structure.json'
    write_json(path, spec, exclusive=True)

    def run(budget):
        return _run_scheduler(
            traces,
            sched,
            world_size=8,
            local_size=8,
            pp_size=4,
            tp_size=1,
            exp_size=1,
            microbatches=4,
            case=case,
            context_sample=path,
            price_domain=budget.domain,
            prices=lambda *_a, **_kw: budget,
        )

    run.graph_case = case.name if graph_index is None or release_digest else 'structural-only:' + case.name
    run.capture_release_sha256 = release_digest
    run.rank_hashes = rows
    return run


def boundary(result, edge):
    att = result['attention']
    dst = edge['endpoints'][1]['rank']
    nodes = {n['id']: n for n in att['nodes']}
    local = [
        n
        for n in nodes.values()
        if n['rank'] == dst
        and any(
            edge['id'] == k or edge['id'] in nodes.get(k, {}).get('directed_ids', [])
            for k in n.get('required_releases', [])
        )
    ]
    ep = edge['endpoints'][1]
    parent = next(p for p in att['parents'] if p['cmd_uid'] == ep['parent_uid'] and p['rank'] == dst)
    phase = parent['phase']
    inv, rnd = ep['launch']['invocation'], int(ep['launch']['round'])

    def role_nodes(role, block):
        return [
            n
            for n in local
            if n.get('parent_uid') == ep['parent_uid']
            and n.get('phase') == phase
            and n.get('budget_role') == role
            and f'/inv{inv}/block{block}/' in n['id']
        ]

    block = rnd + 1 if phase == 'forward' else rnd
    role = f'partial.{block}' if phase == 'forward' else f'correction.{block}'
    (consumer,) = role_nodes(role, block)
    held = role_nodes('partial.0', 0) if phase == 'forward' else []
    name = 'send_' + parent['phase']
    batch = parent['microbatch']
    pp = next(
        (x for x in result['ranks'][dst]['communication'] if x['name'] == name and x['batch_id'] == batch),
        None,
    )
    return dict(
        id=edge['id'],
        src=edge['endpoints'][0]['rank'],
        dst=dst,
        later_post_ms=edge['ready_ms'],
        release_ms=edge['finish_ms'],
        posts_ms=[nodes[k]['finish_ms'] for k in edge['predecessors']],
        consumer_id=consumer['id'],
        policy_held_local=[
            dict(id=n['id'], start_ms=n['ready_ms'], exposed_wait_ms=n['exposed_wait_ms']) for n in held
        ],
        group_release_ms=consumer['release_ms'],
        consumer_readiness_ms=consumer['local_readiness_ms'],
        first_use_ms=consumer['ready_ms'],
        exposed_wait_ms=consumer['exposed_wait_ms'],
        pp_successor=None
        if pp is None
        else dict(rank=dst, name=name, batch=batch, start_ms=pp['join_time'], finish_ms=pp['finish_time']),
    )


def spending_width(extrema, missing, domain, graph_case):
    missing = list(missing)
    width = None
    within = False
    if not missing:
        lo, hi = Decimal(str(min(extrema))), Decimal(str(max(extrema)))
        within = hi - lo <= lo * Decimal('0.05')
        width = float((hi - lo) / lo)
    if domain == 'H800_SXM' and graph_case != CASE:
        missing.append('deterministic non-CP step timing: no independently released deterministic graph')
    verdict = 'unknown' if missing else 'within' if within else 'exceeds'
    return dict(
        missing_bounds=sorted(set(missing)),
        min_step_ms=None if width is None else min(extrema),
        max_step_ms=None if width is None else max(extrema),
        width=None if missing else width,
        conditional_width=width,
        threshold=0.05,
        width_verdict=verdict,
    )


class ScreenInputs:
    """Freeze only the values verified at load time, including for direct scheduler callers."""

    def __init__(self, directory, index, domain):
        approval = evidence.approved_axes(directory, index) if domain == 'H800_SXM' else None
        # The other Ticket 05 slices own these measurements. They supply a hashed, same-case
        # artifact per axis, never a free-floating CLI price or an implicit zero.
        data = dict(case=CASE, purpose='t05-independent-bounds', domain=domain)
        inputs = {}
        for axis in evidence.AXES:
            ref = index.get(axis)
            path = evidence.bound_path(directory, ref, axis)
            raw = json.loads(path.read_bytes())
            needed(
                isinstance(raw, dict)
                and raw.get('case') == CASE
                and raw.get('domain') == data['domain']
                and raw.get('purpose') == 't05-independent-bounds'
                and raw.get('axis') == axis
                and raw.get('measured') is True,
                axis + ' measurement identity',
            )
            if approval:
                root, axes = approval
                data[axis] = evidence.axis_values(root, axes[axis], axis, raw, path)
            else:  # Synthetic CPU contract only.
                sources = raw.get('evidence')
                needed(isinstance(sources, list) and sources, axis + ' evidence')
                for source in sources:
                    evidence.bound_path(path.parent, source, axis + ' evidence')
                data[axis] = raw.get('values')
            inputs[axis] = ref['sha256']
        self.approval_sha256 = index['bounds_approval']['sha256'] if approval else None
        self.inputs = inputs
        self._values = json.dumps(data, allow_nan=False)

    def values(self):
        return json.loads(self._values)


def evaluate(report, data, run, *, critical=True):
    if report.get('domain') == 'H800_SXM':
        needed(
            isinstance(data, ScreenInputs) and data.approval_sha256 in evidence.BOUNDS_APPROVALS,
            'independently reviewed hardware bounds',
        )
    if isinstance(data, ScreenInputs):
        data = data.values()
    options = list(alternatives(data))
    links = transport(report)
    require(
        data['domain'] == report['domain'] and report['domain'] in ('cpu-contract', 'H800_SXM'),
        'mixed evidence domains',
    )
    keys = links[A]['prices']['median']
    base = {k: nccl_comm.get_comm_op_exc_time(list(k[0]), SIZE, 'send_recv') for k in keys}
    require(all(math.isclose(v, 0.39) for v in base.values()), 'unexpected analytical 32 MiB baseline')
    scenarios = []
    extrema = []
    checks = {}
    baseline = None
    analytical_steps = {}

    def execute(idx, model, point, prices, delta, *, envelope=None):
        device, issue, lag, lane = options[idx]
        cells = device | issue
        if envelope:
            lane = dict(lane, policy=ForwardLanes.INDEPENDENT.value)
            # A ready-stream resource can switch order inside a continuous price interval. Relax
            # it below; above, bound queueing at EACH forward kernel by all competing service in
            # this parent. Pending, unready kernels cannot stall a work-conserving ready stream.
            if envelope == 'upper':
                cells = cells.copy()
                for r in range(8):
                    ks = [
                        cell_key(r // 2, r % 2, 'forward', k)
                        for k in ('partial.0', 'partial.1', 'correction.0', 'correction.1')
                    ]
                    cap = 8 * sum(cells[k] for k in ks)
                    for k in ks:
                        cells[k] += cap
        b = ScreenBudget(cells, {}, lane, prices, data['domain'])
        b.lag = lag
        b.group_delta = delta
        b.probe = set()
        b.epsilon = 0.02  # two ticks of the outer PP scheduler (0.01 ms)
        sim = run(b)
        edges = sim['attention']['transfers']
        step = sim['distributed_step_ms']
        require(len(edges) == 768 and sim['attention']['no_pending_work'] and step > 0, 'incomplete PP4 step')
        item = dict(
            alternative=idx,
            model=model,
            point=point,
            group_delta_ms=delta,
            arbitration_envelope=envelope,
            step_ms=step,
            finishing_ranks=[
                r['rank'] for r in sim['ranks'] if r['finish_ms'] == max(t['finish_ms'] for t in sim['ranks'])
            ],
            representative=boundary(sim, edges[0]),
            matched_analytical_delta_ms=step - analytical_steps.get(idx, step),
            delta_from_baseline_ms=step - (baseline if baseline is not None else step),
        )
        if critical and point == 'median' and idx == 0:
            # Search by perturbing the actual whole graph. A long local wait need not be critical.
            candidates = [e['id'] for e in edges]

            def moves(ids):
                b.probe = set(ids)
                return run(b)['distributed_step_ms'] - step

            all_change = moves(candidates)
            if all_change > b.epsilon / 2:
                while len(candidates) > 1:
                    n = len(candidates) // 2
                    left, right = candidates[:n], candidates[n:]
                    if moves(left) > b.epsilon / 2:
                        candidates = left
                    elif moves(right) > b.epsilon / 2:
                        candidates = right
                    else:
                        break
                effect = moves(candidates)
                item['critical_probe'] = dict(
                    edge_ids=candidates, perturbation_ms=b.epsilon, step_change_ms=effect
                )
                item['critical_edge'] = (
                    boundary(sim, next(e for e in edges if e['id'] == candidates[0]))
                    if len(candidates) == 1
                    else None
                )
            else:
                item['critical_probe'] = dict(
                    all_edges=True, perturbation_ms=b.epsilon, step_change_ms=all_change
                )
                item['critical_edge'] = None
        scenarios.append(item)
        return step

    baseline = execute(0, 'analytical send_recv', 'median', base, None)
    analytical_steps[0] = baseline
    missing = []

    def extreme(idx, regime, prices, residual, j):
        point = ('lower', 'upper')[j]
        limit = (min, max)[j]
        if min(prices.values()) <= 0:
            missing.append(f'{regime} positive minimally instrumented service lower bound')
            return
        arb = point if options[idx][3]['policy'] == ForwardLanes.READY.value else None
        # Either the pure directed model or the observed grouped model can apply. Add
        # the independent traffic bound once, to their union, at this release.
        delta = {r: limit(0.0, residual[r][j]) + limit(0.0, data['traffic_residual_ms'][j]) for r in range(8)}
        extrema.append(execute(idx, regime, point, prices, delta, envelope=arb))

    for idx in range(len(options)):
        if idx:
            analytical_steps[idx] = execute(idx, 'analytical send_recv', 'median', base, None)
        for regime, v in links.items():
            if any(not c['comparison_resolved'] for c in v['checks']) or any(
                not t['raw']['minimal_comparison_resolved']
                for d in v['statistics'].values()
                for t in d['trials']
            ):
                missing.append(f'{regime} minimally instrumented concurrency comparison')
            if any(row['clean_envelope_ns'][0] <= 0 for row in v['checks']):
                missing.append(f'{regime} positive minimally instrumented grouped release lower bound')
            checks[regime] = v['checks']
            execute(idx, regime, 'median', v['prices']['median'], None)
            for j, point in enumerate(('lower', 'upper')):
                extreme(idx, regime, v['prices'][point], v['residual'], j)
        # Real traffic can change strata during a step. The fastest (or slowest)
        # direction need not come from the same stratum at every rank or drain.
        for j, point in enumerate(('lower', 'upper')):
            limit = (min, max)[j]
            prices = {k: limit(v['prices'][point][k] for v in links.values()) for k in keys}
            residual = {
                r: [
                    min(v['residual'][r][0] for v in links.values()),
                    max(v['residual'][r][1] for v in links.values()),
                ]
                for r in range(8)
            }
            extreme(idx, 'strata envelope', prices, residual, j)
    graph_case = getattr(run, 'graph_case', None)
    if data['domain'] == 'H800_SXM' and graph_case == CASE:
        needed(
            getattr(run, 'capture_release_sha256', None) in evidence.CAPTURE_RELEASES,
            'deterministic capture release',
        )
    return dict(
        case=CASE,
        graph_case=graph_case,
        domain=data['domain'],
        baseline_ms=baseline,
        analytical_service_ms=0.39,
        directed_service={
            regime: [
                dict(
                    members=key[0],
                    src=key[1],
                    dst=key[2],
                    bytes=key[3],
                    primitive=key[4],
                    samples=len(stat['trials']),
                    min_ms=stat['min_ms'],
                    median_ms=stat['median_ms'],
                    max_ms=stat['max_ms'],
                    profile_bounds_ms=[stat['lower_ms'], stat['upper_ms']],
                    spending_bounds_ms=[v['prices']['lower'][key], v['prices']['upper'][key]],
                )
                for key, stat in v['statistics'].items()
            ]
            for regime, v in links.items()
        },
        scenarios=scenarios,
        group_checks=checks,
        alternatives=[dict(device_ms=d, issue_ms=i, post_lag_ms=p, lane_regime=l) for d, i, p, l in options],
        traffic_residual_ms=data['traffic_residual_ms'],
        **spending_width(extrema, missing, data['domain'], graph_case),
        scope='transport sensitivity on a fixed graph; no native acceptance or store authorization',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--bounds', type=Path, required=True)
    parser.add_argument('--traces', type=Path, required=True)
    parser.add_argument(
        '--graph-index',
        type=Path,
        help='rank index; hardware qualification also needs an independently approved capture release',
    )
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    try:
        index = json.loads(a.bounds.read_bytes())
        report = json.loads(a.analysis.read_bytes())
        needed(index.get('analysis_sha256') == sha256(a.analysis), 'analysis content binding')
        if report.get('domain') == 'H800_SXM':
            reopen_analysis(a.bounds.parent, index.get('acquisition'), report)
        data = ScreenInputs(a.bounds.parent, index, report['domain'])
        if a.graph_index:
            needed(index.get('graph_sha256') == sha256(a.graph_index), 'deterministic graph content binding')
        with tempfile.TemporaryDirectory() as tmp:
            run = graph_from_capture(a.traces, Path(tmp), a.graph_index)
            result = evaluate(report, data, run)
            result['capture_release_sha256'] = run.capture_release_sha256
            result['bounds_approval_sha256'] = data.approval_sha256
            result['graph_rank_sha256'] = [
                {k: r[k] for k in ('rank', 'trace_sha256', 'report_sha256')} for r in run.rank_hashes
            ]
        result.update(inputs=data.inputs, analysis_sha256=index['analysis_sha256'])
    except (ValueError, KeyError, FileNotFoundError) as exc:
        result = dict(case=CASE, width=None, width_verdict='unknown', missing_bounds=[str(exc)])
    write_json(a.output, result, exclusive=True)
    return 2 if result['width'] is None else 0


if __name__ == '__main__':
    raise SystemExit(main())
