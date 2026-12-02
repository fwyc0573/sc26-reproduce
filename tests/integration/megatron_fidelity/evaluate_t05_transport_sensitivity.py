"""Ticket 05 spending screen only. Run the PP4 scheduler without opening a formal price slot."""

import argparse
from collections import defaultdict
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
    ClockMap,
    SIMULTANEITY_REJECTIONS,
    WARM_EXCUSABLE_REJECTIONS,
    capture_policy,
    matched_skew_policy,
    matched_skew_cells,
    matched_skew_cell,
    matched_group_wave,
    joint_prediction,
    signed_skew,
    MIN_SIMULTANEOUS_PER_CELL,
    PAIRS,
    SIZE,
    SPREAD_NS,
    interval,
    profile_poll_errors,
    verify_tokens,
    require,
    schedule,
    service_interval,
)
from simulate_trace_step import _run_scheduler, nccl_comm
from src.core.context_attention import ForwardLanes, matched_posts
from target_dense_timing_matrix import TASK, sha256, write_json
from target_timing_cases import get_case
import t05_spending_approvals as approvals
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


def exact_json_equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(type(k) is str and exact_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(exact_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return math.isfinite(a) and a == b
    return type(a) in (bool, int, str, type(None)) and a == b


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
    needed(exact_json_equal(json.loads(json.dumps(rebuilt)), report), 'analysis reproduced from original profiles')


def validate_work_identity(ep, rank):
    """Bind the two Work calls to this rank's PG and consuming streams."""
    def physical(obj, key):
        require(isinstance(obj, dict), 'missing Work target')
        value = obj.get(key)
        require(type(value) is int and 0 <= value < 0xffffffff, 'invalid Work ' + key)
        return value

    def target(obj):
        ctx, dev, stream = (physical(obj, k) for k in ('context', 'device', 'stream'))
        require(dev == rank, 'Work target differs from scheduled device')
        return ctx, dev, stream

    def available(v):
        return v is not None and not (type(v) is int and v == 0xffffffff)

    chain = ep.get('completion')
    require(isinstance(chain, dict) and all(isinstance(chain.get(k), dict) for k in ('record', 'wait')),
            'missing Work record or wait')
    rec, wait = chain['record'], chain['wait']
    ready, use = ep['ready'], ep['consumer']
    require(isinstance(ep.get('kernels'), list) and ep['kernels'], 'missing Work kernels')
    pg = target(rec)
    dest = target(wait)
    require(all(target(k) == pg for k in ep['kernels']), 'Work record differs from SendRecv kernel target')
    require(dest == target(use) and pg[:2] == dest[:2] == target(ready)[:2] and
            len({pg[2], dest[2], ready['stream']}) == 3, 'Work wait differs from consuming target')
    event = physical(wait, 'event')
    correlations = [k.get('corr') for k in [ready, *ep['kernels'], use]]
    instances = set()
    for observation, where, op in ((rec, pg, 'EventRecordWithFlags'), (wait, dest, 'StreamWaitEvent')):
        call = observation.get('call')
        require(isinstance(call, dict) and isinstance(call.get('name'), str) and op in call['name'] and
                type(call.get('result')) is int and call['result'] == 0 and
                all(type(call.get(k)) is int for k in ('start', 'end', 'tid')) and 0 < call['start'] <= call['end'], 'missing successful Work ' + op)
        for key, expected in zip(('context', 'device', 'stream', 'event'), (*where, event)):
            if available(call.get(key)):
                require(physical(call, key) == expected, 'contradictory Work API ' + key)
        if available(call.get('instance')):
            instances.add(physical(call, 'instance'))
        correlations.append(call.get('corr'))
    producer, consumer = rec['call'], wait['call']
    require(producer['tid'] == consumer['tid'] and producer['start'] >= max(k['api_end'] for k in ep['kernels'])
            and producer['end'] <= consumer['start'], 'unordered or foreign Work calls')
    require(len(instances) <= 1, 'contradictory Work API recording instance')
    require(all(type(c) is int and c > 0 for c in correlations) and len(set(correlations)) == len(correlations),
            'invalid or reused Work/kernel correlation')


def validate_profile_service(ep, trial, *, stratum):
    if 'rejected' in ep:
        require(isinstance(ep['rejected'], str) and trial < 0 and
                all(clause in WARM_EXCUSABLE_REJECTIONS for clause in ep['rejected'].split('; ')),
                'invalid profile endpoint rejection')
        return
    post = interval(ep['post'], 'effective post')
    release = interval(ep['release'], 'usable release')
    require(post[0] <= release[1], 'release precedes effective post')
    ht = ep['host_timing']
    require(ht['batch_entry_ns'] <= post[1], 'batch entry follows effective post')
    require(post[1] <= ht['eligible'], 'effective post follows profile eligibility')
    witnesses = ep.get('post_upper_witness_ns')
    require(isinstance(witnesses, dict) and witnesses.keys() == {'host', 'device', 'eligible', 'submission_fence'}
            and all(type(t) is int for t in witnesses.values()), 'invalid effective-post witnesses')
    require(type(ht['eligible']) is int and witnesses['eligible'] == ht['eligible'],
            'effective-post witness differs from RAW eligibility')
    require(post[1] == min(witnesses.values()), 'effective post differs from minimum witness')
    require(post[0] <= release[0] <= ht['sync_return_ns'], 'release outside profile post and sync return')
    require(isinstance(ep.get('device'), list), 'missing profile device intervals')
    for span in ep['device']:
        lo, hi = interval(span, 'kernel interior')
        require(ht['batch_entry_ns'] <= lo < hi <= release[0], 'kernel interior outside profile batch and release')
    spans = ep['device']
    directed = stratum in (A, B)
    require(stratum in (A, B, C, D) and len(spans) <= (1 if directed else 2), 'too many kernel interiors for stratum')
    kernels = ep.get('kernels')
    require(isinstance(kernels, list) and 1 <= len(kernels) <= (1 if directed else 2)
            and len(spans) <= len(kernels), 'invalid kernel evidence for profile interiors')
    correlations, targets = set(), set()
    for k in kernels:
        require(isinstance(k, dict) and k.get('kind') == 'kernel' and isinstance(k.get('kernel'), str)
                and k['kernel'].partition('(')[0] == 'ncclDevKernel_SendRecv'
                and type(k.get('corr')) is int and k['corr'] > 0 and k['corr'] not in correlations
                and all(type(k.get(t)) is int and 0 <= k[t] < 0xffffffff for t in ('context', 'device', 'stream'))
                and all(type(k.get(t)) is int for t in ('api_start', 'api_end', 'start_ns', 'end_ns'))
                and k['api_start'] <= k['api_end'] and k['api_start'] <= k['start_ns'] < k['end_ns'],
                'invalid or duplicate SendRecv kernel evidence')
        correlations.add(k['corr'])
        targets.add((k['context'], k['device'], k['stream']))
    require(len(targets) == 1, 'SendRecv kernels on different targets')
    if len(kernels) == 1 and spans:
        require(witnesses['device'] == spans[0][0], 'device witness contradicts kernel interior')
    else:
        # A collapsed interior hides its start from the JSON interval list. Replay
        # the producer's map for every raw kernel, including the collapsed one.
        require(len({(k['start_ns'], k['end_ns']) for k in kernels}) == len(kernels), 'duplicate kernel interval')
        try:
            anchors = [(a, b, b + lo) for a, b, lo, hi in ep['host_anchors'] if b + lo == a + hi]
            require(len(anchors) == len(ep['host_anchors']) == 4, 'invalid kernel clock anchors')
            clock = ClockMap(anchors, ep['raw_resolution_ns'])
            cal = ep['calibration']
            clock.calibrate([cal['cal0'], cal['cal1']], [cal['held']])
            mapped = [[clock.gpu(k['start_ns'])[1], clock.gpu(k['end_ns'])[0]] for k in kernels]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('invalid kernel calibration: ' + str(exc)) from exc
        require(spans == [s for s in mapped if s[0] < s[1]] and witnesses['device'] == max(s[0] for s in mapped),
                'device witness contradicts kernel interior')
    start = interval(ep['gather_start_ns'], 'gather start')
    require(release[0] <= start[1] <= release[1] and start[0] <= release[1] and ht['batch_entry_ns'] <= start[1],
            'gather start outside batch or release bounds')
    errors = list(profile_poll_errors(ht, release, work_upper_ns=start[1]))
    require(not errors, '; '.join(errors))


def check_acquisition(report):
    """An H800 price cannot come from the smaller CPU fixture or a cherry-picked wave."""
    from analyze_cp_p2p_benchmark import (
        completeness, probe_qualification, rank_records, validate_mode_chronology,
        validate_query, validate_rendezvous, wave_incomplete, wave_outcome,
    )

    needed(
        report.get('format') == 't05-p2p-analysis-v1'
        and len(report.get('registration', '')) == 64
        and len(report.get('inventory_sha256', '')) == 64,
        'frozen hardware analysis',
    )
    needed(all(exact_json_equal(report.get(k), v) for k, v in matched_skew_policy().items()),
           'registered matched-skew policy')
    needed(exact_json_equal(report.get('capture_policy'), capture_policy()), 'registered capture policy')
    actual = report.get('waves', [])
    expected = list(schedule())
    needed(len(actual) == len(expected), 'full preregistered hardware schedule')
    directed = []
    grouped = []
    for spec, w in zip(expected, actual):
        needed(not wave_incomplete(w), 'complete trace slots including warmups')
        needed(all(exact_json_equal(w.get(k), v) for k, v in spec.items()), 'registered wave identity')
        ranks = {r for pair in spec['groups'] for r in pair}
        try:
            eps, controls = (rank_records(w[field]) for field in ('endpoints', 'minimal'))
            require(eps.keys() == controls.keys() == ranks, 'scheduled endpoints')
            profiled = {r: ep['host_timing'] for r, ep in eps.items()}
            for mode, active in (('minimal', controls), ('profile', profiled)):
                for row in active.values():
                    validate_query(row, mode, spec['trial'], analyzed=(mode == 'minimal'))
                validate_rendezvous(rank_records(w['rendezvous'][mode]), active,
                                    require_clock_bounds=(mode == 'profile'))
            for r, control in controls.items():
                require('rejected' not in control, 'invalid minimal control rejection')
                reads = spec['stratum'] in (C, D) or r % 2 != spec['orientation']
                verify_tokens(control['token'], spec['wave_id'], (r ^ 1) if reads else r)
            for r, ep in eps.items():
                validate_profile_service(ep, spec['trial'], stratum=spec['stratum'])
                if 'rejected' not in ep or any(k in ep for k in ('completion', 'kernels', 'consumer', 'ready')):
                    validate_work_identity(ep, r)
            outcome = wave_outcome(spec, eps, controls)
            if outcome.get('incomplete'):
                raise ValueError('unexcused wave rejection: ' + outcome['rejected'])
            if 'rejected' in outcome and not any('rejected' in v for v in (*eps.values(), *controls.values())):
                require(spec['stratum'] in (B, D) and outcome['rejected'] in SIMULTANEITY_REJECTIONS,
                        'unexcused wave rejection: ' + outcome['rejected'])
        except (KeyError, ValueError, TypeError) as exc:
            raise MissingBound(f"missing measured bound: wave {w['wave_id']} evidence: {exc}") from exc
        for field in ('rejected', 'rows', 'common_device_ns', 'minimal_comparison'):
            needed((field in w) == (field in outcome) and exact_json_equal(w.get(field), outcome.get(field)),
                   'reproduced scheduled wave outcome')
        if spec['trial'] >= 0 and 'rows' in outcome:
            (directed if spec['stratum'] in (A, B) else grouped).extend(outcome['rows'])
    for mode in ('minimal', 'profile'):
        violations = validate_mode_chronology(actual, mode)
        if violations:
            raise MissingBound('missing measured bound: ' + violations[0][1])
    complete, cells = completeness(actual, MIN_SIMULTANEOUS_PER_CELL)
    qualification = probe_qualification(actual)
    needed(qualification['passed'] is True and exact_json_equal(report.get('probe_qualification'), qualification)
           and report.get('complete') is True, 'reproduced probe qualification and complete acquisition')
    needed(complete is True and exact_json_equal(report.get('simultaneous_cells'), cells)
           and exact_json_equal(report.get('min_simultaneous_per_cell'), MIN_SIMULTANEOUS_PER_CELL)
           and exact_json_equal(report.get('max_post_spread_ns'), SPREAD_NS), 'registered four-pair simultaneity accounting')
    needed(
        exact_json_equal(report['directed']['trials'], directed) and exact_json_equal(report['grouped'], grouped),
        'unmodified analysis trial export',
    )


def skew_diagnostics(report):
    """Compare every attempted C/D wave, even if spending inputs are unavailable."""
    from analyze_cp_p2p_benchmark import assemble

    pools = defaultdict(list)
    for w in report['waves']:
        if w['trial'] < 0 or w['stratum'] not in (A, B):
            continue
        for r in w.get('rows', ()):
            # Match the uncertainty used by transport_statistics, including any larger declared error.
            d, e = r['duration_ns'], r['error_ns']
            bounds = [min(r['lower_ns'], d - e), max(r['upper_ns'], d + e)]
            pools[w['stratum'], tuple(r['group']), r['src']].append((w['wave_id'], signed_skew(r['post_bounds_ns']), bounds))

    waves = []
    for w in report['waves']:
        regime = w['stratum']
        if regime not in (C, D):
            continue
        direct = A if regime == C else B
        cell = matched_skew_cell(w)
        eps = {int(rank): ep for rank, ep in w['endpoints'].items()}
        rows = w.get('rows', [])
        rejected = w.get('rejected')
        if rejected in SIMULTANEITY_REJECTIONS:
            # The acquisition kept the endpoints, but did not publish these as service trials.
            rows = assemble(w, eps, {int(rank): c for rank, c in w['minimal'].items()})
        by_dst = {r['dst']: r for r in rows}
        pairs = []
        for members in w['groups']:
            skew = (signed_skew([eps[r]['post'] for r in members])
                    if all('post' in eps[r] for r in members) else None)
            ids, count, predicted = [[], []], 0, None
            if skew is not None:
                refs = [pools[direct, tuple(members), r] for r in members]
                ids, count, predicted = joint_prediction(skew, refs)
            if rejected:
                predicted = None  # not an admitted sample of this traffic stratum
            directions = [dict(src=src, reference_wave_ids=hits, count=len(hits)) for src, hits in zip(members, ids)]
            reason = rejected
            if reason is None and not count:
                unsupported = [str(d['src']) for d in directions if not d['count']]
                reason = ('no compatible ' + direct + ' reference for source ' + ', '.join(unsupported)
                          if unsupported else 'directions have no common skew witness')
            observations = []
            for dst in members:
                obs = dict(rank=dst, release_bounds_ns=eps[dst].get('release'))
                if dst in by_dst:
                    r = by_dst[dst]
                    service = service_interval(r['post_bounds_ns'], r['release_bounds_ns'])
                    lo, hi = service['lower_ns'], service['upper_ns']
                    clean = interval(r['minimal_service_ns'], 'minimal grouped service')
                    obs.update(observed_ns=[lo, hi], clean_envelope_ns=clean,
                               comparison_resolved=r['minimal_comparison_resolved'])
                    if predicted is not None:
                        obs.update(consistent=max(lo, predicted[0]) <= min(hi, predicted[1]),
                                   residual_ms=[(min(lo, clean[0]) - predicted[1]) / 1e6,
                                                (max(hi, clean[1]) - predicted[0]) / 1e6])
                observations.append(obs)
            pairs.append(dict(pair=members, signed_skew_ns=skew, directions=directions, joint_pair_count=count,
                              predicted_max_ns=predicted, observations=observations, reason=reason))
        reasons = [p['reason'] for p in pairs if p['reason'] is not None]
        waves.append(dict(wave_id=w['wave_id'], trial=w['trial'], cell=cell, pairs=pairs,
                          matched=matched_group_wave(w, pairs), reason='; '.join(dict.fromkeys(reasons)) if reasons else None))
    return dict(matched_skew_waves=waves, matched_skew_cells=matched_skew_cells(waves), **matched_skew_policy())


def transport(report):
    results, _ = _transport(report)
    return results


def _transport(report):
    wire = protocol(get_case(CASE))
    results = {}
    needed(report.get('case') == CASE and report.get('complete') is True, 'complete matched A/B/C/D acquisition')
    if report.get('domain') == 'H800_SXM':
        check_acquisition(report)
    diagnostics = skew_diagnostics(report)
    for direct, control in ((A, C), (B, D)):
        stats = transport_statistics(wire, report['directed'], stratum=direct)
        residual = defaultdict(list)
        checks = []
        waves = [w for w in diagnostics['matched_skew_waves'] if w['cell']['stratum'] == control]
        cells = [c for c in diagnostics['matched_skew_cells'] if c['cell']['stratum'] == control]
        for w in waves:
            if w['trial'] < 0:
                continue
            for p in w['pairs']:
                for obs in p['observations']:
                    checks.append(dict(wave_id=w['wave_id'], post_skew_ns=p['signed_skew_ns'],
                                       predicted_max_ns=p['predicted_max_ns'], **obs))
                    # A supported pair in a partially matched D wave can widen the bound.
                    # It still cannot qualify the whole wave for its cell's coverage floor.
                    if 'residual_ms' in obs:
                        residual[obs['rank']].append(obs['residual_ms'])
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
            checks=checks, matched_skew_waves=waves, matched_skew_cells=cells,
            residual={r: [min(a for a, _ in x), max(b for _, b in x)] for r, x in residual.items()},
            statistics=stats,
        )
    return results, diagnostics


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
        self._traffic_coverage = ()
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
                entry = axes[axis]
                data[axis] = evidence.axis_values(root, entry, axis, raw, path)
                if axis == 'traffic_residual_ms' and 'unmatched_skew_coverage' in entry:
                    producer = evidence.document(root, entry['producer'], 'traffic residual producer')
                    coverage = entry['unmatched_skew_coverage']
                    needed(isinstance(coverage, list) and producer.get('unmatched_skew_coverage') == coverage,
                           'reviewed producer coverage for unmatched skew')
                    ranges = []
                    for c in coverage:
                        needed(isinstance(c, dict) and isinstance(c.get('registration'), str)
                               and len(c['registration']) == 64 and c.get('stratum') in (C, D)
                               and c.get('pair') in [list(p) for p in PAIRS], 'approved traffic residual scope')
                        ranges.append((c['registration'], c['stratum'], tuple(c['pair']),
                                       *interval(c.get('signed_skew_ns'), 'approved skew')))
                    self._traffic_coverage = tuple(ranges)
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


def skew_missing(diagnostics, registration, coverage):
    missing = [f"matched skew below cell floor: {c['cell']} ({c['matched']}/{c['retained']})"
               for c in diagnostics['matched_skew_cells'] if not c['passed']]
    for w in diagnostics['matched_skew_waves']:
        if w['trial'] < 0 or w['matched']:
            continue
        for p in w['pairs']:
            if p['reason'] is None:
                continue
            skew = p['signed_skew_ns']
            if skew is None or not any((reg, regime, pair) == (registration, w['cell']['stratum'], tuple(p['pair']))
                                       and lo <= skew[0] <= skew[1] <= hi for reg, regime, pair, lo, hi in coverage):
                missing.append(f"wave {w['wave_id']} pair {p['pair']}: no approved traffic residual covering skew {skew}")
    return missing


def evaluate(report, data, run, *, critical=True):
    if report.get('domain') == 'H800_SXM':
        needed(
            isinstance(data, ScreenInputs) and isinstance(approvals.BOUNDS_APPROVALS, (frozenset, set))
            and data.approval_sha256 in approvals.BOUNDS_APPROVALS,
            'independently reviewed hardware bounds',
        )
    coverage = data._traffic_coverage if isinstance(data, ScreenInputs) else ()
    if isinstance(data, ScreenInputs):
        data = data.values()
    options = list(alternatives(data))
    links, diagnostics = _transport(report)
    require(
        data['domain'] == report['domain'] and report['domain'] in ('cpu-contract', 'H800_SXM'),
        'mixed evidence domains',
    )
    missing = skew_missing(diagnostics, report.get('registration'), coverage)
    checks = {regime: v['checks'] for regime, v in links.items()}
    for regime, v in links.items():
        if any(not c.get('comparison_resolved') for c in v['checks']) or any(
                not t['raw']['minimal_comparison_resolved'] for d in v['statistics'].values() for t in d['trials']):
            missing.append(f'{regime} minimally instrumented concurrency comparison')
        if any(c.get('clean_envelope_ns', [0])[0] <= 0 for c in v['checks']):
            missing.append(f'{regime} positive minimally instrumented grouped release lower bound')
        if min(v['prices']['lower'].values()) <= 0:
            missing.append(f'{regime} positive minimally instrumented service lower bound')
    keys = links[A]['prices']['median']
    base = {k: nccl_comm.get_comm_op_exc_time(list(k[0]), SIZE, 'send_recv') for k in keys}
    require(all(math.isclose(v, 0.39) for v in base.values()), 'unexpected analytical 32 MiB baseline')
    scenarios = []
    extrema = []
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

    def extreme(idx, regime, prices, residual, j):
        point = ('lower', 'upper')[j]
        limit = (min, max)[j]
        arb = point if options[idx][3]['policy'] == ForwardLanes.READY.value else None
        # Either the pure directed model or the observed grouped model can apply. Add
        # the independent traffic bound once, to their union, at this release.
        delta = {r: limit(0.0, residual[r][j]) + limit(0.0, data['traffic_residual_ms'][j]) for r in range(8)}
        extrema.append(execute(idx, regime, point, prices, delta, envelope=arb))

    for idx in range(len(options)):
        if idx:
            analytical_steps[idx] = execute(idx, 'analytical send_recv', 'median', base, None)
        for regime, v in links.items():
            execute(idx, regime, 'median', v['prices']['median'], None)
            if missing:
                continue
            for j, point in enumerate(('lower', 'upper')):
                extreme(idx, regime, v['prices'][point], v['residual'], j)
        if missing:
            continue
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
            isinstance(approvals.CAPTURE_RELEASES, (frozenset, set))
            and getattr(run, 'capture_release_sha256', None) in approvals.CAPTURE_RELEASES,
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
        **diagnostics,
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
    authenticated_report = None
    try:
        index = json.loads(a.bounds.read_bytes())
        report = json.loads(a.analysis.read_bytes())
        needed(index.get('analysis_sha256') == sha256(a.analysis), 'analysis content binding')
        if report.get('domain') == 'H800_SXM':
            reopen_analysis(a.bounds.parent, index.get('acquisition'), report)
        authenticated_report = report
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
        if authenticated_report is not None and 'waves' in authenticated_report:
            result.update(skew_diagnostics(authenticated_report))
    write_json(a.output, result, exclusive=True)
    return 2 if result['width'] is None else 0


if __name__ == '__main__':
    raise SystemExit(main())
