"""Freeze CP role prices from four independent qualified diagnostic replay SQLite exports."""
import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sqlite3
from statistics import median
import sys
from typing import NamedTuple

from target_timing_cases import ROOT, get_case
sys.path.insert(0, str(ROOT / 'megatron-sim-engine'))
from src.core.context_attention import ATTENTION_STRATEGIES, cell_key, block_role
from analyze_nsys_launches import analyze, step_ordinal
from context_budget_analysis import CausalPairInvocation, require
from context_budget_diagnostic import PROTOCOL, causal_pair, budget_source_paths
from context_budget_protocol import budget_windows, measured_window, timing_protocol
from context_operands import protocol, require_release, seal
from target_dense_timing_matrix import TARGET, PYTHON

FORMAT = 'qualified-cp-role-medians-v2'


def digest(path):
    with Path(path).open('rb') as f:
        return sha256_stream(f)


def sha256_stream(f):
    import hashlib
    return hashlib.file_digest(f, 'sha256').hexdigest()


def source_snapshot(case):
    paths = budget_source_paths(case, TARGET, Path(PYTHON).parents[1] / 'lib/python3.12/site-packages')
    gated = {str(p) for p, policy in paths.items() if policy == 'gating'}
    current = {}
    for path in sorted(paths):
        try:
            current[str(path)] = digest(path)
        except OSError:
            require(str(path) not in gated, f'missing gating source: {path}')
    return gated, current


def source_drift(recorded, current, gated, submitted=()):
    for key in sorted(gated):
        require(key in current and recorded.get(key) == current[key], f'missing or changed gating source: {key}')
    changed = {k for k in recorded.keys() | current.keys() if recorded.get(k) != current.get(k)}
    return dict(refrozen=sorted(changed.intersection(submitted)), unobserved=sorted(changed.difference(submitted)))


def between_rank_sources(inputs):
    differences = {}
    for path in sorted(set().union(*(x['sources'] for x in inputs))):
        hashes = {str(x['rank']): x['sources'].get(path) for x in inputs}
        if len(set(hashes.values())) > 1:
            differences[path] = hashes
    return differences


def replay_identity(report, case, *, report_only=False):
    d = report.get('budget_diagnostic', {})
    require(report.get('case') == case.name and report.get('timing_mode') == 'nvtx' and report.get('passed')
            and report.get('execution_completed') and d.get('protocol') == PROTOCOL,
            'input is not a completed qualified diagnostic replay (native acceptance samples forbidden)')
    require(report_only or (report.get('pilot_steps') is None and case.pilot_steps is None),
            'pilot diagnostics are report-only')
    window = measured_window(case)
    require(report.get('pilot_steps') == case.pilot_steps and report.get('recorded_steps') == case.steps and
            report.get('warmup_steps') == window.start, f'{case.name}: diagnostic recorded_steps/warmup_steps mismatch')
    require('CUDA_DEVICE_MAX_CONNECTIONS' in d, 'missing diagnostic CUDA_DEVICE_MAX_CONNECTIONS observation')
    require(re.fullmatch('[0-9a-f]{32}', d['run']) and all(re.fullmatch('[0-9a-f]{64}', d[k]) for k in
            ('manifest', 'qualification_sha256')), 'missing diagnostic run or operand binding')
    if not report.get('synthetic_fixture', False):
        files = case.evidence(); cert = files['qualification']; owner = files['qualification_submission']
        require(cert.is_file() and owner.is_file(), 'missing released operand qualification')
        raw = cert.read_bytes(); qualified = json.loads(raw)
        require(sha256(raw).hexdigest() == d['qualification_sha256'] and qualified.get('case') == case.name
                and qualified.get('passed') and qualified.get('execution_completed') and qualified.get('pilot_steps') == case.pilot_steps
                and seal(qualified['context_manifest']) == d['manifest'], 'changed operand qualification or manifest')
        require_release(case, json.loads(owner.read_bytes()), d['qualification_sha256'], report['rank'])
    return d


def graph_projection(parent, price):
    """Local simulator dependencies, with the *same observed* external releases for both estimates.

    The device copy sits on the posting stream in replay; the simulator lets partial 0 run
    from its post. This second check isolates how pooling changes the graph's exposed waits.
    It does not predict a peer, subtract communication from a parent, or feed a release into a price.
    """
    phase = parent['phase']; t = price(0, 'before'); readiness = []; spans = [(0., t)]
    def work(start, duration):
        spans.append((start, start + duration))
        return start + duration
    for w in parent['waits']:
        i, block, ready = w['invocation'], w['block'], w['copy_ready_ms']
        if block == 0:
            if i: t = work(t, price(i, 'between'))
            t = work(t, price(i, 'setup'))
        if phase == 'forward':
            readiness.append(t)
            local = work(t, price(i, 'partial.0') + price(i, 'correction.0'))
            remote = work(max(t, ready), price(i, 'partial.1'))
            t = work(max(local, remote), price(i, 'correction.1') + price(i, 'finish'))
        else:
            local = work(t, price(i, block_role('partial', block)))
            readiness.append(local)
            t = work(max(local, ready), price(i, block_role('correction', block)))
    work(t, price(i, 'after'))
    return union_duration(spans), readiness


def union_duration(spans):
    end = total = 0.
    for a, b in sorted(spans):
        total += max(0., b-max(end, a)); end = max(end, b)
    return total


def compare_held(parent, prices):
    """Replay the local readiness graph against held-out *observed* copy releases (no link model).

    CUDA copies precede local partials on the posting stream in this diagnostic. They are external
    releases for the wait comparison only. The compute envelope uses the union, with no copy time.
    """
    phase = parent['phase']; role = prices.__getitem__
    t = role('before'); spans = [(0., t)]
    by_inv = defaultdict(dict)
    for w in parent['waits']:
        by_inv[w['invocation']][w['block']] = w
    waits = []
    def observe(w, local):
        predicted = max(0., w['copy_ready_ms'] - local)
        waits.append(dict(**w, predicted_ms=predicted, error_ms=predicted - w['exposed_ms'],
                          predicted_ready_ms=local, readiness_error_ms=local - w['local_ready_ms']))
    for i, observations in sorted(by_inv.items()):
        setup = role('setup') + (role('between') if i else 0.)
        spans.append((t, t+setup)); t += setup
        if phase == 'forward':
            w = observations[0]; observe(w, t)
            t = max(t, w['copy_ready_ms'])
            # Copy is issued on the original stream before partial 0; drain releases partial 1.
            a, b = (role(block_role('partial', j)) for j in (0, 1))
            c, d = (role(block_role('correction', j)) for j in (0, 1))
            spans.extend([(t, t+a+c), (t, t+b)])
            t += max(a+c, b)
            tail = d + role('finish'); spans.append((t, t+tail)); t += tail
        else:
            for block, w in sorted(observations.items()):
                t = max(t, w['copy_ready_ms'])  # replay copy on the same stream
                partial = role(block_role('partial', block)); spans.append((t, t+partial)); t += partial
                observe(w, t)
                correction = role(block_role('correction', block)); spans.append((t, t+correction)); t += correction
    spans.append((t, t+role('after')))
    compute = union_duration(spans)
    by_occurrence = {(r['invocation'], r['role']): r['active_ms'] for r in parent['roles']}
    full, occurrence_ready = graph_projection(parent, lambda i, role: by_occurrence[i, role])
    pooled, pooled_ready = graph_projection(parent, lambda _, role: prices[role])
    fraction = timing_protocol()['compute_error_limit']
    limit = fraction * parent['active_ms']
    require(limit > 0, 'missing measured parent activity for readiness comparison')
    for w, u, v in zip(waits, occurrence_ready, pooled_ready, strict=True):
        full_wait, pooled_wait = (max(0., w['copy_ready_ms'] - t) for t in (u, v))
        w.update(graph_occurrence_ms=full_wait, graph_pooled_ms=pooled_wait,
                 graph_pooling_error_ms=pooled_wait-full_wait, graph_occurrence_ready_ms=u,
                 graph_pooled_ready_ms=v, graph_readiness_error_ms=v-u)
    return dict(actual_compute_union_ms=parent['active_ms'], predicted_compute_union_ms=compute,
                compute_error_ms=compute-parent['active_ms'], waits=waits, tolerance_ms=limit,
                graph_occurrence_compute_ms=full, graph_pooled_compute_ms=pooled,
                passed=abs(compute-parent['active_ms']) <= limit + 1e-12 and abs(full-pooled) <= fraction*full + 1e-12 and
                       all(max(abs(w['readiness_error_ms']), abs(w['graph_readiness_error_ms'])) <= limit + 1e-12
                           for w in waits))


@dataclass(frozen=True)
class BudgetStrategy:
    capture: object
    classifier: object
    compare: object
    graph: object


# One registration shared by the diagnostic, launch analyzer, pool and simulator role inventory.
STRATEGIES = {'p2p_causal_bf16_cp2': BudgetStrategy(causal_pair, CausalPairInvocation, compare_held,
                                                   ATTENTION_STRATEGIES['p2p'])}


def pool(case, samples):
    training, held = budget_windows(case)
    by_cell = defaultdict(list)
    for s in samples:
        if s['step'] in training:
            stage, position = divmod(s['rank'], case.cp)
            for p in s['parents']:
                for r in p['roles']:
                    by_cell[cell_key(stage, position, p['phase'], r['role'])].append(r)
    cells = {k: dict(active_ms=median(v['active_ms'] for v in rows),
                     gpu_activity_ms=median(v['gpu_activity_ms'] for v in rows), occurrences=len(rows))
             for k, rows in sorted(by_cell.items())}
    comparisons = []
    for s in samples:
        if s['step'] in held:
            stage, position = divmod(s['rank'], case.cp)
            for p in s['parents']:
                prices = {r['role']: cells[cell_key(stage, position, p['phase'], r['role'])]['active_ms'] for r in p['roles']}
                comparisons.append(dict(rank=s['rank'], step=s['step'], phase=p['phase'], mb=p['mb'],
                                        **STRATEGIES[case.context_operands].compare(p, prices)))
    return cells, comparisons


def overlap_summary(case, samples):
    fractions = defaultdict(list)
    for sample in samples:
        stage, position = divmod(sample['rank'], case.cp)
        fractions[f'stage={stage}/position={position}'].extend(
            row['fraction_of_shorter'] for p in sample['parents'] for row in p['forward_overlap'])
    return {key: dict(count=len(rows), min=min(rows), median=median(rows), max=max(rows))
            for key, rows in sorted(fractions.items())}


def readiness_summary(case, comparisons):
    landmarks = defaultdict(list)
    for c in comparisons:
        stage, position = divmod(c['rank'], case.cp)
        for w in c['waits']:
            key = cell_key(stage, position, c['phase'], f"exchange.{w['block']}")
            landmarks[key].append((c['actual_compute_union_ms'], w))
    result = {}
    for key, rows in sorted(landmarks.items()):
        result[key] = {}
        for basis, field in (('observed', 'readiness_error_ms'), ('occurrence_graph', 'graph_readiness_error_ms')):
            fractions = [abs(w[field]) / parent_ms for parent_ms, w in rows]
            by_inv = defaultdict(list)
            for parent_ms, w in rows:
                by_inv[w['invocation']].append((w[field], w[field] / parent_ms))
            result[key][basis] = dict(count=len(rows), max_abs_fraction=max(fractions),
                p95_abs_fraction=sorted(fractions)[math.ceil(.95 * len(fractions)) - 1],  # empirical nearest rank
                signed_by_invocation=[dict(invocation=i, median_ms=median(x for x, _ in values),
                                           median_fraction=median(y for _, y in values)) for i, values in sorted(by_inv.items())])
    return result


def read_profile(case, business, db, gated, current, *, report_only=False):
    """Attribute the same launches for report-only and budget construction; never write inputs."""
    hashes = [digest(business), digest(db)]
    report = json.loads(business.read_bytes())
    if report_only:
        case = case.operand_window(report.get('pilot_steps'))
    d = replay_identity(report, case, report_only=report_only)
    drift = source_drift(d['sources'], current, gated, submitted=current)
    rank = report['rank']; window = measured_window(case)
    require(type(rank) is int and rank in range(case.world), 'invalid diagnostic rank')
    with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)) as conn:
        result = analyze(conn, 'dense_native_sample', warmup_steps=window.start, budget=dict(rank=rank, run=d['run'],
            strategy=STRATEGIES[case.context_operands], degree=case.cp, microbatches=case.microbatches,
            invocations=protocol(case).invocations))
    steps = result['steps']
    require([step_ordinal(s['label']) for s in steps] == list(range(case.steps)), f'{case.name}: incomplete diagnostic step window')
    require(all(a['end_ns'] <= b['start_ns'] for a, b in zip(steps, steps[1:])),
            'overlapping diagnostic step scopes would double count launches')
    require(hashes == [digest(business), digest(db)], 'diagnostic inputs changed during construction')
    return report, hashes, steps[window.start:window.stop], drift


def report_profile(case, business, db):
    report, hashes, steps, drift = read_profile(case, business, db, *source_snapshot(case), report_only=True)
    samples = [s['budget'] for s in steps]
    return dict(kind='diagnostic_report_only', case=case.name, rank=report['rank'], pilot_steps=report.get('pilot_steps'),
                CUDA_DEVICE_MAX_CONNECTIONS=report['budget_diagnostic']['CUDA_DEVICE_MAX_CONNECTIONS'],
                business_sha256=hashes[0], sqlite_sha256=hashes[1], source_drift=drift,
                samples=samples, forward_overlap=overlap_summary(case, samples))


def freeze(case, profiles, output):
    training, held = budget_windows(case)
    gated, current = source_snapshot(case)
    inputs = []; samples = []; runs = set(); ranks = set(); provenance = None; rank_drift = {}
    for business, db in profiles:
        report, hashes, steps, drift = read_profile(case, business, db, gated, current)
        d = report['budget_diagnostic']; rank = report['rank']
        identity = dict(synthetic_fixture=report.get('synthetic_fixture', False),
                        **{k: d[k] for k in ('manifest', 'qualification_sha256')})
        require(provenance in (None, identity), 'different operand qualification or manifest across ranks')
        provenance = identity
        require(rank not in ranks and d['run'] not in runs, 'duplicate rank or diagnostic run')
        ranks.add(rank); runs.add(d['run']); rank_drift[str(rank)] = drift
        ledger = output.with_name(output.name + f'.rank{rank}.launches.jsonl')
        with ledger.open('x') as f:
            for s in steps:
                samples.append(s['budget'])
                for row in s['activities']:
                    print(json.dumps({k: row[k] for k in ('activity','activity_id','correlation_id','launch_tid','stream',
                          'launch_ns','start_ns','end_ns','budget_owner')}), file=f)
        inputs.append(dict(kind=PROTOCOL, rank=rank, run=d['run'], business=str(business.resolve()),
            business_sha256=hashes[0], sqlite=str(db.resolve()), sqlite_sha256=hashes[1],
            ledger=str(ledger.resolve()), ledger_sha256=digest(ledger), sources=d['sources'],
            CUDA_DEVICE_MAX_CONNECTIONS=d['CUDA_DEVICE_MAX_CONNECTIONS'], samples_sha256=seal([s['budget'] for s in steps])))
    require(ranks == set(range(case.world)), 'need one diagnostic profile per logical rank')
    cells, comparisons = pool(case, samples)
    result = dict(format=FORMAT, case=case.name, **provenance, sources=current, diagnostic_source_drift=rank_drift,
        between_rank_sources=between_rank_sources(inputs),
        inputs=inputs, training_steps=list(training), held_steps=list(held),
        statistic='Median per role occurrence across training steps, microbatches and like invocations. All nodes consume active_ms (interval union); gpu_activity_ms is work summed across streams.',
        comparison_basis='Held steps: observed replay releases on a GPU-active clock. Check compute envelopes and signed local readiness (pooled minus observed, pooled minus occurrence graph) at each exchange. Readiness tolerance is protocol.compute_error_limit times measured parent activity. No native acceptance or modeled link cost.',
        node_statistic={role: 'active_ms' for phase in ('forward', 'backward')
                        for role in STRATEGIES[case.context_operands].graph.roles(phase, case.cp)},
        cells=cells, samples=samples, comparisons=comparisons, readiness=readiness_summary(case, comparisons),
        forward_overlap=overlap_summary(case, samples), transferable=all(w['passed'] for w in comparisons))
    with output.open('x') as f:
        json.dump(result, f, separators=(',', ':'), allow_nan=False); f.write('\n')
    return result


class BoundBudget(NamedTuple):
    prices: dict
    source_drift: dict


def bound_budget(case, path, expected, *, forbidden=(), qualification=None, formal=False, submitted=()):
    require(path and expected, 'a separately frozen budget file and SHA-256 are required for a numerical comparison')
    raw = Path(path).read_bytes(); require(sha256(raw).hexdigest() == expected, f'frozen budget changed: {path}')
    b = json.loads(raw)
    require(b.get('case') == case.name and b.get('format') == FORMAT, 'wrong case or placeholder compute costs')
    training, held = budget_windows(case)
    require(b['transferable'] and b['training_steps'] == list(training) and b['held_steps'] == list(held),
            'held-out diagnostic comparison did not qualify the pooled budgets')
    require(qualification is None or b['qualification_sha256'] == qualification, 'budget operand qualification mismatch')
    gated, current = source_snapshot(case)
    freeze_drift = source_drift(b['sources'], current, gated, submitted)
    rank_drift = {}
    require(sorted(x['rank'] for x in b['inputs']) == list(range(case.world)), 'incomplete diagnostic rank inputs')
    for x in b['inputs']:
        require(x.get('kind') == PROTOCOL, 'native acceptance sample among budget inputs')
        for key in ('business', 'sqlite', 'ledger'):
            require(x[key+'_sha256'] not in forbidden, 'native acceptance sample among budget inputs: '+x[key])
            require(digest(x[key]) == x[key+'_sha256'], 'changed diagnostic input: '+x[key])
        report = json.loads(Path(x['business']).read_bytes()); d = replay_identity(report, case)
        rank_drift[str(x['rank'])] = source_drift(d['sources'], b['sources'], gated, submitted=b['sources'])
        require(x['sources'] == d['sources'] and x['CUDA_DEVICE_MAX_CONNECTIONS'] == d['CUDA_DEVICE_MAX_CONNECTIONS']
                and x['samples_sha256'] == seal([s for s in b['samples'] if s['rank'] == x['rank']]),
                'diagnostic source, environment or sample binding mismatch')
        require(report.get('synthetic_fixture', False) == b['synthetic_fixture'] and
                report['rank'] == x['rank'] and d['run'] == x['run'] and all(d[k] == b[k] for k in
                ('manifest','qualification_sha256')), 'diagnostic input binding mismatch')
    require(not formal or b['synthetic_fixture'] is False, 'synthetic fixture cannot price a native acceptance comparison')
    prices = {}
    for rank in range(case.world):
        for phase in ('forward', 'backward'):
            for role in STRATEGIES[case.context_operands].graph.roles(phase, case.cp):
                key = cell_key(*divmod(rank, case.cp), phase, role); cell = b['cells'].get(key, {})
                value = cell.get('active_ms')
                require(type(value) in (float, int) and math.isfinite(value) and value >= 0 and cell.get('occurrences', 0) > 0,
                        'missing or invalid '+key)
                prices[key] = value
    require(sorted((s['rank'], s['step']) for s in b['samples']) ==
            [(r, i) for r in range(case.world) for i in (*training, *held)], 'incomplete diagnostic sample inventory')
    cells, comparisons = pool(case, b['samples'])
    require(b['cells'] == cells and comparisons == b['comparisons'] and all(c['passed'] for c in comparisons),
            'prices or held-out comparison do not reproduce from frozen samples')
    differences = between_rank_sources(b['inputs'])
    require(b['diagnostic_source_drift'] == rank_drift and b['between_rank_sources'] == differences
            and b['forward_overlap'] == overlap_summary(case, b['samples'])
            and b['readiness'] == readiness_summary(case, comparisons), 'summaries do not reproduce from frozen inputs')
    return BoundBudget(prices, dict(diagnostic_to_freeze=rank_drift, between_ranks=differences, freeze_to_current=freeze_drift))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True); parser.add_argument('--profile', nargs=2, type=Path, action='append', required=True,
        metavar=('DIAGNOSTIC_BUSINESS', 'EXPORTED_SQLITE'))
    parser.add_argument('--report-only', action='store_true', help='Summarize one pilot or full profile; do not freeze prices')
    parser.add_argument('--output', type=Path, help='Fresh JSON output; optional for --report-only')
    args = parser.parse_args(); case = get_case(args.case)
    if args.report_only:
        if len(args.profile) != 1:
            parser.error('--report-only takes one business.json / SQLite pair')
        summary = report_profile(case, *args.profile[0])
        if args.output:
            with args.output.open('x') as f:
                print(json.dumps(summary, allow_nan=False), file=f)
        else:
            print(json.dumps(summary, allow_nan=False))
        return 0
    if not args.output:
        parser.error('freezing a budget requires --output')
    result = freeze(case, args.profile, args.output)
    print(json.dumps(dict(path=str(args.output), sha256=digest(args.output), transferable=result['transferable'])))
    return 0 if result['transferable'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
