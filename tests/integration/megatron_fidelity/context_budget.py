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
from context_budget_analysis import CausalPairInvocation, require, role_at
from context_budget_diagnostic import PROTOCOL, causal_pair, budget_source_paths
from context_budget_protocol import budget_windows, measured_window, timing_protocol
from context_operands import protocol, require_release, seal
from target_dense_timing_matrix import TARGET, PYTHON

FORMAT = 'qualified-cp-role-medians-v3'


def digest(path):
    with Path(path).open('rb') as f:
        return sha256_stream(f)


def sha256_stream(f):
    import hashlib
    return hashlib.file_digest(f, 'sha256').hexdigest()


def source_classes(case):
    return budget_source_paths(case, TARGET, Path(PYTHON).parents[1] / 'lib/python3.12/site-packages') | {
        Path(__file__).with_name('target_dense_residuals.py'): 'reported'}


def source_snapshot(case):
    paths = source_classes(case)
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


def between_rank_sources(case, inputs):
    differences = {}
    instrument = {str(p) for p, policy in source_classes(case).items() if policy == 'instrument'}
    for path in sorted(instrument.union(*(x['sources'] for x in inputs))):
        hashes = {str(x['rank']): x['sources'].get(path) for x in inputs}
        if path in instrument:
            require(all(re.fullmatch('[0-9a-f]{64}', v or '') for v in hashes.values()) and len(set(hashes.values())) == 1,
                    f'missing or mixed measuring instrument {path}: ranks {hashes}')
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


def project(parent, price, *, replay_copy):
    """Project the same observed releases. Only replay puts the copy on the posting stream.

    t includes exposed external delays. compute advances only during the union of work;
    differences of its coordinates measure adjacent compute segments without charging the copy.
    """
    t = compute = price(0, 'before')
    positions = []
    def work(duration):
        nonlocal t, compute
        t += duration
        compute += duration
    for w in parent['waits']:
        i, b, ready = w['invocation'], w['block'], w['copy_ready_ms']
        if b == 0:
            if i: work(price(i, 'between'))
            work(price(i, 'setup'))
        points = {'post': (t, compute)}
        if parent['phase'] == 'forward':
            points['local_ready'] = (t, compute)
            local_start = max(t, ready) if replay_copy else t
            remote_start = max(t, ready)
            local_end = local_start + price(i, 'partial.0') + price(i, 'correction.0')
            remote_end = remote_start + price(i, 'partial.1')
            # Union of the two lanes' service intervals, excluding any release gap.
            compute += local_end-local_start + remote_end-remote_start - max(0., min(local_end, remote_end)-remote_start)
            t = max(local_end, remote_end)
            work(price(i, 'correction.1'))
            points['join'] = (t, compute)  # p2p_attention's join is after both corrections, before finish.
            work(price(i, 'finish'))
        else:
            if replay_copy: t = max(t, ready)
            work(price(i, block_role('partial', b)))
            points['local_ready'] = (t, compute)
            t = max(t, ready)
            work(price(i, block_role('correction', b)))
        positions.append(points)
    work(price(i, 'after'))
    return compute, positions


def compare_held(parent, prices):
    occurrence = {(r['invocation'], r['role']): r['active_ms'] for r in parent['roles']}
    pooled = lambda _, role: prices[role]
    compute, replay = project(parent, pooled, replay_copy=True)
    full, original = project(parent, lambda i, role: occurrence[i, role], replay_copy=False)
    pooled_compute, graph = project(parent, pooled, replay_copy=False)
    fraction = timing_protocol()['compute_error_limit']
    active = parent['active_ms']; limit = fraction * active
    require(limit > 0, 'missing measured parent activity for readiness comparison')
    passed = abs(compute-active) <= limit + 1e-12 and abs(full-pooled_compute) <= fraction*full + 1e-12
    waits, segments = [], []
    previous = (0., 0., 0., 0.)
    def segment(i, name, ends):
        nonlocal previous
        obs, pred, occ, pool = (b-a for a, b in zip(previous, ends, strict=True))
        segments.append(dict(invocation=i, ending_at=name, observed_ms=obs, observed_error_ms=pred-obs,
                             occurrence_graph_ms=occ, occurrence_graph_error_ms=pool-occ))
        previous = ends
    for w, r, o, g in zip(parent['waits'], replay, original, graph, strict=True):
        landmarks = {}
        for name in r:
            obs = w['positions'][name]
            landmarks[name] = dict(observed_ms=obs, pooled_replay_ms=r[name][0], occurrence_graph_ms=o[name][0],
                                   pooled_graph_ms=g[name][0], observed_error_ms=r[name][0]-obs,
                                   occurrence_graph_error_ms=g[name][0]-o[name][0])
            passed &= max(abs(r[name][0]-obs), abs(g[name][0]-o[name][0])) <= limit + 1e-12
            segment(w['invocation'], f'{name}.{w["block"]}',
                    (w['compute_positions'][name], r[name][1], o[name][1], g[name][1]))
        predicted, original_wait, pooled_wait = (max(0., w['copy_ready_ms']-p['local_ready'][0]) for p in (r,o,g))
        local = landmarks['local_ready']
        waits.append(dict(**w, landmarks=landmarks, predicted_ms=predicted, error_ms=predicted-w['exposed_ms'],
                          readiness_error_ms=local['observed_error_ms'], graph_readiness_error_ms=local['occurrence_graph_error_ms'],
                          graph_occurrence_ms=original_wait, graph_pooled_ms=pooled_wait, graph_pooling_error_ms=pooled_wait-original_wait))
    segment(parent['waits'][-1]['invocation'], 'completion', (active, compute, full, pooled_compute))
    return dict(actual_compute_union_ms=active, predicted_compute_union_ms=compute, compute_error_ms=compute-active,
                waits=waits, segments=segments, tolerance_ms=limit, graph_occurrence_compute_ms=full,
                graph_pooled_compute_ms=pooled_compute, passed=passed)


@dataclass(frozen=True)
class BudgetStrategy:
    capture: object
    classifier: object
    compare: object
    graph: object


# One registration shared by the diagnostic, launch analyzer, pool and simulator role inventory.
STRATEGIES = {'p2p_causal_bf16_cp2': BudgetStrategy(causal_pair, CausalPairInvocation, compare_held,
                                                   ATTENTION_STRATEGIES['p2p'])}


def inventory(actual, expected, where):
    actual = list(actual); seen = set(actual); expected = set(expected)
    missing, extra = expected-seen, seen-expected
    require(not missing and not extra and len(actual) == len(seen),
            f'{where}: missing {sorted(missing)}, unexpected {sorted(extra)}, duplicates {len(actual)-len(seen)}')


def check_samples(case, samples, steps):
    spec = protocol(case)
    inventory(((s['rank'], s['step']) for s in samples), ((r, i) for r in range(case.world) for i in steps),
              'rank/step inventory')
    for s in samples:
        where = f'rank {s["rank"]} step {s["step"]}'
        inventory(((p['phase'], p['mb']) for p in s['parents']),
                  ((phase, mb) for phase in spec.rounds for mb in range(case.microbatches)), where+' parent inventory')
        for p in s['parents']:
            phase = p['phase']; parent = f'{where} {phase} mb {p["mb"]}'
            invs = range(spec.invocations)
            roles = STRATEGIES[case.context_operands].graph.roles(phase, case.cp)
            inventory(((r['invocation'], r['role']) for r in p['roles']),
                      ((i, role) for i in invs for role in roles if role_at(role, i, len(invs))), parent+' role inventory')
            expected = [(i,b) for i in invs for b in range(len(spec.rounds[phase]))]
            actual = [(w['invocation'], w['block']) for w in p['waits']]
            inventory(actual, expected, parent+' exchange inventory')
            require(actual == expected, parent+' exchange order')
            for w in p['waits']:
                for key in ('positions', 'compute_positions'):
                    inventory(w.get(key, {}), ('post', 'local_ready', 'join') if phase == 'forward' else ('post', 'local_ready'),
                              f'{parent} inv{w["invocation"]} exchange {w["block"]} {key}')
                require(w.get('local_ready_ms') == w['positions']['local_ready'] and w.get('copy_ready_ms') is not None
                        and w.get('copy_active_ms') is not None,
                        f'{parent} inv{w["invocation"]} exchange {w["block"]}: missing or inconsistent local_ready/copy evidence')
            if phase == 'forward':
                inventory((o['invocation'] for o in p['forward_overlap']), invs, parent+' forward overlap')
                require(all(not row['missing'] for row in p['forward_overlap']), parent+' incomplete forward lanes')


def pool(case, samples):
    training, held = budget_windows(case)
    check_samples(case, samples, (*training, *held))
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
    grouped = defaultdict(list)
    for s in samples:
        stage, position = divmod(s['rank'], case.cp)
        grouped[f'stage={stage}/position={position}'].extend(row for p in s['parents'] for row in p['forward_overlap'])
    result = {}
    for key, rows in grouped.items():
        valid = [r for r in rows if not r['missing']]
        def stats(values):
            return dict(count=len(values), zero=values.count(0.), min=min(values, default=None),
                        median=median(values) if values else None, max=max(values, default=None))
        result[key] = dict(**stats([r['fraction_of_shorter'] for r in valid]), missing=len(rows)-len(valid),
                           opportunity=sum(r['lane1_issued_with_lane0_outstanding'] for r in valid),
                           kernels=stats([r['kernels']['fraction_of_shorter'] for r in valid if r['kernels']['fraction_of_shorter'] is not None]),
                           memory=stats([r['memory']['fraction_of_shorter'] for r in valid if r['memory']['fraction_of_shorter'] is not None]))
    return result


def readiness_summary(case, comparisons):
    landmarks, segments = defaultdict(list), defaultdict(list)
    for c in comparisons:
        def key(name): return cell_key(*divmod(c['rank'], case.cp), c['phase'], name)
        for w in c['waits']:
            for name, row in w['landmarks'].items():
                landmarks[key(f'{name}.{w["block"]}')].append((c['actual_compute_union_ms'], w['invocation'], row))
        for seg in c['segments']:
            segments[key(seg['ending_at']), seg['invocation']].append(seg)
    result, bias, flagged = {}, {}, []
    for cell, rows in sorted(landmarks.items()):
        result[cell] = {}
        for basis in ('observed', 'occurrence_graph'):
            field = basis+'_error_ms'
            fractions = [abs(row[field])/ms for ms, _, row in rows]
            by_inv = defaultdict(list)
            for ms, i, row in rows: by_inv[i].append((row[field], row[field]/ms))
            result[cell][basis] = dict(count=len(rows), max_abs_fraction=max(fractions),
                p95_abs_fraction=sorted(fractions)[math.ceil(.95 * len(fractions)) - 1],
                signed_by_invocation=[dict(invocation=i, median_ms=median(x for x, _ in values),
                                           median_fraction=median(y for _, y in values)) for i, values in sorted(by_inv.items())])
    for (cell, i), rows in sorted(segments.items()):
        entry = dict(invocation=i, count=len(rows))
        for basis in ('observed', 'occurrence_graph'):
            err = median(row[basis+'_error_ms'] for row in rows); ms = median(row[basis+'_ms'] for row in rows)
            exceeds = abs(err) > timing_protocol()['compute_error_limit'] * ms + 1e-12
            entry[basis] = dict(median_segment_ms=ms, signed_median_error_ms=err, absolute_median_error_ms=abs(err),
                                relative_error=err/ms if ms > 0 else None, exceeds_limit=exceeds)
            if exceeds: flagged.append(dict(cell=cell, invocation=i, basis=basis))
        bias.setdefault(cell, []).append(entry)
    return result, dict(by_cell=bias, flagged=flagged)


def diagnostic_input(case, business, db, gated, current, *, report_only=False):
    raw = business.read_bytes(); report = json.loads(raw)
    if report_only:
        case = case.operand_window(report.get('pilot_steps'))
    d = replay_identity(report, case, report_only=report_only)
    rank = report['rank']
    require(type(rank) is int and rank in range(case.world), 'invalid diagnostic rank')
    receipt = dict(kind=PROTOCOL, rank=rank, run=d['run'], business=str(business.resolve()),
                   business_sha256=sha256(raw).hexdigest(), sqlite=str(db.resolve()), sources=d['sources'],
                   CUDA_DEVICE_MAX_CONNECTIONS=d['CUDA_DEVICE_MAX_CONNECTIONS'], synthetic_fixture=report.get('synthetic_fixture', False))
    drift = source_drift(d['sources'], current, gated, submitted=current)
    return case, report, receipt, drift


def observed_phase_producer(sources):
    profiler = ROOT / 'megatron/profiler'
    return (sources.get(str(profiler / 'core020_capture.py')) == 'aeb42b00660481afc216989bbc9357ec178fcfc31103b2344475af1e0ed01931'
            and sources.get(str(profiler / 'cmd.py')) == '9da17c246538f2dffc8e969863c2f1fd9dd62e2a7aa806fdaf3b21729eeff0eb')


def read_profile(case, receipt, *, report_only=False):
    """Attribute the same launches for report-only and budget construction; never write inputs."""
    db = Path(receipt['sqlite']); sqlite_sha = digest(db); window = measured_window(case)
    training_schedule = case.name == 'dense_te_cp2' and not receipt['synthetic_fixture']
    if training_schedule and receipt['rank'] in (0, 3):
        for path, checksum in (
            ('megatron/core/pipeline_parallel/schedules.py', '4d1c5904df165b8917029602466ebb0f5409db591b912e6969f4561ecc385171'),
            ('megatron/training/training.py', '8b00df47652bb8989b8f176d71c4c51fb63773f788f216c9d1c7a17fc6744de9'),
        ):
            require(receipt['sources'].get(str(TARGET / path)) == checksum, 'unregistered bookkeeping source: ' + path)
    with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)) as conn:
        result = analyze(conn, 'dense_native_sample', warmup_steps=window.start, budget=dict(rank=receipt['rank'], run=receipt['run'],
            strategy=STRATEGIES[case.context_operands], degree=case.cp, microbatches=case.microbatches,
            invocations=protocol(case).invocations, report_only=report_only,
            observed_phases=observed_phase_producer(receipt['sources']),
            training_schedule=training_schedule))
    steps = result['steps']
    require([step_ordinal(s['label']) for s in steps] == list(range(case.steps)), f'{case.name}: incomplete diagnostic step window')
    require(all(a['end_ns'] <= b['start_ns'] for a, b in zip(steps, steps[1:])),
            'overlapping diagnostic step scopes would double count launches')
    require(receipt['business_sha256'] == digest(receipt['business']) and sqlite_sha == digest(db),
            'diagnostic inputs changed during construction')
    receipt.update(sqlite_sha256=sqlite_sha, orphans_before_window=result['orphans_before_window'])
    return steps[window.start:window.stop]


def report_profile(case, business, db):
    case, report, receipt, drift = diagnostic_input(case, business, db, *source_snapshot(case), report_only=True)
    samples = [s['budget'] for s in read_profile(case, receipt, report_only=True)]
    return dict(kind='diagnostic_report_only', case=case.name, rank=report['rank'], pilot_steps=report.get('pilot_steps'),
                CUDA_DEVICE_MAX_CONNECTIONS=report['budget_diagnostic']['CUDA_DEVICE_MAX_CONNECTIONS'],
                business_sha256=receipt['business_sha256'], sqlite_sha256=receipt['sqlite_sha256'], source_drift=drift,
                orphans_before_window=receipt['orphans_before_window'], samples=samples, forward_overlap=overlap_summary(case, samples))


def strict_receipt(case, path, report):
    rank = report['rank']; where = f'rank {rank} strict replay {path}'
    require(path and Path(path).is_file(), f'{where}: missing strict business report')
    raw = Path(path).read_bytes(); strict = json.loads(raw); d = report['budget_diagnostic']
    require(strict.get('case') == case.name and strict.get('rank') == rank, where+': wrong case or rank')
    require(strict.get('pilot_steps') is None, where+': pilot report')
    require(strict.get('qualification_sha256') == d['qualification_sha256'], where+': wrong qualification')
    require(strict.get('context_manifest_sha256') == d['manifest'], where+': wrong manifest')
    require(strict.get('synthetic_fixture', False) == report.get('synthetic_fixture', False), where+': synthetic kind mismatch')
    comp = strict.get('comparison', {}); steps = comp.get('steps', [])
    require(strict.get('passed') is True and strict.get('execution_completed') is True and comp.get('exact') is True
            and not strict.get('timing_mode') and 'budget_diagnostic' not in strict, where+': failed or not a strict replay')
    require(strict.get('recorded_state_steps') == case.steps and [x.get('ordinal') for x in steps] == list(range(case.steps)),
            where+': incomplete strict replay window')
    from target_dense_fake_work import comparison_fields
    initial, per_step = comparison_fields(case)
    def exact_fields(values, required, scope):
        for field in required:
            require(values.get(field) is True, f'{where}: {scope}: missing or non-exact {field}')
        require(all(v is True for v in values.values()), f'{where}: non-exact {scope}')
    exact_fields(comp.get('initial_fields_equal', {}), initial, 'initial state')
    require(not comp.get('excluded_state_fields'), where+': excluded strict state evidence')
    for step in steps:
        require(step.get('exact') is True, f'{where}: non-exact step {step["ordinal"]}')
        exact_fields(step.get('fields_equal', {}), per_step, f'step {step["ordinal"]}')
    return sha256(raw).hexdigest()


def freeze(case, profiles, output):
    training, held = budget_windows(case)
    gated, current = source_snapshot(case)
    inputs = []; samples = []; runs = set(); ranks = set(); provenance = None; rank_drift = {}
    for business, db, *strict in profiles:
        _, report, receipt, drift = diagnostic_input(case, business, db, gated, current)
        d = report['budget_diagnostic']; rank = report['rank']
        require(len(strict) == 1, f'rank {rank}: need one strict business report')
        strict_path, = strict
        strict_sha = strict_receipt(case, strict_path, report)
        identity = dict(synthetic_fixture=report.get('synthetic_fixture', False),
                        **{k: d[k] for k in ('manifest', 'qualification_sha256')})
        require(provenance in (None, identity), 'different operand qualification or manifest across ranks')
        provenance = identity
        require(rank not in ranks and d['run'] not in runs, 'duplicate rank or diagnostic run')
        ranks.add(rank); runs.add(d['run']); rank_drift[str(rank)] = drift
        receipt.update(strict_business=str(strict_path.resolve()), strict_business_sha256=strict_sha)
        inputs.append(receipt)
    require(ranks == set(range(case.world)), f'missing diagnostic profile and strict report for ranks {sorted(set(range(case.world))-ranks)}')
    differences = between_rank_sources(case, inputs)
    for receipt in inputs:
        rank = receipt['rank']; steps = read_profile(case, receipt)
        ledger = output.with_name(output.name + f'.rank{rank}.launches.jsonl')
        with ledger.open('x') as f:
            for s in steps:
                samples.append(s['budget'])
                for row in s['activities']:
                    print(json.dumps({k: row[k] for k in ('activity','activity_id','correlation_id','launch_tid','stream',
                          'launch_ns','start_ns','end_ns','budget_owner')}), file=f)
        receipt.update(ledger=str(ledger.resolve()), ledger_sha256=digest(ledger), samples_sha256=seal([s['budget'] for s in steps]))
    cells, comparisons = pool(case, samples)
    readiness, segment_bias = readiness_summary(case, comparisons)
    result = dict(format=FORMAT, case=case.name, **provenance, sources=current, diagnostic_source_drift=rank_drift,
        between_rank_sources=differences,
        inputs=inputs, training_steps=list(training), held_steps=list(held),
        statistic='Median per role occurrence across training steps, microbatches and like invocations. All nodes consume active_ms (interval union); gpu_activity_ms is work summed across streams.',
        comparison_basis='Held steps: observed replay releases on a GPU-active clock. Check compute envelopes and uncensored post, local first-use and forward lane-join positions (pooled minus observed, pooled minus occurrence graph). Adjacent compute segment bias is descriptive only. Placement tolerance is protocol.compute_error_limit times measured parent activity. No native acceptance or modeled link cost.',
        node_statistic={role: 'active_ms' for phase in ('forward', 'backward')
                        for role in STRATEGIES[case.context_operands].graph.roles(phase, case.cp)},
        cells=cells, samples=samples, comparisons=comparisons, readiness=readiness, segment_bias=segment_bias,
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
    # Diagnose missing evidence by rank/step/parent/landmark before checking its seal.
    cells, comparisons = pool(case, b['samples'])
    rank_drift = {}
    require(sorted(x['rank'] for x in b['inputs']) == list(range(case.world)), 'incomplete diagnostic rank inputs')
    for x in b['inputs']:
        require(x.get('kind') == PROTOCOL, 'native acceptance sample among budget inputs')
        for key in ('business', 'sqlite', 'ledger'):
            require(x[key+'_sha256'] not in forbidden, 'native acceptance sample among budget inputs: '+x[key])
            require(digest(x[key]) == x[key+'_sha256'], 'changed diagnostic input: '+x[key])
        report = json.loads(Path(x['business']).read_bytes()); d = replay_identity(report, case)
        strict_path = x.get('strict_business')
        require(strict_receipt(case, strict_path, report) == x.get('strict_business_sha256'), f'changed strict replay input: {strict_path}')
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
    require(b['cells'] == cells and comparisons == b['comparisons'] and all(c['passed'] for c in comparisons),
            'prices or held-out comparison do not reproduce from frozen samples')
    differences = between_rank_sources(case, b['inputs'])
    require(b['diagnostic_source_drift'] == rank_drift and b['between_rank_sources'] == differences
            and b['forward_overlap'] == overlap_summary(case, b['samples'])
            and (b['readiness'], b['segment_bias']) == readiness_summary(case, comparisons), 'summaries do not reproduce from frozen inputs')
    return BoundBudget(prices, dict(diagnostic_to_freeze=rank_drift, between_ranks=differences, freeze_to_current=freeze_drift))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True); parser.add_argument('--profile', nargs='+', type=Path, action='append', required=True,
        metavar='PATH', help='Diagnostic business, SQLite, and (for freeze) same-rank strict replay business')
    parser.add_argument('--report-only', action='store_true', help='Summarize one pilot or full profile; do not freeze prices')
    parser.add_argument('--output', type=Path, help='Fresh JSON output; optional for --report-only')
    args = parser.parse_args(); case = get_case(args.case)
    if args.report_only:
        if len(args.profile) != 1 or len(args.profile[0]) != 2:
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
