"""Freeze CP role prices from four independent qualified diagnostic replay SQLite exports."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sqlite3
from statistics import median
import sys

from target_timing_cases import ROOT, get_case
sys.path.insert(0, str(ROOT / 'megatron-sim-engine'))
from src.core.context_attention import ATTENTION_STRATEGIES, cell_key, block_role
from analyze_nsys_launches import analyze, step_ordinal
from context_budget_analysis import CausalPairInvocation, require
from context_budget_diagnostic import PROTOCOL, causal_pair, source_hashes
from context_operands import protocol, require_release, seal
from target_dense_timing_matrix import TARGET, PYTHON

TRAIN = range(5, 10)
HELD = range(10, 15)
FORMAT = 'qualified-cp-role-medians-v1'


def digest(path):
    with Path(path).open('rb') as f:
        return sha256_stream(f)


def sha256_stream(f):
    import hashlib
    return hashlib.file_digest(f, 'sha256').hexdigest()


def sources(case):
    return source_hashes(case, TARGET, Path(PYTHON).parents[1] / 'lib/python3.12/site-packages')


def replay_identity(report, case):
    d = report.get('budget_diagnostic', {})
    require(report.get('case') == case.name and report.get('timing_mode') == 'nvtx' and report.get('passed')
            and report.get('execution_completed') and report.get('pilot_steps') is None and d.get('protocol') == PROTOCOL
            and report.get('recorded_steps') == 15 and report.get('warmup_steps') == 5,
            'input is not a completed qualified diagnostic replay (native acceptance samples forbidden)')
    require(re.fullmatch('[0-9a-f]{32}', d['run']) and all(re.fullmatch('[0-9a-f]{64}', d[k]) for k in
            ('manifest', 'qualification_sha256')), 'missing diagnostic run or operand binding')
    if not report.get('synthetic_fixture', False):
        files = case.evidence(); cert = files['qualification']; owner = files['qualification_submission']
        require(cert.is_file() and owner.is_file(), 'missing released operand qualification')
        raw = cert.read_bytes(); qualified = json.loads(raw)
        require(sha256(raw).hexdigest() == d['qualification_sha256'] and qualified.get('case') == case.name
                and qualified.get('passed') and qualified.get('execution_completed') and qualified.get('pilot_steps') is None
                and seal(qualified['context_manifest']) == d['manifest'], 'changed operand qualification or manifest')
        require_release(case, json.loads(owner.read_bytes()), d['qualification_sha256'], report['rank'])
    return d


def foreign_sources(actual, case):
    expected = sources(case)
    require(actual == expected, 'missing or changed diagnostic source: ' + ', '.join(
        k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k)))


def graph_projection(parent, price):
    """Local simulator dependencies, with the *same observed* external releases for both estimates.

    The device copy sits on the posting stream in replay; the simulator lets partial 0 run
    from its post. This second check isolates how pooling changes the graph's exposed waits.
    It does not predict a peer, subtract communication from a parent, or feed a release into a price.
    """
    phase = parent['phase']; t = price(0, 'before'); waits = []; spans = [(0., t)]
    def work(start, duration):
        spans.append((start, start + duration))
        return start + duration
    for w in parent['waits']:
        i, block, ready = w['invocation'], w['block'], w['copy_ready_ms']
        if block == 0:
            if i: t = work(t, price(i, 'between'))
            t = work(t, price(i, 'setup'))
        if phase == 'forward':
            waits.append(max(0., ready-t))
            local = work(t, price(i, 'partial.0') + price(i, 'correction.0'))
            remote = work(max(t, ready), price(i, 'partial.1'))
            t = work(max(local, remote), price(i, 'correction.1') + price(i, 'finish'))
        else:
            local = work(t, price(i, block_role('partial', block)))
            waits.append(max(0., ready-local))
            t = work(max(local, ready), price(i, block_role('correction', block)))
    work(t, price(i, 'after'))
    return union_duration(spans), waits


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
        waits.append(dict(**w, predicted_ms=predicted, error_ms=predicted - w['exposed_ms']))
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
    full, full_waits = graph_projection(parent, lambda i, role: by_occurrence[i, role])
    pooled, pooled_waits = graph_projection(parent, lambda _, role: prices[role])
    for w, u, v in zip(waits, full_waits, pooled_waits, strict=True):
        w.update(graph_occurrence_ms=u, graph_pooled_ms=v, graph_pooling_error_ms=v-u)
        # Scale to this wait/copy, not to an entire parent which could hide a lost wait.
        # For a fully hidden copy, its measured activity gives a local, nonzero scale.
        w['replay_tolerance_ms'] = max(1e-6, .05 * max(w['copy_active_ms'], w['exposed_ms']))
        w['graph_tolerance_ms'] = max(1e-6, .05 * max(w['copy_active_ms'], u))
    limit = .05 * parent['active_ms']
    return dict(actual_compute_union_ms=parent['active_ms'], predicted_compute_union_ms=compute,
                compute_error_ms=compute-parent['active_ms'], waits=waits, tolerance_ms=limit,
                graph_occurrence_compute_ms=full, graph_pooled_compute_ms=pooled,
                passed=abs(compute-parent['active_ms']) <= limit + 1e-12 and abs(full-pooled) <= .05*full + 1e-12 and
                       all(abs(w['error_ms']) <= w['replay_tolerance_ms'] + 1e-12 and
                           abs(w['graph_pooling_error_ms']) <= w['graph_tolerance_ms'] + 1e-12 for w in waits))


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
    by_cell = defaultdict(list)
    for s in samples:
        if s['step'] in TRAIN:
            stage, position = divmod(s['rank'], case.cp)
            for p in s['parents']:
                for r in p['roles']:
                    by_cell[cell_key(stage, position, p['phase'], r['role'])].append(r)
    cells = {k: dict(active_ms=median(v['active_ms'] for v in rows),
                     gpu_activity_ms=median(v['gpu_activity_ms'] for v in rows), occurrences=len(rows))
             for k, rows in sorted(by_cell.items())}
    comparisons = []
    for s in samples:
        if s['step'] in HELD:
            stage, position = divmod(s['rank'], case.cp)
            for p in s['parents']:
                prices = {r['role']: cells[cell_key(stage, position, p['phase'], r['role'])]['active_ms'] for r in p['roles']}
                comparisons.append(dict(rank=s['rank'], step=s['step'], phase=p['phase'], mb=p['mb'],
                                        **STRATEGIES[case.context_operands].compare(p, prices)))
    return cells, comparisons


def freeze(case, profiles, output):
    spec = protocol(case); inputs = []; samples = []; runs = set(); ranks = set(); provenance = None
    for business, db in profiles:
        original = [digest(business), digest(db)]
        report = json.loads(business.read_bytes()); d = replay_identity(report, case); rank = report['rank']
        foreign_sources(d['sources'], case)
        identity = dict(synthetic_fixture=report.get('synthetic_fixture', False),
                        **{k: d[k] for k in ('manifest', 'qualification_sha256', 'sources')})
        require(provenance in (None, identity), 'different sources or operand qualification across ranks')
        provenance = identity
        require(rank in range(case.world) and rank not in ranks and d['run'] not in runs, 'duplicate rank or diagnostic run')
        ranks.add(rank); runs.add(d['run'])
        with sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1', uri=True) as conn:
            result = analyze(conn, 'dense_native_sample', warmup_steps=5, budget=dict(rank=rank, run=d['run'],
                strategy=STRATEGIES[case.context_operands], degree=case.cp, microbatches=case.microbatches, invocations=spec.invocations))
        require([step_ordinal(s['label']) for s in result['steps']] == list(range(15)), 'incomplete diagnostic step window')
        require(all(a['end_ns'] <= b['start_ns'] for a, b in zip(result['steps'], result['steps'][1:])),
                'overlapping diagnostic step scopes would double count launches')
        # Preserve launch-by-launch ownership outside the compact simulator input.
        ledger = output.with_name(output.name + f'.rank{rank}.launches.jsonl')
        with ledger.open('x') as f:
            for s in result['steps'][5:]:
                samples.append(s['budget'])
                for row in s['activities']:
                    print(json.dumps({k: row[k] for k in ('activity','activity_id','correlation_id','launch_tid','stream',
                          'launch_ns','start_ns','end_ns','budget_owner')}), file=f)
        require(original == [digest(business), digest(db)], 'diagnostic inputs changed during construction')
        inputs.append(dict(kind=PROTOCOL, rank=rank, run=d['run'], business=str(business.resolve()),
            business_sha256=original[0], sqlite=str(db.resolve()), sqlite_sha256=original[1],
            ledger=str(ledger.resolve()), ledger_sha256=digest(ledger)))
    require(ranks == set(range(case.world)), 'need one diagnostic profile per logical rank')
    cells, comparisons = pool(case, samples)
    result = dict(format=FORMAT, case=case.name, **provenance, inputs=inputs, training_steps=list(TRAIN), held_steps=list(HELD),
        statistic='Median per role occurrence across training steps, microbatches and like invocations. All nodes consume active_ms (interval union); gpu_activity_ms is work summed across streams.',
        comparison_basis='Held steps use observed replay copy releases on a GPU-active clock. Compare pooled prices to observed replay waits/compute union and to the graph with unpooled occurrence prices at the same releases. No native acceptance or modeled link cost.',
        node_statistic={role: 'active_ms' for phase in ('forward', 'backward')
                        for role in STRATEGIES[case.context_operands].graph.roles(phase, case.cp)},
        cells=cells, samples=samples, comparisons=comparisons, transferable=all(w['passed'] for w in comparisons))
    with output.open('x') as f:
        json.dump(result, f, separators=(',', ':'), allow_nan=False); f.write('\n')
    return result


def bound_budget(case, path, expected, *, forbidden=(), qualification=None, formal=False):
    require(path and expected, 'a separately frozen budget file and SHA-256 are required for a numerical comparison')
    raw = Path(path).read_bytes(); require(sha256(raw).hexdigest() == expected, f'frozen budget changed: {path}')
    b = json.loads(raw)
    require(b.get('case') == case.name and b.get('format') == FORMAT, 'wrong case or placeholder compute costs')
    require(b['transferable'] and b['training_steps'] == list(TRAIN) and b['held_steps'] == list(HELD),
            'held-out diagnostic comparison did not qualify the pooled budgets')
    require(qualification is None or b['qualification_sha256'] == qualification, 'budget operand qualification mismatch')
    foreign_sources(b['sources'], case)
    require(sorted(x['rank'] for x in b['inputs']) == list(range(case.world)), 'incomplete diagnostic rank inputs')
    for x in b['inputs']:
        require(x.get('kind') == PROTOCOL, 'native acceptance sample among budget inputs')
        for key in ('business', 'sqlite', 'ledger'):
            require(x[key+'_sha256'] not in forbidden, 'native acceptance sample among budget inputs: '+x[key])
            require(digest(x[key]) == x[key+'_sha256'], 'changed diagnostic input: '+x[key])
        report = json.loads(Path(x['business']).read_bytes()); d = replay_identity(report, case)
        require(report.get('synthetic_fixture', False) == b['synthetic_fixture'] and
                report['rank'] == x['rank'] and d['run'] == x['run'] and all(d[k] == b[k] for k in
                ('sources','manifest','qualification_sha256')), 'diagnostic input binding mismatch')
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
            [(r, i) for r in range(case.world) for i in (*TRAIN, *HELD)], 'incomplete diagnostic sample inventory')
    cells, comparisons = pool(case, b['samples'])
    require(b['cells'] == cells and comparisons == b['comparisons'] and all(c['passed'] for c in comparisons),
            'prices or held-out comparison do not reproduce from frozen samples')
    return prices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True); parser.add_argument('--profile', nargs=2, type=Path, action='append', required=True,
        metavar=('DIAGNOSTIC_BUSINESS', 'EXPORTED_SQLITE')); parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(); result = freeze(get_case(args.case), args.profile, args.output)
    print(json.dumps(dict(path=str(args.output), sha256=digest(args.output), transferable=result['transferable'])))
    return 0 if result['transferable'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
