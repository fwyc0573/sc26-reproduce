"""Freeze wait-free CP action clocks. Inputs are raw, same-run boundary ledgers, not prices.

The JSON index locates one release-bound strict report and one local ledger per rank,
plus a peer-policy control and a separate directed link trial file. Paths only locate
bytes. The reader reopens those bytes and repeats selection and the held-out veto.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import partial
from hashlib import sha256
import json
import re
from pathlib import Path
from statistics import median

from late_peer_plan import PURPOSE, witness_environment
from context_budget import digest, forward_execution
from context_budget_protocol import budget_windows, timing_protocol
from context_operands import protocol, rank_binding, require_release, seal, source_paths
from src.core.context_attention import AttentionGraph, ForwardLanes, cell_key, p2p_attention, readiness_roles
from target_dense_timing_matrix import PYTHON, TARGET
from target_timing_cases import ROOT, get_case, training_arguments
from target_timing_release import strict_content

FORMAT = 'qualified-cp-local-readiness-v1'
BASIS = 'wait-free local elapsed increments; transport after both effective posts'
CLOCK = 'aligned rank-local elapsed nanoseconds'
DIRECTED = 'one charge per matched directed transfer'
PEER_FORMAT = 'typed-work-peer-control-v2'
H800_NCCL_FIELDS = {'torch_commit','cuda','high_priority','nccl_sha256','nccl_build','nccl_runtime','nccl_transport','nccl_options_blocking'}
DOMAINS = ('H800_SXM', 'cpu-contract')


def need(ok, message):
    if not ok:
        raise ValueError('CP readiness budget: ' + message)


def integer(value):
    return type(value) is int


def pair(value, name):
    need(
        isinstance(value, list) and len(value) == 2 and all(map(integer, value)) and value[0] <= value[1],
        f'invalid {name} interval in ns',
    )
    return value


def raw_json(path):
    raw = Path(path).read_bytes()
    return sha256(raw).hexdigest(), json.loads(raw)


def implementation(case):
    h = Path(__file__).parent
    core = ROOT / 'megatron-sim-engine/src/core'
    gating = source_paths(case, TARGET, Path(PYTHON).parents[1] / 'lib/python3.12/site-packages')
    return {
        p.name: digest(p)
        for p in [
            *(k for k, v in gating.items() if v == 'gating'),
            h / 'context_operand_runtime.py',
            h / 'context_budget_protocol.py',
            h / 'cp_p2p_protocol.py',
            Path(__file__),
            core / 'context_attention.py',
            core / 'context_trace.py',
            core / 'simu_engine.py',
        ]
    }


def released(case, qualification):
    files = case.evidence()
    qsha, q = raw_json(files['qualification'])
    need(qsha == qualification, 'foreign operand qualification')
    owner_sha, owner = raw_json(files['qualification_submission'])
    require_release(case, owner, qsha, 'all')
    nsha, n = raw_json(files['native_business'])
    m = q['context_manifest']
    need(
        nsha == q['native_business_sha256'] == m['native_business_sha256']
        and n['case'] == q['case'] == m['case'] == case.name
        and q['passed']
        and q['execution_completed']
        and q['pilot_steps'] is m['pilot_steps'] is None
        and n['qualified_native_operands']
        and n['configuration_sha256'] == digest(case.configuration),
        'foreign operands or incomplete native release',
    )
    from probe_target_model_constructors import check_qualified_attention
    check_qualified_attention(case, n, q)
    argv = training_arguments(case, n)
    (command,) = n['commands']
    args = command['command']
    need(
        args[args.index('--timing-mode') + 1] == 'off' and '--audit-work' in args,
        'native recording must be a separate timing-off operand run',
    )
    need(
        all(x['model_optimizer_rng_scheduler_exact'] is True for x in q['initial_states'])
        and [x['rank'] for x in q['initial_states']] == list(range(case.world)),
        'missing exact initial states',
    )
    spec = protocol(case)
    sources = implementation(case)
    for p, kind in source_paths(case, TARGET, Path(PYTHON).parents[1] / 'lib/python3.12/site-packages').items():
        if kind == 'gating':
            recorded = [v for key, v in m['sources'].items() if Path(key).name == p.name]
            need(recorded == [sources[p.name]], 'changed released arithmetic or wire source: ' + p.name)
    identity = dict(
        configuration_sha256=n['configuration_sha256'],
        arguments_sha256=seal(argv),
        target_commit=n['target_commit'],
        layers_per_stage=spec.invocations,
        local_tokens=spec.sequence,
        sources=sources,
        qualification_sha256=qsha,
        manifest_sha256=seal(m),
    )
    return identity, q, n, dict(qualification=qsha, owner=owner_sha, native_operands=nsha)


def slots(phase, invocations):
    """Ordered schema of the ledger, independent of GPU stream numbers. CP2 only."""
    yield -1, 'before'
    for i in range(invocations):
        if i:
            yield i, 'between'
        yield i, 'setup'
        yield i, 'post.0'
        yield i, 'partial.0'
        if phase == 'backward':
            yield i, 'correction.0'
            yield i, 'post.1'
        yield i, 'partial.1'
        if phase == 'forward':
            yield i, 'correction.0'
        yield i, 'correction.1'
        yield i, 'join'
        if phase == 'forward':
            yield i, 'finish'
    yield invocations, 'after'


def endpoints(phase, role):
    if role.startswith('issue.'):
        return ['host_enqueue', 'host_enqueue', 'issuing_host', 'before_wait']
    slot = 1 if phase == 'forward' and role in ('partial.1', 'correction.1') else 0
    return ['device_eligibility', 'completion', f'compute_lane_{slot}', 'wait_free']


def schema(phase, n):
    return [
        [i, priced, *endpoints(phase, priced)]
        for i, role in slots(phase, n)
        for priced in (
            ['issue.' + role] if role.startswith('post.') or role == 'join' else ['issue.' + role, role]
        )
    ]


def transport_key(members, src, dst, size, primitive):
    return (tuple(members), src, dst, size, primitive)


@dataclass
class ReadinessBudget:
    cells: dict
    source_drift: dict
    lane_regime: dict
    transport: dict
    domain: str
    sensitivity_lane: str | None = None

    def service(self, edge):
        row = edge.send.launch
        key = transport_key(
            row['group_ranks'], edge.send.rank, edge.recv.rank, row['payload_bytes'], row['primitive']
        )
        need(key in self.transport, f'no separate service measurement for {key}')
        return self.transport[key]

    def bind_strategy(self, strategy, *, lane_alternative=None):
        need(self.sensitivity_lane in (None, lane_alternative), 'sensitivity requires the same explicit lane alternative')
        return replace(
            strategy,
            roles=readiness_roles,
            build=partial(
                strategy.build,
                readiness=True,
                transport_service=self.service,
                **scheduler_constraints(self.lane_regime, lane_alternative),
            ),
        )


def transport_statistics(spec, report, *, stratum=None):
    from cp_p2p_protocol import A, B, service_interval, simultaneous

    need(
        report.get('basis') == 'both_posts_effective_to_usable_release'
        and report.get('accounting') == DIRECTED,
        'transport requires separate service trials; an inclusive exchange span is not transport service',
    )
    keys = {
        transport_key(
            spec.members(r),
            r,
            spec.members(r)[1 - spec.members(r).index(r)],
            spec.elements * 2,
            'batch_isend_irecv',
        )
        for r in range(spec.case.world)
    }
    values = defaultdict(list)
    waves = defaultdict(list)
    rows = report['trials']

    def label(r):
        need('regime' not in r or r.get('stratum', r['regime']) == r['regime'], 'conflicting transport strata')
        return r.get('stratum', r.get('regime', 'legacy'))

    strata = {label(r) for r in rows}
    need(rows, 'no transport trials')
    if 'selected_stratum' in report:
        need(
            report['selected_stratum'] in (A, B) and stratum in (None, report['selected_stratum']),
            'conflicting selected stratum',
        )
        stratum = report['selected_stratum']
    need(
        all(r.get('grouped_completion') is False for r in rows) and strata <= {'legacy', A, B},
        'grouped completion or unknown stratum cannot price directed service',
    )
    need(stratum is not None or len(strata) == 1, 'mixed contention strata require explicit selection')
    selected = stratum if stratum is not None else next(iter(strata))
    need(selected in strata and not ('legacy' in strata and len(strata) > 1), 'unregistered transport stratum')
    for row in rows:
        if label(row) != selected:
            continue
        key = transport_key(row['group'], row['src'], row['dst'], row['bytes'], row['primitive'])
        need(key in keys, 'transport group, direction, extent or primitive differs')
        need(
            row.get('clock') == 'common_aligned_ns'
            and row.get('end') == 'usable_release'
            and row.get('start') == 'effective_posts'
            and row.get('grouped_completion') is False,
            'transport must identify directed usable release and both effective posts on one clock',
        )
        if selected != 'legacy':
            stats = service_interval(
                row['post_bounds_ns'],
                row['release_bounds_ns'],
                duration=row.get('duration_ns'),
                error=row.get('error_ns'),
            )
            need(
                all(row.get(k, stats[k]) == stats[k] for k in ('lower_ns', 'upper_ns')),
                'exported service interval differs from effective posts and release',
            )
            # An exporter may declare extra error beyond clock/endpoint uncertainty.
            d, e = stats['duration_ns'], stats['error_ns']
            stats.update(lower_ns=min(stats['lower_ns'], d - e), upper_ns=max(stats['upper_ns'], d + e))
            if selected == B:
                need(integer(row.get('wave_id')), 'missing wave identity')
                waves[row['wave_id']].append(dict(row, stratum=selected))
        else:
            need(
                set(row)
                == {
                    'group',
                    'src',
                    'dst',
                    'bytes',
                    'primitive',
                    'clock',
                    'start',
                    'end',
                    'grouped_completion',
                    'posts_ns',
                    'release_ns',
                    'alignment_error_ns',
                }
                and spec.case.name != 'dense_te_cp2_s4096_pp4_det',
                'unlabelled or unknown transport trial schema',
            )
            posts, end = row['posts_ns'], row['release_ns']
            need(
                len(posts) == 2 and all(map(integer, posts)) and integer(end) and end > max(posts),
                'invalid link trial times',
            )
            d, e = end - max(posts), row.get('alignment_error_ns')
            need(integer(e) and 0 <= e < d, 'transport clock uncertainty spans the service interval')
            stats = dict(lower_ns=d - e, duration_ns=d, upper_ns=d + e, error_ns=e)
        values[key].append(dict(raw=row, **stats))
    for wave in waves.values():
        simultaneous(wave, B)
    need(values.keys() == keys, 'missing separate transport service measurement for a directed transfer')
    result = {}
    for key, trials in values.items():
        ds = [t['duration_ns'] / 1e6 for t in trials]
        result[key] = dict(
            stratum=selected,
            trials=trials,
            min_ms=min(ds),
            median_ms=median(ds),
            max_ms=max(ds),
            lower_ms=min(t['lower_ns'] for t in trials) / 1e6,
            upper_ms=max(t['upper_ns'] for t in trials) / 1e6,
        )
    return result


def transport_trials(spec, report, *, stratum=None):
    return {k: v['median_ms'] for k, v in transport_statistics(spec, report, stratum=stratum).items()}


def scheduler_constraints(regime, lane_alternative=None):
    if regime.get('format') == PEER_FORMAT:
        need(all(type(v) is bool for v in regime['peer_holds'].values()), 'unresolved post or host hold')
        if regime['policy'] is None:
            need(lane_alternative is not None, 'unresolved lane arbitration; name a sensitivity alternative')
            need(not regime['serial_sum_falsified'] or lane_alternative == ForwardLanes.INDEPENDENT.value,
                 'serial sum falsified by measured kernels')
            regime = dict(regime, policy=ForwardLanes(lane_alternative).value)
        else:
            need(lane_alternative in (None, regime['policy']), 'alternative contradicts observed lane policy')
        need(not regime['ordered_lane_falsified'] or regime['policy'] != ForwardLanes.ORDERED.value,
             'issue order falsified by observed ready stream')
    return forward_execution(regime)


def require_policy_plan(w):
    need(w['plan'].get('purpose') == PURPOSE and w['plan'].get('registered_policy_eligible', True) is True,
         'policy requires a decision capture with frozen registered parameters')


def interval_peer_report(witness):
    """The raw rows *are* the policy inputs. Preserve their errors, types, gaps and repeated triples."""
    from report_late_peer import INTERVAL_READER, replay
    need(witness['reader'] == INTERVAL_READER, 'historical witness lacks interval calibration')
    require_policy_plan(witness)
    replay(witness)
    return dict(format=PEER_FORMAT, witness=witness)


def checked_forbidden(values):
    need(isinstance(values, (list, tuple, set, frozenset)) and
         all(isinstance(v, str) and v and v == v.strip() for v in values),
         'invalid forbidden inventory: expected a collection of nonempty, trimmed strings')
    return frozenset(values)


def interval_policy(spec, report, *, forbidden=()):
    from late_peer_plan import CONDITIONS
    from late_peer_profile import checked_mixed_row
    from report_late_peer import INTERVAL_READER, replay
    forbidden = checked_forbidden(forbidden)
    w = report['witness']
    need(w['reader'] == INTERVAL_READER and w['plan']['case'] == spec.case.name, 'foreign peer witness or version')
    require_policy_plan(w)
    verdicts = replay(w, exclusions={'excluded': sorted(forbidden)} if forbidden else None)
    need(set(verdicts) == {str(r) for r in range(spec.case.world)}, 'incomplete interval policy ranks')
    endpoints = {(rank,r['slot']):checked_mixed_row(r) for rank,data in w['ranks'].items() for r in data['invocations']}
    pairs = {t['slot']: (str(t['receiver']), str(t['peer'])) for t in w['plan']['trials']}
    trials = []
    admissible = True
    for rank,data in verdicts.items():
        need(len(data['trials']) >= 2, 'missing repeated native controls')
        for trial in data['trials']:
            trials.append(trial)
            admissible &= trial['reason'] is None
            for name,slot in zip(CONDITIONS,trial['slots']):
                if name == 'late-peer':
                    continue
                for member in pairs[slot]:
                    r = endpoints.get((member,slot), {})
                    c = r.get('calibration')
                    if 'unresolved' in r or not isinstance(c, dict) or type(c.get('host_gpu_error_ns')) is not int:
                        admissible = False
                    else:
                        # Formal early-release control. A straddle is not an early control.
                        admissible &= r['completion']['upper'] + 2*c['host_gpu_error_ns'] < r['drain']['start']
    def common(key):
        values = {t[key] for t in trials}
        return values.pop() if admissible and len(values)==1 else None
    falsified = any(rank['serial_sum_falsified'] for rank in verdicts.values())
    return dict(format=PEER_FORMAT, witness_sha256=w['witness_sha256'],
                serial_sum_falsified=falsified, serial_policy_qualified=False,
                ordered_lane_falsified=any(t.get('lane_observation') == 'ready-stream' for t in trials),
                controls_admissible=admissible,
                policy=common('lane'),
                peer_holds=dict(partial_start=common('post_hold'), drain_return=common('host_hold')))


def policy(spec, report, *, forbidden=()):
    """A delayed peer separates stream arbitration and host blocking; sham must reproduce baseline."""
    forbidden = checked_forbidden(forbidden)
    if 'format' in report:
        need(report['format'] == PEER_FORMAT, 'unsupported peer control format')
        return interval_policy(spec, report, forbidden=forbidden)
    need(not spec.case.attention_deterministic, 'deterministic case requires typed interval peer controls')
    policies = set()
    rows = report['ranks']
    need([r['rank'] for r in rows] == list(range(spec.case.world)), 'incomplete peer policy controls')
    for row in rows:
        observed = []
        for condition in ('baseline', 'sham', 'delayed'):
            t = row[condition]
            release, drain, returned = (t[k] for k in ('release_ns', 'drain_ns', 'return_ns'))
            local, remote, corr = [pair(t[k], k) for k in ('partial0_ns', 'partial1_ns', 'correction0_ns')]
            issue = t['correction_issue_ns']
            need(
                all(map(integer, (release, drain, returned, issue)))
                and drain <= returned <= issue <= corr[0]
                and release <= remote[0]
                and local[1] <= corr[0],
                'invalid peer control clock or dependency',
            )
            if condition != 'delayed':
                need(release <= drain, 'baseline/sham peer was late')
                observed.append([b - a for a, b in (local, remote, corr)] + [returned - drain])
                continue
            need(
                release > drain + max(observed[0]) and (local[1] < release or release <= local[0]),
                'delayed peer does not distinguish hold at partial start',
            )
            host = returned >= release
            if min(remote[1], corr[1]) > max(remote[0], corr[0]):
                lanes = ForwardLanes.INDEPENDENT
            elif issue < release and corr[1] < release:
                lanes = ForwardLanes.READY
            else:
                need(
                    issue < release <= remote[0] and remote[1] <= corr[0],
                    'unresolved lane arbitration under late peer',
                )
                lanes = ForwardLanes.ORDERED
            policies.add((lanes.value, release <= local[0], host))
        need(
            all(abs(a - b) <= max(1, a * timing_protocol()['compute_error_limit']) for a, b in zip(*observed)),
            'sham differs from baseline peer control',
        )
    need(len(policies) == 1, 'mixed lane or peer hold policies')
    lanes, partial_hold, host_hold = policies.pop()
    return dict(policy=lanes, peer_holds=dict(partial_start=partial_hold, drain_return=host_hold))


def observations(parent, phase, spec, columns, preload_end, uncertainty):
    entry, end = pair(parent['parent_ns'], 'parent')
    need(preload_end <= entry, 'preload or validation entered local work')
    rounds = [(i, b) for i in range(spec.invocations) for b in range(len(spec.rounds[phase]))]
    restores = parent['restores']
    need([r[:2] for r in restores] == [list(k) for k in rounds], 'missing or foreign restore invocation/round')
    cuts = [pair(r[2:], 'restore') for r in restores]
    need(
        all(preload_end <= a < b <= end and not (a < entry < b) for a, b in cuts)
        and all(a[1] <= b[0] for a, b in zip(cuts, cuts[1:])),
        'restore/exclusion intervals overlap or cross parent entry',
    )

    def elapsed(t):
        need(integer(t) and entry <= t <= end, 'boundary outside parent or not integer nanoseconds')
        return t - entry - sum(min(t, b) - a for a, b in cuts if entry <= a < t)

    readings = parent['intervals_ns']
    need(len(readings) == len(columns), 'missing local action boundary intervals')
    previous_issue = 0
    values = []
    boundaries = {}
    lane_end = {}
    for (inv, role, _, _, owner, _), times in zip(columns, readings):
        a, b = pair(times, role)
        start, stop = elapsed(a), elapsed(b)
        need(not any(a < y and x < b for x, y in cuts), 'restore became local work at ' + role)
        if role.startswith('issue.'):
            need(start == previous_issue, 'non-contiguous wait-free host enqueue boundaries at ' + role)
            previous_issue = stop
        else:
            need(
                start + uncertainty >= boundaries[inv, 'issue.' + role][1]
                and start + uncertainty >= lane_end.get(owner, 0),
                'device boundary precedes submission or own stream at ' + role,
            )
            lane_end[owner] = stop
        boundaries[inv, role] = (start, stop)
        values.append((role, (stop - start) / 1e6))
    actions = parent['actions_ns']
    need(len(actions) == len(rounds), 'missing held post/consumer first-use/join evidence')
    markers = []
    for (i, b), (_, restored), obs in zip(rounds, cuts, actions):
        need(len(obs) == 4, 'missing post, pre-wait eligibility, consumer first use or join endpoint')
        post, local, use, join = map(elapsed, obs)
        need(
            restored + uncertainty <= obs[1] <= obs[2] + uncertainty,
            'restore must precede uncensored local consumer eligibility',
        )
        # A first use *after* a wait cannot identify what the local clock did during it.
        need(
            abs(local - use) <= uncertainty,
            'consumer first use censored by a wait; local readiness is not identified',
        )
        need(post <= use <= join, 'reversed post/first use/join')
        consumer = 'partial.1' if phase == 'forward' else f'correction.{b}'
        need(
            abs(use - boundaries[i, consumer][0]) <= uncertainty
            and post + uncertainty >= boundaries[i, f'issue.post.{b}'][1]
            and join + uncertainty >= max(boundaries[i, f'correction.{lane}'][1] for lane in (0, 1)),
            'post, first use or join disconnected from local clock boundaries',
        )
        markers.extend((post, use, join))
    markers.append(elapsed(end))
    return values, markers


def project(rank, phase, spec, cells, regime, *, lane_alternative=None):
    """Run the same submission/stream graph against already-present data (no native release)."""
    from types import SimpleNamespace

    graph = AttentionGraph(
        'held',
        {rank: SimpleNamespace(cmd_uid='held', attention_phase=phase)},
        lambda r, role: cells[cell_key(*divmod(r, spec.case.cp), phase, role)],
    )
    graph.arrivals[rank] = 0.0

    def available(g, suffix, uses, exchanges):
        return {rank: []}, {rank: []}

    inv = {i: dict.fromkeys(range(len(spec.rounds[phase])), True) for i in range(spec.invocations)}
    p2p_attention(graph, phase, inv, degree=2, post=available, readiness=True, **scheduler_constraints(regime,lane_alternative))
    graph.schedule(None, None)
    values = []
    for i, turns in inv.items():
        prefix = f'held/r{rank}/inv{i}'
        for b in turns:
            post = graph.nodes[f'{prefix}/block{b}/first_use']['finish_ms']
            first = 'block1/partial_attention' if phase == 'forward' else f'block{b}/correction'
            values.extend(
                [post, graph.nodes[f'{prefix}/{first}']['ready_ms'], graph.nodes[f'{prefix}/join']['finish_ms']]
            )
    values.append(graph.nodes[graph.joins[rank]]['finish_ms'])
    return [ms * 1e6 for ms in values]


def evaluate(case, references, qualification, domain, forbidden=(), *, lane_alternative=None):
    forbidden = checked_forbidden(forbidden)
    need(domain in DOMAINS, 'unknown execution domain')
    training, held = budget_windows(case)
    need((list(training), list(held)) == (list(range(5, 10)), list(range(10, 15))), 'price window changed')
    spec = protocol(case)
    identity, qualified, native, operands = released(case, qualification)
    need(
        set(references) == {'local', 'strict', 'transport', 'policy'} and references.get('transport'),
        'separate transport service measurement required alongside local, strict and policy evidence',
    )
    runs = {}
    evidence = {}
    environment = None

    def read(ref, label, purpose=None):
        nonlocal environment
        need(isinstance(ref, dict) and set(ref) == {'path', 'sha256'}, 'missing content binding for ' + label)
        if purpose:
            need(ref['sha256'] not in forbidden, 'native acceptance data among ' + label + ' inputs')
        checksum, row = raw_json(ref['path'])
        need(checksum == ref['sha256'], 'changed input bytes: ' + label)
        evidence[label] = checksum
        if purpose:
            fields = {
                'identity',
                'input_sha256',
                'run',
                'repetition',
                'purpose',
                'domain',
                'pilot_steps',
                'environment',
                'instrument',
            }
            fields |= {
                'qualified-wait-free-replay': {
                    'rank',
                    'strict_sha256',
                    'clock',
                    'endpoints',
                    'action_endpoints',
                    'mode',
                    'recording',
                    'validation',
                    'clock_error_ns',
                    'resolution_ns',
                    'steps',
                },
                'non-acceptance-peer-control': {'ranks'},
                'directed-link-calibration': {'basis', 'accounting', 'trials'},
            }[purpose]
            run = row.get('run')
            need(
                isinstance(run, str) and run and run == run.strip() and all(run != identity[0] for identity in runs.values()),
                'missing or reused run identity',
            )
            need(run not in forbidden, 'native acceptance run identity in ' + label)
            shared_reader = False
            if purpose == 'non-acceptance-peer-control' and row.get('format') == PEER_FORMAT:
                fields = (fields - {'ranks'}) | {'format', 'witness'}
                w = row['witness']
                need(w['plan']['run'] == row['run'], 'foreign peer run')
                need(row['instrument']['sha256'] == w['reader_source_sha256']['report_late_peer.py'],
                     'peer instrument does not match the sealed witness reader')
                reader = Path(__file__).with_name('report_late_peer.py').resolve()
                reader_sha = row['instrument']['sha256']
                pins = [(Path(k), v) for k,v in w['plan'].get('source_sha256', {}).items()
                        if Path(k).name == reader.name]
                need(len(pins) == 1 and pins[0][0].parts[-4:] == ('tests','integration','megatron_fidelity',reader.name)
                     and row['instrument']['path'] in (str(pins[0][0]), str(reader)) and pins[0][1] == reader_sha == digest(reader), 'unbound measuring instrument in policy')
                shared_reader = True
                for rank in w['ranks']:
                    measured = witness_environment(w,rank)
                    need(all(row['environment'].get(k)==v for k,v in measured.items()),
                         'requested execution environment differs from measured peer witness')
            if purpose == 'directed-link-calibration' and 'selected_stratum' in row:
                fields.add('selected_stratum')
            need(set(row) == fields, 'unknown measurement field or unbound input lineage in ' + label)
            instrument = row['instrument']
            need(
                isinstance(instrument, dict)
                and set(instrument) == {'path', 'sha256'}
                and (
                    instrument['sha256'] not in forbidden or instrument['sha256'] in identity['sources'].values() or shared_reader
                ),
                'unbound measuring instrument in ' + label,
            )
            need(shared_reader or digest(instrument['path']) == instrument['sha256'], 'changed measuring instrument in ' + label)
            evidence[label + '/instrument'] = instrument['sha256']
            need(row.get('purpose') == purpose, 'native acceptance or foreign run purpose in ' + label)
            need(row.get('pilot_steps', 1) is None, 'pilot cannot supply ' + label)
            need(row.get('domain') == domain, 'CPU contract evidence cannot price native acceptance')
            need(row.get('identity') == identity, 'foreign operands, workload or sources in ' + label)
            # Raw observations only. No opaque fitted-price, acceptance, or prior-budget parent.
            need(row.get('input_sha256') == operands, 'foreign or acceptance-derived input lineage in ' + label)
            need(integer(row['repetition']) and row['repetition'] >= 0, 'missing measurement repetition')
            runs[label] = [run, row['repetition']]
            env = row.get('environment', {})
            fields = (
                'device',
                'topology',
                'torch',
                'te',
                'backend',
                'layout',
                'connections',
                'blocking_wait',
                'stream_priorities',
                'host_placement',
                'threads',
                'driver',
            )
            need(
                set(env) == (set(fields) | H800_NCCL_FIELDS if domain == 'H800_SXM' else set(fields))
                and all(isinstance(env[k], str) and env[k].strip() for k in env)
                and (env['backend'].isdecimal() or env['backend'] in ('flash2', 'flash3', 'flash4'))
                and env['layout'] in ('sbhd', 'bshd')
                and env['device'] == domain
                and (domain != 'H800_SXM' or env['torch'] == native['torch'] and
                     env['nccl_options_blocking'] in ('0','1','-2147483648') and re.fullmatch('[a-f0-9]{64}', env['nccl_sha256'])),
                'unresolved backend, layout or execution environment',
            )
            need(environment in (None, env), 'mixed execution environments')
            environment = env
        return row

    link = transport_trials(spec, read(references['transport'], 'transport', 'directed-link-calibration'))
    regime = policy(spec, read(references['policy'], 'policy', 'non-acceptance-peer-control'), forbidden=forbidden)
    if lane_alternative is not None:
        need(regime.get('format')==PEER_FORMAT and regime['policy'] is None, 'alternative requires unresolved typed lanes')
        scheduler_constraints(regime,lane_alternative)
    train = defaultdict(list)
    holdouts = []
    strict_refs = references['strict']
    locals_ = references['local']
    need(len(strict_refs) == len(locals_) == case.world, 'missing or duplicate rank evidence')
    schemas = {p: schema(p, spec.invocations) for p in spec.rounds}
    for rank, (sref, ref) in enumerate(zip(strict_refs, locals_)):
        strict = read(sref, f'strict/{rank}')
        # Ordinary strict reports retain the original publication path; match the bytes.
        names = [name for name, d in strict['source_sha256'].items() if d == qualification]
        need(len(names) == 1, 'strict replay used foreign operands')
        binding = rank_binding(case, rank, qualified, names[0], qualification, native['ranks'][rank])
        strict_content(case, rank, strict, binding)
        ledger = read(ref, f'local/{rank}', 'qualified-wait-free-replay')
        need(
            ledger.get('rank') == rank and ledger.get('strict_sha256') == sref['sha256'],
            'missing matched strict replay',
        )
        need(
            ledger.get('clock') == CLOCK
            and ledger.get('endpoints') == schemas
            and ledger.get('action_endpoints')
            == ['effective_post', 'device_eligibility_before_wait', 'consumer_first_use', 'join']
            and ledger.get('mode') == 'wait-free/pre-restored-or-excluded',
            'censored or wrong local readiness clock/endpoints',
        )
        need(
            ledger.get('recording') == 'separate-native-operands' and ledger.get('validation') == 'before-step',
            'recording or validation became local work',
        )
        error = ledger.get('clock_error_ns')
        resolution = ledger.get('resolution_ns')
        need(integer(error) and error >= 0 and integer(resolution) and resolution > 0, 'invalid clock uncertainty')
        steps = ledger['steps']
        need(
            [s['ordinal'] for s in steps] == list(training) + list(held),
            'missing pooling or held-out evidence for rank ' + str(rank),
        )
        previous_end = None
        for step in steps:
            ordinal = step['ordinal']
            need(
                step['inventory'] == binding['context_steps'][ordinal],
                'foreign operand inventory or incomplete exhaustion',
            )
            a, b = pair(step['preload_ns'], 'preload')
            c, d = pair(step['validation_ns'], 'validation')
            need(
                a <= b <= c <= d and (previous_end is None or previous_end <= a),
                'reused step clock or preload/validation order',
            )
            parents = step['parents']
            need(
                sorted((p['phase'], p['mb']) for p in parents)
                == sorted((p, mb) for p in spec.rounds for mb in range(case.microbatches)),
                'missing or duplicate rank/step/phase/microbatch evidence',
            )
            intervals = sorted(pair(p['parent_ns'], 'parent') for p in parents)
            need(all(x[1] <= y[0] for x, y in zip(intervals, intervals[1:])), 'overlapping parent clocks')
            previous_end = intervals[-1][1]
            for p in parents:
                phase = p['phase']
                values, markers = observations(p, phase, spec, schemas[phase], d, error + resolution)
                if ordinal in training:
                    for role, ms in values:
                        train[cell_key(*divmod(rank, case.cp), phase, role)].append(ms)
                else:
                    holdouts.append((rank, ordinal, phase, p['mb'], markers, error + resolution))
    need(
        len({evidence[f'local/{r}/instrument'] for r in range(case.world)}) == 1,
        'mixed local measuring instruments',
    )
    cells = {k: median(v) for k, v in train.items()}
    # Selection is finished. Held-out data may veto but never change a price or policy.
    predicted = {}
    comparisons = []
    for rank, ordinal, phase, mb, observed, uncertainty in holdouts:
        key = rank, phase
        if key not in predicted:
            predicted[key] = project(rank, phase, spec, cells, regime, lane_alternative=lane_alternative)
        deviation = max(abs(a - b) for a, b in zip(observed, predicted[key], strict=True))
        limit = observed[-1] * timing_protocol()['compute_error_limit']
        need(
            deviation + uncertainty <= limit,
            f'held-out post/first use/join/parent veto r{rank} step{ordinal} {phase} mb{mb}',
        )
        comparisons.append([rank, ordinal, phase, mb, deviation, uncertainty])
    summary = dict(
        format=FORMAT,
        basis=BASIS,
        case=case.name,
        pilot_steps=None,
        synthetic_fixture=domain == 'cpu-contract',
        transferable=True,
        domain=domain,
        qualification_sha256=qualification,
        identity=identity,
        operand_release=operands,
        environment=environment,
        inputs=references,
        runs=runs,
        accounting=DIRECTED,
        clock=CLOCK,
        held_limit_fraction=timing_protocol()['compute_error_limit'],
        training_steps=list(training),
        held_steps=list(held),
        estimator='median ms per rank/phase/action occurrence; held-out veto only',
        cells=cells,
        lane_regime=regime,
        directed_service_ms=[[list(g), s, d, n, p, v] for (g, s, d, n, p), v in sorted(link.items())],
        held_comparisons=comparisons,
    )
    if lane_alternative is not None:
        summary.update(sensitivity_lane=ForwardLanes(lane_alternative).value,transferable=False)
    return summary, ReadinessBudget(cells, {}, regime, link, domain, lane_alternative)


def freeze(case, paths, output, *, qualification, domain='H800_SXM', forbidden=(), lane_alternative=None):
    forbidden = checked_forbidden(forbidden)
    def ref(path):
        return dict(path=str(Path(path).resolve()), sha256=digest(path))

    need(paths.get('transport'), 'separate transport service measurement required')
    refs = {k: [ref(p) for p in v] if k in ('strict', 'local') else ref(v) for k, v in paths.items()}
    artifact, _ = evaluate(case, refs, qualification, domain, forbidden,lane_alternative=lane_alternative)
    with Path(output).open('x') as f:
        print(json.dumps(artifact, separators=(',', ':'), allow_nan=False), file=f)
    return digest(output)


def read(case, artifact, qualification, forbidden, domain, *, lane_alternative=None):
    forbidden = checked_forbidden(forbidden)
    need(artifact.get('sensitivity_lane')==lane_alternative, 'sensitivity requires the same explicit lane alternative')
    need(artifact.get('format') == FORMAT, 'unknown price format; qualified local readiness required')
    need(
        artifact.get('basis') == BASIS and 'node_statistic' not in artifact,
        'union or relabelled content lacks wait-free local boundaries',
    )
    need(artifact.get('case') == case.name, 'price belongs to another case')
    need(artifact.get('domain') == domain, 'CPU contract evidence cannot price native acceptance')
    need(
        artifact.get('held_steps') == list(range(10, 15)) and artifact.get('held_comparisons'),
        'missing held-out evidence',
    )
    result, bound = evaluate(case, artifact['inputs'], qualification, domain, forbidden,lane_alternative=lane_alternative)
    need(result == artifact, 'stored price, identity or held-out evidence does not reproduce')
    return bound


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--qualification-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--forbidden', type=Path, help='JSON array of forbidden acquisition IDs and digests')
    parser.add_argument('--lane-alternative',choices=[v.value for v in ForwardLanes])
    args = parser.parse_args()
    print(
        freeze(
            get_case(args.case),
            json.loads(args.index.read_bytes()),
            args.output,
            qualification=args.qualification_sha256, lane_alternative=args.lane_alternative,
            forbidden=json.loads(args.forbidden.read_bytes()) if args.forbidden else (),
        )
    )
