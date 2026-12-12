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
from context_operands import protocol, rank_binding, require_owner_release, seal, source_paths
from src.core.context_attention import AttentionGraph, ForwardLanes, cell_key, p2p_attention, readiness_roles
from target_dense_timing_matrix import PYTHON, TARGET
from target_timing_cases import ACCEPTANCE_CONTRACTS, ROOT, get_case, training_arguments
from target_timing_release import strict_content

FORMAT = 'qualified-cp-local-readiness-v1'
BASIS = 'wait-free local elapsed increments; transport after both effective posts'
CLOCK = 'aligned rank-local elapsed nanoseconds'
DIRECTED = 'one charge per matched directed transfer'
PEER_FORMAT = 'typed-work-peer-control-v2'
H800_NCCL_FIELDS = {'torch_commit','cuda','high_priority','nccl_sha256','nccl_build','nccl_runtime','nccl_transport','nccl_options_blocking'}
DOMAINS = ('H800_SXM', 'cpu-contract')
EMPIRICAL_FORMAT = 'empirical-cp-readiness-v1'
EMPIRICAL_INPUT = 'empirical-action-observations-v1'
EMPIRICAL_LOCAL_RAW = 'empirical-local-cpu-observations-v1'
EMPIRICAL_TRANSPORT_RAW = 'empirical-transport-cpu-observations-v1'
EMPIRICAL_LOCAL_H800_RAW = 'empirical-local-h800-observations-v1'
EMPIRICAL_TRANSPORT_H800_RAW = 'empirical-transport-h800-observations-v1'
EMPIRICAL_RAW_FORMATS = {
    'cpu-contract': {
        'local': EMPIRICAL_LOCAL_RAW,
        'transport': EMPIRICAL_TRANSPORT_RAW,
        'transport_primitive': 'cpu-byte-copy',
        'transport_owner_format': 'cpu-transport-owner-v1',
    },
    'H800_SXM': {
        'local': EMPIRICAL_LOCAL_H800_RAW,
        'transport': EMPIRICAL_TRANSPORT_H800_RAW,
        'transport_primitive': 'batch_isend_irecv',
        'transport_owner_format': 'h800-transport-owner-v1',
    },
}
EMPIRICAL_BASIS = 'separate measured work and host issue intervals; assumed graph composition'
EMPIRICAL_ASSUMPTIONS = {
    'status': 'ASSUMED',
    'work': 'role active union is graph service, not an inclusive elapsed span',
    'host': 'each measured host segment is charged once to its named issue action',
    'composition': 'semantic dependencies connect separate clocks; no physical alignment asserted',
    'transport': 'selected directed timestamp duration is graph service after both model posts',
    'unmodelled': 'post residual and traffic discrepancy are not priced; uncertainty remains unknown',
}
EMPIRICAL_CLOCKS = {
    'cpu-contract': {'host': 'perf_counter_ns', 'device': 'thread_time_ns', 'transport': 'perf_counter_ns'},
    'H800_SXM': {'host': 'perf_counter_ns', 'device': 'cuda-event-relative-ns', 'transport': 'nsys-device-ns'},
}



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
    nsha, n = raw_json(files['native_business'])
    require_owner_release(case, owner, 'all', native_business_sha=nsha)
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
    candidates: dict | None = None

    def for_candidate(self, name):
        need(self.candidates is not None and name in self.candidates, 'undeclared empirical candidate')
        return self.candidates[name]

    def service(self, edge):
        row = edge.send.launch
        key = transport_key(
            row['group_ranks'], edge.send.rank, edge.recv.rank, row['payload_bytes'], row['primitive']
        )
        need(key in self.transport, f'no separate service measurement for {key}')
        return self.transport[key]

    def bind_strategy(self, strategy, *, lane_alternative=None):
        need(not self.candidates or len(self.candidates) == 1, 'select each declared empirical candidate explicitly')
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


def empirical_identity(identity):
    """Fresh reader pins never expand a historical operand producer's inventory."""
    h = Path(__file__).parent
    return dict(identity, sources=identity['sources'] | {
        name: digest(h / name) for name in ('target_timing_cases.py', 'analyze_target_dense_q6.py', 'context_budget.py')
    })


def empirical_declaration(case, identity, operands, domain, environment, policies, acceptance_runs):
    """Declare before acquisition; each raw acquisition must bind these exact bytes."""
    need(case.acceptance_contract in ACCEPTANCE_CONTRACTS, 'unknown acceptance contract')
    need(domain in DOMAINS and case.cp == 2 and case == get_case(case.name), 'wrong empirical price case or domain')
    train, held = budget_windows(case)
    return dict(
        format='empirical-method-v1', contract=case.acceptance_contract,
        contract_definition=ACCEPTANCE_CONTRACTS[case.acceptance_contract], case=case.name,
        identity=identity, operand_release=operands, domain=domain, environment=environment,
        clocks=EMPIRICAL_CLOCKS[domain], units='ns', protocol=timing_protocol(),
        training_steps=list(train), held_steps=list(held), ranks=list(range(case.world)),
        phases=list(protocol(case).rounds), policies=policies, assumptions=EMPIRICAL_ASSUMPTIONS,
        estimator='median per rank/phase/action over repetitions and ordinals5-9; no trimming',
        holdout='each rank/repetition/ordinal10-14/phase: median over microbatches; host and work errors <=5% of observed host+work; retain every sample error',
        transport_strata=['isolated', 'simultaneous-four-pair'], selected_stratum='simultaneous-four-pair',
        acceptance_runs=acceptance_runs,
        physical_observations=dict(cross_clock_error_ns=None, lane=None,
                                   peer_holds=dict(partial_start=None, drain_return=None), sensitivity_width=None),
    )


def empirical_parent(parent, phase, spec):
    """Reconstruct only within-clock durations. Never subtract a host from a device timestamp."""
    need(set(parent) == {'phase', 'mb', 'host_ns', 'device_ns', 'host_actions', 'device_actions', 'restores'},
         'unknown empirical parent fields or missing action inventory')
    host = pair(parent['host_ns'], 'host parent')
    device = pair(parent['device_ns'], 'device parent')
    host_inventory, work_inventory = empirical_action_inventory(phase, spec.invocations)
    issues = [(i, r) for i, r in host_inventory]
    required_work = {(i, r) for i, r, _ in work_inventory if r not in ('before', 'between', 'after')}
    allowed_work = {(i, r) for i, r, _ in work_inventory}
    need([(r[0], r[1]) for r in parent['host_actions']] == issues, 'missing or duplicate host action')
    device_keys = [(r[0], r[1]) for r in parent['device_actions']]
    need(len(device_keys) == len(set(device_keys)) and required_work <= set(device_keys)
         and set(device_keys) <= allowed_work, 'missing, duplicate or nonexistent device role')
    work = [row for row in work_inventory if (row[0], row[1]) in set(device_keys)]
    values = []
    previous = host[0]
    for i, role, start, stop in parent['host_actions']:
        pair([start, stop], role)
        need(start == previous and stop <= host[1], 'unmeasured host gap or action outside host parent')
        values.append((role, (stop - start) / 1e6))
        previous = stop
    need(previous == host[1], 'unmeasured trailing host gap')
    lanes = {}
    starts = {}
    for (i, role, lane), (_, _, intervals) in zip(work, parent['device_actions']):
        need(intervals, 'missing measured device activity')
        intervals = [pair(v, role) for v in intervals]
        need(all(device[0] <= a < b <= device[1] for a, b in intervals)
             and all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])),
             'invalid within-domain role activity')
        need(intervals[0][0] >= lanes.get(lane, device[0]), 'device stream roles overlap')
        lanes[lane] = intervals[-1][1]
        starts[i, role] = intervals[0][0]
        values.append((role, sum(b - a for a, b in intervals) / 1e6))
    expected = [(i, b) for i in range(spec.invocations) for b in range(len(spec.rounds[phase]))]
    need([(r[0], r[1]) for r in parent['restores']] == expected, 'missing qualified restore/first-use evidence')
    for i, b, start, stop, use in parent['restores']:
        pair([start, stop], 'device restore')
        consumer = 'partial.1' if phase == 'forward' else f'correction.{b}'
        need(integer(use) and stop <= device[0] <= use == starts[i, consumer],
             'restore must precede device work and measured first use')
    return values


def empirical_action_inventory(phase, invocations):
    """Map edge activity to the invocation that owns it in context_budget_analysis."""
    from context_budget_analysis import role_at

    def owner_invocation(index, role):
        if role == 'before':
            assigned = 0
        elif role == 'after':
            assigned = invocations - 1
        else:
            assigned = index
        if role in ('before', 'between', 'after'):
            need(role_at(role, assigned, invocations),
                 f'{role} activity has no owning invocation')
        else:
            need(0 <= assigned < invocations, 'action has no owning invocation')
        return assigned

    host, work = [], []
    for index, role, _, _, lane, _ in schema(phase, invocations):
        if role.startswith('issue.'):
            action = role.removeprefix('issue.')
            host.append((owner_invocation(index, action), role))
        else:
            work.append((owner_invocation(index, role), role, lane))
    need(len(host) == len(set(host)) and len({(i, r) for i, r, _ in work}) == len(work),
         'duplicate empirical action inventory')
    return host, work


def empirical_export_parent(raw, phase, spec, *, rank, step):
    """Normalize raw CPU host brackets and context_budget_analysis-owned activities."""
    need(set(raw) == {'phase', 'mb', 'host_ns', 'device_ns', 'host_actions', 'activities', 'restores'}
         and raw['phase'] == phase, 'wrong empirical raw parent or phase')
    host_inventory, work_inventory = empirical_action_inventory(phase, spec.invocations)
    host_order = {key: index for index, key in enumerate(host_inventory)}
    work_order = {(invocation, role): index
                  for index, (invocation, role, _) in enumerate(work_inventory)}
    allowed_host = set(host_inventory)
    allowed_work = {(i, role): lane for i, role, lane in work_inventory}
    host_actions = []
    seen_host = set()
    need(isinstance(raw['host_actions'], list), 'missing empirical raw host actions')
    for row in raw['host_actions']:
        need(set(row) == {'budget_owner', 'start_ns', 'end_ns'}, 'unknown raw host action fields')
        owner = row['budget_owner']
        need(isinstance(owner, dict) and set(owner) == {'rank', 'step', 'phase', 'mb', 'invocation', 'role'}
             and integer(owner['invocation']) and isinstance(owner['role'], str)
             and (owner['rank'], owner['step'], owner['phase'], owner['mb'])
             == (rank, step, phase, raw['mb']), 'wrong empirical host action source owner')
        key = owner['invocation'], owner['role']
        need(key in allowed_host and key not in seen_host, 'missing, duplicate or foreign host action')
        pair([row['start_ns'], row['end_ns']], 'raw host action')
        need(row['start_ns'] <= row['end_ns'], 'reversed raw host action')
        seen_host.add(key)
        host_actions.append([key[0], key[1], row['start_ns'], row['end_ns']])
    host_actions.sort(key=lambda row: host_order[(row[0], row[1])])
    need([(row[0], row[1]) for row in host_actions] == host_inventory,
         'missing or duplicate host action')

    grouped = defaultdict(list)
    logical_streams = {}
    physical_streams = {}
    need(isinstance(raw['activities'], list), 'missing classified empirical activity')
    for row in raw['activities']:
        need(set(row) == {'budget_owner', 'stream', 'start_ns', 'end_ns'},
             'unknown classified activity fields')
        owner = row['budget_owner']
        need(isinstance(owner, dict) and set(owner) == {'rank', 'step', 'phase', 'mb', 'invocation', 'role'}
             and integer(owner['invocation']) and isinstance(owner['role'], str)
             and (owner['rank'], owner['step'], owner['phase'], owner['mb'])
             == (rank, step, phase, raw['mb']), 'wrong empirical activity source owner')
        key = owner['invocation'], owner['role']
        need(key in allowed_work, 'nonexistent work action in empirical activity inventory')
        interval = [row['start_ns'], row['end_ns']]
        pair(interval, 'raw device activity')
        need(interval[0] < interval[1], 'empty raw device activity')
        need(type(row['stream']) in (int, str) and row['stream'] != '', 'missing activity stream owner')
        lane = allowed_work[key]
        need(lane not in logical_streams or logical_streams[lane] == row['stream'],
             'one empirical work lane has multiple source streams')
        need(row['stream'] not in physical_streams or physical_streams[row['stream']] == lane,
             'one source stream owns multiple empirical work lanes')
        logical_streams[lane] = row['stream']
        physical_streams[row['stream']] = lane
        grouped[key].append(interval)

    required_work = {(i, role) for i, role, _ in work_inventory if role not in ('before', 'between', 'after')}
    need(required_work <= grouped.keys(), 'missing required classified work action')
    device_actions = []
    for key in sorted(grouped, key=work_order.__getitem__):
        intervals = sorted(grouped[key])
        device_actions.append([key[0], key[1], intervals])

    restores = []
    seen_restores = set()
    need(isinstance(raw['restores'], list), 'missing qualified restore/first-use evidence')
    for row in raw['restores']:
        need(set(row) == {'budget_owner', 'block', 'start_ns', 'end_ns', 'first_use_ns'},
             'unknown raw restore fields')
        owner = row['budget_owner']
        need(isinstance(owner, dict) and set(owner) == {'rank', 'step', 'phase', 'mb', 'invocation', 'role'}
             and integer(owner['invocation']) and isinstance(owner['role'], str)
             and (owner['rank'], owner['step'], owner['phase'], owner['mb'], owner['role'])
             == (rank, step, phase, raw['mb'], 'restore'), 'wrong empirical restore source owner')
        need(integer(row['block']), 'invalid qualified restore block')
        key = owner['invocation'], row['block']
        need(0 <= key[0] < spec.invocations and key[1] in range(len(spec.rounds[phase]))
             and key not in seen_restores, 'duplicate or foreign qualified restore')
        restores.append([key[0], key[1], row['start_ns'], row['end_ns'], row['first_use_ns']])
        seen_restores.add(key)
    restores.sort(key=lambda row: (row[0], row[1]))
    normalized = dict(phase=phase, mb=raw['mb'], host_ns=raw['host_ns'], device_ns=raw['device_ns'],
                     host_actions=host_actions, device_actions=device_actions, restores=restores)
    empirical_parent(normalized, phase, spec)
    return normalized


def _source_ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=digest(path))


def _read_source(ref, expected_format):
    need(isinstance(ref, dict) and set(ref) == {'path', 'sha256'}
         and isinstance(ref['path'], str) and Path(ref['path']).is_absolute()
         and isinstance(ref['sha256'], str) and re.fullmatch(r'[a-f0-9]{64}', ref['sha256']),
         'missing empirical raw source reference')
    raw = Path(ref['path']).read_bytes()
    need(sha256(raw).hexdigest() == ref['sha256'], 'changed empirical raw source')
    value = json.loads(raw)
    need(isinstance(value, dict) and value.get('format') == expected_format,
         'wrong empirical raw source format')
    return value


def _instrument(value):
    need(isinstance(value, dict) and set(value) == {'path', 'sha256'}
         and digest(value['path']) == value['sha256'], 'changed empirical measuring instrument')
    return value


def _local_from_raw(case, raw, method, method_sha, source):
    domain = method.get('domain')
    need(domain in EMPIRICAL_RAW_FORMATS, 'unknown empirical observation domain')
    need(raw.get('format') == EMPIRICAL_RAW_FORMATS[domain]['local'],
         'wrong empirical local observation format for ' + domain)
    required = {'format', 'owner', 'identity', 'domain', 'environment', 'clocks', 'run', 'repetition',
                'rank', 'strict_sha256', 'input_sha256', 'instrument', 'method_sha256', 'steps'}
    need(set(raw) == required, 'unknown or missing empirical local source fields')
    owner = raw['owner']
    expected_owner = dict(case=case.name, rank=raw['rank'], repetition=raw['repetition'], run=raw['run'],
                          method_sha256=method_sha, strict_sha256=raw['strict_sha256'],
                          qualification_sha256=method['identity']['qualification_sha256'],
                          manifest_sha256=method['identity']['manifest_sha256'])
    need(owner == expected_owner and raw['method_sha256'] == method_sha,
         'wrong empirical local source owner or method')
    need(raw['identity'] == method['identity'] and raw['domain'] == method['domain']
         and raw['environment'] == method['environment'] and raw['clocks'] == method['clocks'],
         'wrong empirical local identity, environment or clock domains')
    need(raw['domain'] == domain and raw['clocks'] == EMPIRICAL_CLOCKS[domain],
         'empirical observation clocks do not match the declared domain')
    need(integer(raw['rank']) and raw['rank'] in range(case.world)
         and integer(raw['repetition']) and raw['repetition'] in range(timing_protocol()['repetitions'])
         and isinstance(raw['run'], str) and raw['run'], 'invalid empirical local owner coordinates')
    instrument = _instrument(raw['instrument'])
    spec = protocol(case)
    need([row.get('ordinal') for row in raw['steps']] == list(range(case.steps)),
         'missing or duplicate empirical local ordinal')
    steps = []
    for step_row in raw['steps']:
        need(set(step_row) == {'ordinal', 'inventory', 'preload_ns', 'validation_ns', 'parents'},
             'unknown empirical raw step fields')
        parents = step_row['parents']
        expected_parents = [(phase, mb) for phase in spec.rounds for mb in range(case.microbatches)]
        need([(p.get('phase'), p.get('mb')) for p in parents] == expected_parents,
             'missing or duplicate empirical raw parent inventory')
        normalized = [empirical_export_parent(p, p['phase'], spec, rank=raw['rank'], step=step_row['ordinal'])
                      for p in parents]
        steps.append(dict(ordinal=step_row['ordinal'], inventory=step_row['inventory'],
                          preload_ns=step_row['preload_ns'], validation_ns=step_row['validation_ns'],
                          parents=normalized))
    return dict(identity=raw['identity'], domain=raw['domain'], environment=raw['environment'], run=raw['run'],
                purpose='empirical-local-replay', pilot_steps=None, repetition=raw['repetition'],
                input_sha256=raw['input_sha256'], instrument=instrument, format=EMPIRICAL_INPUT,
                clocks=raw['clocks'], method_sha256=method_sha, rank=raw['rank'],
                strict_sha256=raw['strict_sha256'], steps=steps, source=source)


def _transport_from_raw(case, raw, method, method_sha, source):
    domain = method.get('domain')
    need(domain in EMPIRICAL_RAW_FORMATS, 'unknown empirical observation domain')
    transport = EMPIRICAL_RAW_FORMATS[domain]
    need(raw.get('format') == transport['transport'],
         'wrong empirical transport acquisition format for ' + domain)
    required = {'format', 'case', 'identity', 'domain', 'environment', 'clocks', 'run', 'method_sha256',
                'instrument', 'owner', 'accounting', 'operand_use', 'complete', 'trials'}
    need(set(raw) == required, 'unknown or missing empirical transport acquisition fields')
    primitive = transport['transport_primitive']
    expected_owner = dict(format=transport['transport_owner_format'], case=case.name, run=raw['run'],
                          method_sha256=method_sha, rank_inventory=list(range(case.world)),
                          primitive=primitive, accounting=DIRECTED)
    need(raw['owner'] == expected_owner and raw['method_sha256'] == method_sha,
         'wrong empirical transport acquisition owner or method')
    need(raw['case'] == case.name and raw['identity'] == method['identity']
         and raw['domain'] == method['domain'] == domain
         and raw['environment'] == method['environment'] and raw['clocks'] == method['clocks']
         and raw['clocks'] == EMPIRICAL_CLOCKS[domain],
         'wrong empirical transport identity, environment or clock domains')
    need(raw['accounting'] == DIRECTED and raw['operand_use'] == 'not-consumed-independent-transport',
         'grouped or operand-derived transport cannot price directed service')
    need(raw['complete'] is True, 'failed required transport acquisition cells')
    instrument = _instrument(raw['instrument'])
    spec = protocol(case)
    expected_keys = {transport_key(spec.members(rank), rank, rank ^ 1, spec.elements * 2, 'batch_isend_irecv')
                     for rank in range(case.world)}
    reps = range(timing_protocol()['repetitions'])
    steps = range(case.steps)
    strata = method['transport_strata']
    stratum_order = {name: index for index, name in enumerate(strata)}
    raw_trial_fields = ('owner', 'group', 'src', 'dst', 'bytes', 'primitive', 'stratum', 'repetition',
                        'ordinal', 'service_ns', 'host_issue_ns', 'host_wait_ns', 'completed',
                        'instrument_primitive', 'grouped_completion')
    trial_fields = ('group', 'src', 'dst', 'bytes', 'primitive', 'stratum', 'repetition', 'ordinal',
                    'service_ns', 'host_issue_ns', 'host_wait_ns', 'completed', 'instrument_primitive')
    trials = []
    seen = set()
    need(isinstance(raw['trials'], list), 'missing transport acquisition trials')
    for row in raw['trials']:
        need(set(row) == set(raw_trial_fields), 'missing transport action, direction or extent')
        need(isinstance(row['group'], list) and all(integer(rank) for rank in row['group'])
             and integer(row['src']) and integer(row['dst']) and integer(row['bytes'])
             and isinstance(row['primitive'], str), 'invalid transport action, direction or extent')
        need(isinstance(row['stratum'], str) and row['stratum'] in strata
             and integer(row['repetition']) and row['repetition'] in reps
             and integer(row['ordinal']) and row['ordinal'] in steps,
             'foreign or duplicate transport action')
        key = transport_key(row['group'], row['src'], row['dst'], row['bytes'], row['primitive'])
        slot = row['stratum'], row['repetition'], row['ordinal'], key
        expected_trial_owner = dict(run=raw['run'], case=case.name, rank=row['src'], repetition=row['repetition'],
                                    ordinal=row['ordinal'], stratum=row['stratum'], group=row['group'],
                                    src=row['src'], dst=row['dst'], bytes=row['bytes'], primitive=row['primitive'])
        need(row['owner'] == expected_trial_owner, 'wrong transport trial source owner')
        need(key in expected_keys and slot not in seen, 'foreign or duplicate transport action')
        need(row['grouped_completion'] is False, 'grouped completion cannot substitute for directed transfer')
        service = pair(row['service_ns'], 'transport service')
        issue = pair(row['host_issue_ns'], 'transport host issue')
        wait = pair(row['host_wait_ns'], 'transport host wait')
        need(service[0] < service[1] and issue[0] < issue[1] <= service[0] < service[1] <= wait[0] < wait[1],
             'duplicate or unordered transport wait charge')
        need(row['completed'] is True and row['instrument_primitive'] == primitive,
             'unqualified ' + domain + ' transport action')
        seen.add(slot)
        trials.append({field: row[field] for field in trial_fields})
    need(len(seen) == len(expected_keys) * len(reps) * len(steps) * len(strata),
         'missing required transport acquisition cells')
    trials.sort(key=lambda row: (stratum_order[row['stratum']], row['repetition'], row['ordinal'],
                                 row['src'], row['dst']))
    return dict(identity=raw['identity'], domain=raw['domain'], environment=raw['environment'], run=raw['run'],
                purpose='empirical-directed-transport', pilot_steps=None, repetition=0, input_sha256={},
                instrument=instrument, format=EMPIRICAL_INPUT, clocks=raw['clocks'],
                method_sha256=method_sha, accounting=raw['accounting'], operand_use=raw['operand_use'],
                trials=trials, source=source)


def export_empirical_local(case, raw_path, method_path, output_path):
    method_sha, method = raw_json(method_path)
    source = _source_ref(raw_path)
    raw = _read_source(source, EMPIRICAL_RAW_FORMATS[method['domain']]['local'])
    result = _local_from_raw(case, raw, method, method_sha, source)
    with Path(output_path).open('x') as stream:
        json.dump(result, stream, separators=(',', ':'), allow_nan=False)
    return digest(output_path)


def export_empirical_transport(case, raw_path, method_path, output_path):
    method_sha, method = raw_json(method_path)
    source = _source_ref(raw_path)
    raw = _read_source(source, EMPIRICAL_RAW_FORMATS[method['domain']]['transport'])
    result = _transport_from_raw(case, raw, method, method_sha, source)
    with Path(output_path).open('x') as stream:
        json.dump(result, stream, separators=(',', ':'), allow_nan=False)
    return digest(output_path)


def _verify_empirical_export(case, row, method, method_sha, purpose):
    source = row.get('source')
    domain = method.get('domain')
    need(domain in EMPIRICAL_RAW_FORMATS, 'unknown empirical observation domain')
    expected_format = (EMPIRICAL_RAW_FORMATS[domain]['local'] if purpose == 'empirical-local-replay'
                       else EMPIRICAL_RAW_FORMATS[domain]['transport'])
    raw = _read_source(source, expected_format)
    if purpose == 'empirical-local-replay':
        reproduced = _local_from_raw(case, raw, method, method_sha, source)
    else:
        reproduced = _transport_from_raw(case, raw, method, method_sha, source)
    need(row == reproduced, f'{purpose} does not reproduce from its raw source')


def evaluate_empirical(case, spec, references, qualification, domain, forbidden,
                       identity, qualified, native, operands, read_input):
    need(domain == 'cpu-contract' or not (qualified.get('cpu_contract_fixture') or native.get('cpu_contract_fixture')),
         'CPU operand fixture cannot price native acceptance')
    method = read_input(references['method'], 'method')
    method_sha = references['method']['sha256']
    need(method_sha not in forbidden, 'native acceptance data among method inputs')
    need(method == empirical_declaration(case, identity, operands, domain, method.get('environment'),
                                        method.get('policies'), method.get('acceptance_runs')),
         'wrong empirical contract, method, source, domain or holdout inventory')
    excluded = method['acceptance_runs']
    need(isinstance(excluded, list) and excluded and len(set(excluded)) == len(excluded)
         and checked_forbidden(excluded), 'missing predeclared native acceptance identities')
    policies = method['policies']
    need(isinstance(policies, list) and policies, 'missing predeclared policies')
    names = []
    for policy_row in policies:
        need(set(policy_row) == {'name', 'status', 'policy', 'peer_holds'} and policy_row['status'] == 'ASSUMED',
             'model policies must be explicitly ASSUMED')
        name = policy_row['name']
        need(isinstance(name, str) and name.strip() == name and name and name not in names,
             'duplicate or unnamed policy')
        names.append(name)
        need(set(policy_row['peer_holds']) == {'partial_start', 'drain_return'}
             and all(type(v) is bool for v in policy_row['peer_holds'].values()), 'unresolved assumed holds')
        forward_execution(policy_row)
    reps = range(timing_protocol()['repetitions'])
    train, held = budget_windows(case)
    expected_clocks = method['clocks']

    def acquisition(ref, label, purpose):
        row = read_input(ref, label, purpose)
        need(row['format'] == EMPIRICAL_INPUT and row['method_sha256'] == method_sha,
             'relabelled input or changed pre-acquisition method/policy')
        _verify_empirical_export(case, row, method, method_sha, purpose)
        need(row['clocks'] == expected_clocks and row['environment'] == method['environment'],
             'wrong empirical clocks or environment')
        need(row['run'] not in excluded and ref['sha256'] not in excluded,
             'predeclared native acceptance lineage in ' + label)
        return row

    strict_refs, locals_ = references['strict'], references['local']
    need(len(strict_refs) == case.world and len(locals_) == case.world * len(reps),
         'missing or duplicate empirical rank/repetition evidence')
    bindings = {}
    for rank, ref in enumerate(strict_refs):
        strict = read_input(ref, f'strict/{rank}')
        paths = [p for p, sha in strict['source_sha256'].items() if sha == qualification]
        need(len(paths) == 1, 'strict replay used foreign operands')
        binding = rank_binding(case, rank, qualified, paths[0], qualification, native['ranks'][rank])
        strict_content(case, rank, strict, binding)
        need(all(digest(p) == sha for p, sha in binding['sources'].items()), 'changed raw qualified operand source')
        bindings[rank] = binding
    pooled = defaultdict(list)
    samples = []
    instruments = set()
    for index, ref in enumerate(locals_):
        rank, rep = divmod(index, len(reps))
        row = acquisition(ref, f'local/{rank}/{rep}', 'empirical-local-replay')
        instruments.add(row['instrument']['sha256'])
        need((row['rank'], row['repetition']) == (rank, rep), 'duplicate or missing rank/repetition')
        need(row['strict_sha256'] == strict_refs[rank]['sha256'], 'missing matched strict replay')
        need([s['ordinal'] for s in row['steps']] == list(range(case.steps)),
             'missing or duplicate warmup/pooling/held-out ordinal')
        previous = None
        for step in row['steps']:
            ordinal = step['ordinal']
            need(set(step) == {'ordinal', 'inventory', 'preload_ns', 'validation_ns', 'parents'}
                 and step['inventory'] == bindings[rank]['context_steps'][ordinal], 'foreign operand inventory')
            a, b = pair(step['preload_ns'], 'host preload')
            c, d = pair(step['validation_ns'], 'host validation')
            need(a <= b <= c <= d and (previous is None or previous <= a), 'host preload/validation order')
            parents = step['parents']
            need(sorted((p['phase'], p['mb']) for p in parents) ==
                 sorted((phase, mb) for phase in spec.rounds for mb in range(case.microbatches)),
                 'missing or duplicate phase/microbatch')
            spans = sorted(pair(p['host_ns'], 'host parent') for p in parents)
            need(d <= spans[0][0] and all(a[1] <= b[0] for a, b in zip(spans, spans[1:])),
                 'preload, validation or another parent entered host work')
            previous = spans[-1][1]
            for parent in parents:
                phase = parent['phase']
                values = empirical_parent(parent, phase, spec)
                samples.append(dict(rank=rank, repetition=rep, ordinal=ordinal, phase=phase,
                                    mb=parent['mb'], values=[list(v) for v in values]))
                if ordinal in train:
                    for role, ms in values:
                        pooled[cell_key(*divmod(rank, case.cp), phase, role)].append(ms)
    need(len(instruments) == 1, 'mixed local measuring instruments')
    cells = {k: median(v) for k, v in pooled.items()}
    link = acquisition(references['transport'], 'transport', 'empirical-directed-transport')
    need(link['operand_use'] == 'not-consumed-independent-transport' and link['accounting'] == DIRECTED,
         'transport must bind its independent acquisition, not claim replay operand consumption')
    keys = {transport_key(spec.members(r), r, r ^ 1, spec.elements * 2, 'batch_isend_irecv')
            for r in range(case.world)}
    trials = defaultdict(list)
    seen = set()
    for row in link['trials']:
        need(set(row) == {'group', 'src', 'dst', 'bytes', 'primitive', 'stratum', 'repetition', 'ordinal',
                          'service_ns', 'host_issue_ns', 'host_wait_ns', 'completed', 'instrument_primitive'},
             'missing transport action, direction or extent')
        key = transport_key(row['group'], row['src'], row['dst'], row['bytes'], row['primitive'])
        slot = (row['stratum'], row['repetition'], row['ordinal'], key)
        need(key in keys and row['stratum'] in method['transport_strata']
             and integer(row['repetition']) and row['repetition'] in reps
             and integer(row['ordinal']) and row['ordinal'] in range(case.steps) and slot not in seen, 'foreign or duplicate transport cell')
        seen.add(slot)
        need(row['completed'] is True and row['instrument_primitive'] ==
             ('cpu-byte-copy' if domain == 'cpu-contract' else 'batch_isend_irecv'), 'unqualified transport trial')
        start, stop = pair(row['service_ns'], 'transport device service')
        issue = pair(row['host_issue_ns'], 'transport host issue')
        wait = pair(row['host_wait_ns'], 'transport host wait')
        need(start < stop and issue[0] < issue[1] <= wait[0] <= wait[1], 'absent transport host action or service')
        if row['stratum'] == method['selected_stratum'] and row['ordinal'] in train:
            trials[key].append((stop - start) / 1e6)
    need(len(seen) == len(keys) * len(reps) * case.steps * len(method['transport_strata']),
         'missing transport rank/repetition/ordinal/stratum')
    services = {key: median(values) for key, values in trials.items()}
    comparisons = []
    limit = timing_protocol()['compute_error_limit']
    for sample in samples:
        if sample['ordinal'] not in held:
            continue
        actual = [sum(ms for role, ms in sample['values'] if role.startswith('issue.') == host)
                  for host in (True, False)]
        predicted = [sum(cells[cell_key(*divmod(sample['rank'], case.cp), sample['phase'], role)]
                         for role, _ in sample['values'] if role.startswith('issue.') == host)
                     for host in (True, False)]
        errors = [abs(a - p) for a, p in zip(actual, predicted)]
        comparisons.append(dict(**{k: sample[k] for k in ('rank', 'repetition', 'ordinal', 'phase', 'mb')},
                                actual_ms=actual, predicted_ms=predicted, absolute_error_ms=errors,
                                relative_error=[e / a if a else None for e, a in zip(errors, actual)],
                                passed=sum(actual) > 0 and max(errors) <= limit * sum(actual)))
    by_cell = defaultdict(list)
    for comparison in comparisons:
        key = tuple(comparison[k] for k in ('rank', 'repetition', 'ordinal', 'phase'))
        by_cell[key].append(comparison)
    held_cells = []
    for key, rows in by_cell.items():
        actual = [median(r['actual_ms'][i] for r in rows) for i in (0, 1)]
        predicted = [median(r['predicted_ms'][i] for r in rows) for i in (0, 1)]
        errors = [abs(a - p) for a, p in zip(actual, predicted)]
        held_cells.append(dict(zip(('rank', 'repetition', 'ordinal', 'phase'), key),
                               actual_ms=actual, predicted_ms=predicted, absolute_error_ms=errors,
                               relative_error=[e / a if a else None for e, a in zip(errors, actual)],
                               passed=sum(actual) > 0 and max(errors) <= limit * sum(actual)))
    candidates = []
    budgets = {}
    for policy_row in policies:
        # Graph predictions are assumptions, not observed mixed-clock endpoint comparisons.
        projected = [[r, phase, project(r, phase, spec, cells, policy_row)]
                     for r in range(case.world) for phase in spec.rounds]
        candidates.append(dict(policy=policy_row, diagnostic_projection_ns=projected,
                               held_comparisons=comparisons, held_cells=held_cells,
                               passed=all(c['passed'] for c in held_cells)))
        budgets[policy_row['name']] = ReadinessBudget(cells, {}, policy_row, services, domain)
    summary = dict(format=EMPIRICAL_FORMAT, basis=EMPIRICAL_BASIS, case=case.name,
                   contract=case.acceptance_contract, method_sha256=method_sha, method=method,
                   pilot_steps=None, synthetic_fixture=domain == 'cpu-contract', domain=domain,
                   transferable=all(c['passed'] for c in candidates), qualification_sha256=qualification,
                   identity=identity, operand_release=operands, inputs=references,
                   accounting=DIRECTED, cells=cells, samples=samples, candidates=candidates,
                   physical_observations=method['physical_observations'],
                   directed_service_ms=[[list(g), s, d, n, p, v] for (g, s, d, n, p), v in sorted(services.items())])
    bound = ReadinessBudget(cells, {}, policies[0], services, domain, candidates=budgets)
    return summary, bound


def evaluate(case, references, qualification, domain, forbidden=(), *, lane_alternative=None):
    forbidden = checked_forbidden(forbidden)
    need(domain in DOMAINS, 'unknown execution domain')
    training, held = budget_windows(case)
    need((list(training), list(held)) == (list(range(5, 10)), list(range(10, 15))), 'price window changed')
    empirical = case.acceptance_contract is not None
    if empirical:
        need(case.acceptance_contract in ACCEPTANCE_CONTRACTS, 'unknown acceptance contract')
        need(case == get_case(case.name) and case.cp == 2, 'empirical CP prices require the registered CP2 case; CP1 has no CP transport')
        need(lane_alternative is None, 'empirical policies must be declared, not sensitivity overrides')
    spec = protocol(case)
    identity, qualified, native, operands = released(case, qualification)
    if empirical:
        identity = empirical_identity(identity)
    need(
        set(references) == ({'local', 'strict', 'transport', 'method'} if empirical else {'local', 'strict', 'transport', 'policy'}) and references.get('transport'),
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
                'empirical-local-replay': {'format', 'method_sha256', 'rank', 'strict_sha256', 'clocks', 'steps', 'source'},
                'empirical-directed-transport': {'format', 'method_sha256', 'clocks', 'accounting', 'trials', 'operand_use', 'source'},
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
            lineage = {} if purpose == 'empirical-directed-transport' else operands
            need(row.get('input_sha256') == lineage, 'foreign or acceptance-derived input lineage in ' + label)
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

    if empirical:
        return evaluate_empirical(case, spec, references, qualification, domain, forbidden,
                                  identity, qualified, native, operands, read)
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
    if case.acceptance_contract is not None:
        need(artifact.get('format') == EMPIRICAL_FORMAT and artifact.get('basis') == EMPIRICAL_BASIS,
             'unknown empirical price format or relabelled physical/union artifact')
        need(artifact.get('case') == case.name and artifact.get('domain') == domain,
             'wrong empirical case or domain')
        result, bound = evaluate(case, artifact['inputs'], qualification, domain, forbidden)
        need(result == artifact, 'stored empirical price, method, policy or holdout does not reproduce')
        need(result['transferable'], 'declared empirical candidate failed diagnostic holdouts')
        return bound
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
