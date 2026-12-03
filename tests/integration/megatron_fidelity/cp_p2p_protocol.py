"""Ticket 05 preregistration and integer-nanosecond evidence rules (no CUDA imports)."""

from itertools import product

CASE = 'dense_te_cp2_s4096_pp4_det'
PAIRS = tuple((i, i + 1) for i in range(0, 8, 2))
ELEMENTS = 16_777_216
SIZE = ELEMENTS * 2
A, B, C, D = REGIMES = ('one_pair_one_dir', 'four_pairs_one_dir', 'one_pair_bidir', 'four_pairs_bidir')
SPREAD_NS = 250_000
DEADLINE_LEAD_NS = 5_000_000
PROBE_COUNT = 16
PROBE_TIME_NS = 160_000  # admission budget: an in-flight is_completed() cannot be preempted
PROBE_SPACING_NS = 10_000
# Same minimal rank, pair geometry and orientation. Reverse order in the second pair.
# -5 absorbs first touch. No extra launches, retries, or discarded retained waves.
WARM_PAIRS = ((-3, -4), (-2, -1))  # (probed trial, no-poll trial)
PROBE_DELTA_NS = 25_000
WARM_PAIR_SPREAD_DIFF_NS = PROBE_DELTA_NS
AFFINITY_POLICY = 'one_issuer_per_physical_core_shared_helper_pool_v1'
MIN_SIMULTANEOUS_PER_CELL = 8
MATCHED_SKEW_NS = 250_000  # across trials; SPREAD_NS applies within one B/D wave
MATCHED_SKEW_RULE = 'joint_common_witness_v1'
MATCHED_SKEW_REFERENCE_POOL = 'all_retained_admitted_same_pair_dir_direct_across_reps'
MIN_MATCHED_SKEW_PER_CELL = 8
LATE_RELEASE = 'late pair: latest post overlaps earliest release'
LATE_SPREAD = 'late pair: effective post spread'
NO_OVERLAP = 'no common device service in four-pair wave'
SIMULTANEITY_REJECTIONS = frozenset((LATE_RELEASE, LATE_SPREAD, NO_OVERLAP))
WARM_EXCUSABLE_REJECTIONS = frozenset((
    'unexplained wait on measured stream',
    'no ordered local PG prerequisite',
    'unrelated activity in measured device interval',
))
DRIFT_PPM = 500  # rate envelope; inconsistent anchors/held-out observations veto the block
BASIS = 'both_posts_effective_to_usable_release'
DIRECTED = 'one charge per matched directed transfer'
# All other NCCL_* environment variables are unset, including plugin, protocol,
# algorithm and topology overrides. DEBUG_FILE is per acquisition, checked separately.
TARGET_TRANSPORT = {
    'name': 'H800_SXM-intranode-NVLink-P2P',
    'environment': {'NCCL_P2P_LEVEL': 'NVL', 'NCCL_DEBUG': 'INFO', 'NCCL_DEBUG_SUBSYS': 'INIT,GRAPH,P2P,ENV'},
}
POISON = -32768
OFFSETS = (0, 1, ELEMENTS // 2 - 1, ELEMENTS // 2, ELEMENTS - 2, ELEMENTS - 1)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def interval(value, label):
    require(
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(type(x) is int for x in value)
        and value[0] <= value[1],
        f'invalid {label} interval in ns',
    )
    return value


def capture_policy():
    return dict(deadline_lead_ns=DEADLINE_LEAD_NS, affinity=AFFINITY_POLICY,
                measure_barrier='all_ranks_gloo_before_readback_and_clock2',
                post_start='raw_immediately_before_batch_after_ready_submission',
                probe_role='exact_work_after_wait_gather_and_submission_eligibility', profile_probe_count=1,
                probe_count=PROBE_COUNT, probe_time_ns=PROBE_TIME_NS, probe_spacing_ns=PROBE_SPACING_NS,
                warm_pairs=[list(pair) for pair in WARM_PAIRS],
                overhead_metric='median_abs_paired_delta_batch_entry_to_sync_return_by_rank_stratum_orientation',
                overhead_pairs_per_cell=3 * len(WARM_PAIRS), require_four_pair_warm_post_spread=True,
                warm_pair_max_spread_diff_ns=WARM_PAIR_SPREAD_DIFF_NS, warm_pair_match_eligibility_path=True,
                warm_pair_arrival_lag='partner_eligible_minus_local_batch_entry_ns',
                warm_pair_max_arrival_lag_diff_ns=WARM_PAIR_SPREAD_DIFF_NS,
                warm_coverage_rule='same_eligibility_path_monotone_polls_negatives_and_exhaustion_with_covering_median_v1',
                max_overhead_ns=PROBE_DELTA_NS)


def probe_limit(mode, trial):
    if mode == 'profile':
        return 1
    return 0 if any(trial == sham for _, sham in WARM_PAIRS) else PROBE_COUNT


def profile_poll_errors(row, release, *, work_upper_ns=None):
    """A poll is timestamped before its call; consumer sync entry bounds the call's return."""
    for q, done in row['polls']:
        if done and row['sync_entry_ns'] < release[0]:
            yield 'successful profile poll returned before Work completion'
        if not done and q > (release[1] if work_upper_ns is None else work_upper_ns):
            yield 'negative profile poll started after proven Work completion'


def affinity_request(cores, rank, *, mock_small_host=False):
    """cores is the allowed Linux topology: [package, core ID, logical CPUs] in physical order."""
    require(0 <= rank < 8 and cores, 'invalid issuer topology')
    keys = []
    allowed = set()
    for package, core, cpus in cores:
        require(type(package) is int and type(core) is int and cpus and
                all(type(c) is int and c >= 0 for c in cpus) and sorted(set(cpus)) == cpus
                and not allowed.intersection(cpus), 'invalid physical core mapping')
        keys.append((package, core))
        allowed.update(cpus)
    require(keys == sorted(set(keys)), 'duplicate or unordered physical cores')
    if len(cores) < 8 and mock_small_host:  # never selected by the hardware worker or artifact reader
        return dict(policy='mock_small_host', topology=cores, requested=sorted(allowed), helpers=sorted(allowed))
    require(len(cores) > 8, 'need eight disjoint physical issuer cores plus helper headroom')
    issuers = [cores[i * len(cores) // 8][2] for i in range(8)]
    helpers = sorted(allowed.difference(*issuers))  # exclude every SMT sibling of every issuer
    return dict(policy=AFFINITY_POLICY, topology=cores, requested=[issuers[rank][0]], helpers=helpers)


def matched_skew_policy():
    return dict(matched_skew_rule=MATCHED_SKEW_RULE, matched_skew_ns=MATCHED_SKEW_NS,
                matched_skew_reference_pool=MATCHED_SKEW_REFERENCE_POOL,
                min_matched_skew_per_cell=MIN_MATCHED_SKEW_PER_CELL)


def signed_skew(posts):
    """Both post intervals are in ascending member order, including for reverse trials."""
    first, second = (interval(post, 'post') for post in posts)
    return [second[0] - first[1], second[1] - first[0]]


def compatible_skew(grouped, reference):
    lo, hi = interval(grouped, 'grouped skew')
    a, b = interval(reference, 'reference skew')
    return max(lo, a) <= min(hi, b) and max(hi - a, b - lo) <= MATCHED_SKEW_NS


def joint_prediction(grouped, references):
    """Each direction supplies (wave ID, signed skew, service bounds) from its own direct pool."""
    x, y = [[r for r in direction if compatible_skew(grouped, r[1])] for direction in references]
    maxima = [(max(s[0], t[0]), max(s[1], t[1])) for _, a, s in x for _, b, t in y
              if max(grouped[0], a[0], b[0]) <= min(grouped[1], a[1], b[1])]
    ids = [[r[0] for r in direction] for direction in (x, y)]
    return ids, len(maxima), [min(lo for lo, _ in maxima), max(hi for _, hi in maxima)] if maxima else None


def matched_skew_cell(w):
    cell = dict(stratum=w['stratum'], repetition=w['repetition'])
    if w['stratum'] == C:
        cell['pair'], = w['groups']
    return cell


def matched_group_wave(w, pairs):
    return ('rows' in w and (w['stratum'] == C or 'common_device_ns' in w) and
            [p['pair'] for p in pairs] == w['groups'] and all(p['joint_pair_count'] > 0 for p in pairs))


def matched_skew_cells(waves):
    """Only the registered schedule supplies cell membership and denominators."""
    matched = {w['wave_id'] for w in waves if w['matched']}
    cells = {}
    for w in schedule():
        if w['trial'] < 0 or w['stratum'] not in (C, D):
            continue
        cell = matched_skew_cell(w)
        key = cell['stratum'], cell['repetition'], tuple(cell.get('pair', ()))
        row = cells.setdefault(key, dict(cell=cell, matched=0, retained=0))
        row['retained'] += 1
        row['matched'] += w['wave_id'] in matched
        row['passed'] = row['matched'] >= MIN_MATCHED_SKEW_PER_CELL
    return list(cells.values())


def schedule():
    slot = 0
    for rep, regime in product(range(3), REGIMES):
        groups = [[p] for p in PAIRS] if regime in (A, C) else [PAIRS]
        for pairs, orientation in product(groups, range(2 if regime in (A, B) else 1)):
            for trial in range(-5, 10):
                yield dict(
                    wave_id=slot,
                    stratum=regime,
                    groups=list(map(list, pairs)),
                    orientation=orientation,
                    repetition=rep,
                    trial=trial,
                )
                slot += 1


def operation_order(rank, stratum, orientation):
    order = ('send', 'recv') if rank % 2 == 0 else ('recv', 'send')
    return order if stratum in (C, D) else ('send' if rank % 2 == orientation else 'recv',)


def tokens(slot, src):
    # Exactly reproducible 16-bit bit patterns in a BF16 wire tensor. Each offset changes
    # with every trial and direction, without BF16 rounding.
    coordinate = slot * 8 + src
    return [1 + (coordinate + 5011 * i) % 32767 for i in range(len(OFFSETS))]


def verify_tokens(actual, slot, src):
    require(actual == tokens(slot, src), 'sentinel token mismatch (poison, stale trial, direction or offset)')


def service_interval(posts, release, *, duration=None, error=None):
    require(len(posts) == 2, 'need both effective posts')
    p, q = (interval(x, 'post') for x in posts)
    a, b = interval(release, 'release')
    lo, hi = a - max(p[1], q[1]), b - max(p[0], q[0])
    require(lo > 0, 'nonpositive lower service bound')
    d = (lo + hi) // 2 if duration is None else duration
    require(type(d) is int and lo <= d <= hi, 'duration outside service bounds')
    worst = max(d - lo, hi - d)
    e = worst if error is None else error
    require(type(e) is int and worst <= e < d, 'transport clock uncertainty spans or understates service')
    return dict(lower_ns=lo, upper_ns=hi, duration_ns=d, error_ns=e)


def simultaneous(rows, regime, spread_ns=SPREAD_NS):
    """Intersect unions of guaranteed kernel interiors. Never bridge a gap between kernels."""
    require(regime in (B, D) and rows and all(r['stratum'] == regime for r in rows), 'wrong wave stratum')
    require(len({r['wave_id'] for r in rows}) == 1, 'mixed wave identities')
    expected = 1 if regime == B else 2
    require(
        len(rows) == 4 * expected
        and all(sum(tuple(r['group']) == p for r in rows) == expected for p in PAIRS),
        'missing or duplicate four-pair wave membership',
    )
    directions = [(r['src'], r['dst']) for r in rows]
    require(
        len(set(directions)) == len(rows) and all(sorted(k) == r['group'] for k, r in zip(directions, rows)),
        'wrong wave direction',
    )
    require(regime != B or len({s % 2 for s, _ in directions}) == 1, 'mixed orientation in wave')
    posts = [interval(p, 'post') for r in rows for p in r['post_bounds_ns']]
    require(len(posts) == 2 * len(rows), 'missing endpoint post')
    last = max(b for _, b in posts)
    release = min(interval(r['release_bounds_ns'], 'release')[0] for r in rows)
    require(last < release, LATE_RELEASE)
    require(last - min(a for a, _ in posts) <= spread_ns, LATE_SPREAD)
    overlap = [[last, release]]
    for row in rows:
        service = row['device_intervals_ns']
        require(len(service) == 2, 'missing endpoint device service')
        for endpoint in service:
            spans = [interval(x, 'kernel interior') for x in endpoint]
            overlap = [[max(a, c), min(b, d)] for a, b in overlap for c, d in spans if max(a, c) < min(b, d)]
            require(overlap, NO_OVERLAP)
    return overlap


class ClockMap:
    """Bound a trace clock by RAW samples. Transport uncertainty stays in integer ns."""

    def __init__(self, anchors, resolution_ns, ppm=DRIFT_PPM):
        require(
            type(resolution_ns) is int and resolution_ns > 0 and type(ppm) is int and 0 <= ppm <= DRIFT_PPM,
            'invalid clock resolution or drift',
        )
        self.resolution, self.ppm = resolution_ns, ppm
        self.anchors = []
        for a, b, h in anchors:
            interval([a, b], 'NVTX clock bracket')
            require(type(h) is int and (not self.anchors or a >= self.anchors[-1][1] and a > self.anchors[-1][0]), 'unordered RAW anchors')
            self.anchors.append((a, b, h - b, h - a))
        require(len(anchors) >= 3, 'missing before/during/after RAW anchors')
        for a, b, _, _ in self.anchors:
            self.host((a + b) // 2)

    def drift(self, ns):
        return (ns * self.ppm + 999_999) // 1_000_000 + self.resolution

    def host(self, t):
        require(self.anchors[0][0] <= t <= self.anchors[-1][1], 'timestamp outside RAW anchors')
        candidates = [
            (lo - (e := self.drift(max(abs(t - a), abs(t - b)))), hi + e) for a, b, lo, hi in self.anchors
        ]
        lo, hi = max(v[0] for v in candidates), min(v[1] for v in candidates)
        require(lo <= hi, 'RAW anchors contradict declared drift')
        return [t + lo, t + hi]

    def calibrate(self, training, held):
        # Marker launch follows RAW-before and device synchronization precedes RAW-after.
        # These inequalities bound the residual of the exported GPU-to-host map.
        def constraint(m):
            a, b = interval(m['gpu_ns'], 'GPU marker')
            h, k = interval(m['raw_ns'], 'GPU marker RAW bracket')
            lo, hi = h - self.host(a)[1], k - self.host(b)[0]
            require(lo <= hi, 'GPU marker exceeds host bracket')
            return a, b, lo - self.gpu_resolution_ns, hi + self.gpu_resolution_ns

        require(len(training) >= 2 and held, 'missing independent held-out GPU calibration')
        # Treat the full width of a short, resolved marker as an allowance for
        # GPU stamp granularity. It spans distinct ticks of the exported device
        # clock; include another ns for integer export rounding. Do not equate
        # the host's clock_getres with resolution of a device timestamp.
        extents = [
            b - a for marker in [*training, *held] for a, b in [interval(marker['gpu_ns'], 'GPU marker')]
        ]
        require(min(extents) > 0, 'unresolved GPU marker timestamps')
        self.gpu_resolution_ns = max(extents) + 1
        self.gpu_anchors = list(map(constraint, training))
        self.held_slack = [0, 0]
        for m in held:
            a, b, lo, hi = constraint(m)
            left, right = self.residual(a), self.residual(b)
            require(left[1] >= lo and right[0] <= hi, 'held-out GPU calibration residual exceeds bound')
            # A weak held-out bracket must not be mistaken for precise validation.
            self.held_slack = [max(self.held_slack[0], left[0] - lo), max(self.held_slack[1], hi - right[1])]

    def residual(self, t):
        require(
            min(a for a, *_ in self.gpu_anchors) <= t <= max(b for _, b, *_ in self.gpu_anchors),
            'timestamp outside GPU calibration',
        )
        bounds = [
            (lo - (e := self.drift(max(abs(t - a), abs(t - b)))), hi + e) for a, b, lo, hi in self.gpu_anchors
        ]
        return interval([max(v[0] for v in bounds), min(v[1] for v in bounds)], 'GPU calibration residual')

    def gpu(self, t):
        lo, hi = [x + y for x, y in zip(self.host(t), self.residual(t))]
        return [
            lo - self.held_slack[0] - self.gpu_resolution_ns,
            hi + self.held_slack[1] + self.gpu_resolution_ns,
        ]
