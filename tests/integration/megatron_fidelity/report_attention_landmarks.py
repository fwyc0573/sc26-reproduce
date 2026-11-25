"""Conserve a serial attention replay, or compare ordinary CMD envelopes across two replays."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median, pstdev

from context_attention_landmarks import PROTOCOL, source_policies
from context_budget_protocol import measured_window
from context_operands import protocol, require_release, seal
from target_timing_cases import get_case

# cuda_runtime_api.h (cudaEventElapsedTime): approximately 0.5 microseconds, returned as float ms.
# Use short parent-relative offsets for arithmetic, not differences of long run-relative float32s.
TICK_MS = .0005


def require(ok, why):
    if not ok:
        raise ValueError('Attention landmarks: ' + why)


def check_exchange(ep, rank, step, mb, phase, inv, block):
    want = (rank, step, mb, phase, inv, block, 'irecv')
    got = tuple(ep.get(k) for k in ('destination_rank', 'step', 'microbatch', 'pass', 'invocation', 'round', 'comm_func'))
    require(got == want, f'invocation differs from qualified exchange: {got} != {want}')


def coordinate(row):
    return row['boundary'], row.get('block'), row.get('lane')


def expected(phase, handles):
    def post(block):
        for name in ('exchange.start', 'validation.start', 'validation.end', 'post.issue', 'post.return',
                     'restore.start', 'io.start', 'preload.local', 'preload.resumed', 'peer.ready', 'io.end',
                     'restore.end', 'exchange.end'):
            yield name, block, None

    def drain(block):
        for _ in range(handles[block]):
            for name in ('drain.start', 'peer.local', 'peer.resumed', 'drain.end'):
                yield name, block, None

    yield 'invocation.start', None, None
    if phase == 'forward':
        for i in (0, 1):
            yield 'partial.start', i, i
            yield from (post(0) if i == 0 else drain(0))
            yield 'partial.use', i, i
            yield 'partial.end', i, i
        for i in (0, 1):
            yield 'correction.start', i, i
            yield 'correction.end', i, i
            if i == 0:
                for name in ('correction.release', 'correction.local', 'correction.resumed'):
                    yield name, None, None
        yield 'join.start', None, None
        yield 'join.release', None, None
        yield 'join.end', None, None
    else:
        for i in (0, 1):
            if i:
                yield from drain(0)  # TE:2695, the same Works and readiness, not another transfer.
            yield 'block.start', i, 0
            yield from post(i)
            yield 'partial.start', i, 0
            yield 'partial.use', i, 0
            yield from drain(i)
            yield 'correction.start', i, 0
            yield 'correction.use', i, 0
            yield 'correction.end', i, 0
        yield 'join.end', None, None
    yield 'invocation.end', None, None


def ordered_inventory(got, want, where):
    missing = Counter(want) - Counter(got)
    extra = Counter(got) - Counter(want)
    require(not missing, f'{where}: missing boundary {list(missing)}')
    require(not extra, f'{where}: duplicate or unexpected boundary {list(extra)}')
    require(want == got, f'{where}: out-of-order boundary')


def validate_events(rows, where):
    streams = {}
    host = -1
    for r in rows:
        t, s, h = r['offset_ms'], r['stream'], r['host_ns']
        require(type(s) is int and type(h) is int and type(r['tid']) is int and h >= host
                and math.isfinite(t) and t >= streams.get(s, 0), f'{where}: out-of-order boundary {coordinate(r)}')
        streams[s], host = t, h


def invocation(rows, phase, rank, step, mb, inv, rounds, ends, exclusions, waits, joins, preload, where):
    posts = [r for r in rows if r['boundary'] == 'exchange.end']
    ordered_inventory([r['block'] for r in posts], list(range(len(rounds))), where + ' exchange.end')
    handles = []
    for r, ep in zip(posts, rounds, strict=True):
        check_exchange(r['exchange'], rank, step, mb, phase, inv, r['block'])
        require(r['exchange'] == ep, where + ': qualified exchange differs from registered endpoint')
        n = r['handles']
        require(type(n) is int and n in (1, 2), where + ': invalid batch Work count')
        handles.append(n)
    ordered_inventory([coordinate(r) for r in rows], list(expected(phase, handles)), where)
    index = defaultdict(list)
    for r in rows:
        index[coordinate(r)].append(r)
    def one(name, block=None, lane=None):
        r, = index[name, block, lane]
        return r
    def work(name, i):
        return one(name, i, i if phase == 'forward' else 0)
    def finish(role, r):
        ends.append((inv, role, r))
    origin = one('invocation.start')
    finish('between' if inv else 'before', origin)
    base = origin['stream']
    if phase == 'forward':
        lanes = [work('partial.start', i)['stream'] for i in (0, 1)]
        require(lanes[0] == base != lanes[1] and one('join.start')['source_stream'] == lanes[1], where + ': wrong lane/join stream')
        for dependency, block, release, local, resumed, consumer in (
            ('correction', 0, one('correction.release'), one('correction.local'), one('correction.resumed'), lanes[1]),
            ('join', 1, one('join.release'), one('join.start'), one('join.end'), lanes[0])):
            require(local['stream'] == resumed['stream'] == consumer and
                    release['stream'] == lanes[block] and resumed['offset_ms'] + TICK_MS >= release['offset_ms'],
                    where + ': invalid local join')
            frontier = max(local['offset_ms'], work('correction.end', block)['offset_ms'])
            joins.append(dict(invocation=inv, kind=dependency, stream=consumer, local_ms=local['offset_ms'],
                release_ms=release['offset_ms'], resumed_ms=resumed['offset_ms'],
                exposed_after_correction_ms=max(0., min(resumed['offset_ms'],release['offset_ms']) - frontier)))
    else:
        lanes = [base, base]
    require(all(r['stream'] == lanes[r['lane']] for r in rows if r.get('lane') is not None), where + ': role on wrong stream')
    require(all(r['tid'] == origin['tid'] for r in rows), where + ': invocation changed issuing thread')

    for i in range(len(rounds)):
        issue, returned = one('post.issue', i), one('post.return', i)
        require(issue['host_ns'] <= issue['call_ns'] <= returned['call_ns'] <= returned['host_ns']
                and issue['tid'] == returned['tid'], where + ': out-of-order actual post')
        finish('setup' if i == 0 else f'correction.{i-1}', issue)
        finish('transport', returned)
        io0, io1 = one('io.start', i), one('io.end', i)
        for a, b in ((one('validation.start', i), one('validation.end', i)),
                     (one('restore.start', i), io0), (io1, one('restore.end', i))):
            # Different streams do not delimit an interval of device work on either stream.
            if a['stream'] == b['stream']:
                exclusions.append(('validation', a['stream'], a['offset_ms'], b['offset_ms']))
        ready = one('peer.ready', i)
        require(io0['stream'] == ready['stream'] == io1['stream'], where + ': copy changed producer stream')
        for dependency, release in [('preload', preload), ('peer', ready['offset_ms'])]:
            for occurrence, (a, b) in enumerate(zip(index[dependency+'.local', i, None], index[dependency+'.resumed', i, None], strict=True)):
                require(a['stream'] == b['stream'] and release <= b['offset_ms'] + TICK_MS,
                        where + ': dependency resumed before release')
                if dependency == 'peer':
                    require(a['stream'] == lanes[1 if phase == 'forward' else 0], where + ': wrong consuming stream')
                # Only the pending release can stall this stream. Enqueuing a redundant wait is local issue.
                lo = a['offset_ms']; hi = max(lo, min(release, b['offset_ms']))
                waits[len(exclusions)] = dict(invocation=inv, block=i, kind=dependency, occurrence=occurrence,
                    stream=a['stream'], local_ms=lo, release_ms=release, resumed_ms=b['offset_ms'], exposed_ms=0.)
                exclusions.append((dependency+'_wait', a['stream'], lo, hi))
        if phase == 'backward':
            finish(f'partial.{i}', work('partial.start', i))
            finish(f'partial.{i}', index['drain.start', i, None][0])
            finish(f'correction.{i}', work('correction.use', i))
            finish(f'correction.{i}', work('correction.end', i))
    if phase == 'forward':
        for role in ('partial', 'correction'):
            for i in (0, 1):
                # Include switch/issue gaps preceding the first dependent operation, including empty roles.
                if role != 'partial' or i != 0:
                    finish(f'{role}.{i}', work(role+'.start', i))
                if role == 'partial':
                    finish(f'partial.{i}', work('partial.use', i))
                finish(f'{role}.{i}', work(role+'.end', i))
        finish('finish', one('join.end'))
    else:
        finish('correction.1', one('join.end'))
    finish('finish' if phase == 'forward' else 'correction.1', one('invocation.end'))


def conserve(parent, spec, rank, step, cmd_ms):
    phase, mb, rows = parent['phase'], parent['microbatch'], parent['events']
    where = f'rank {rank} step {step} {phase} microbatch {mb}'
    validate_events(rows, where)
    require(rows and rows[0]['boundary'] == 'parent.origin' and rows[0]['offset_ms'] == 0
            and rows[-1]['boundary'] == 'parent.end' and rows[-1]['stream'] == rows[0]['stream'], where + ': missing parent boundary')
    raw = rows[-1]['offset_ms']
    pairs = parent['command_io']
    require(all(0 <= a <= b <= raw for a, b in pairs), where + ': invalid CMD replay bracket')
    require(abs(raw - math.fsum(b-a for a,b in pairs) - cmd_ms) <= .005 + TICK_MS * (1+len(pairs)),
            where + ': independent CMD envelope differs')
    by_inv = defaultdict(list); rounds = defaultdict(list); ends = []; exclusions = []; waits = {}; joins = []
    last_inv = None
    io = None
    command_io = []
    for r in rows:
        n = r['boundary']
        if n == 'io.start':
            require(io is None, where + ': duplicate I/O start')
            io = r
        elif n == 'io.end':
            require(io is not None and r['stream'] == io['stream'], where + ': missing I/O start or wrong stream')
            require(io['command_io'] == r['command_io'], where + ': I/O changed enclosing command')
            if r['command_io']:
                command_io.append([io['offset_ms'], r['offset_ms']])
            exclusions.append(('replay_io', r['stream'], io['offset_ms'], r['offset_ms']))
            io = None
        if r['invocation'] is not None:
            require(last_inv is None or r['invocation'] >= last_inv, where + ': out-of-order invocation')
            last_inv = r['invocation']
            by_inv[last_inv].append(r)
        elif n not in ('io.start', 'io.end'):
            require(r is rows[0] or r is rows[-1], where + ': duplicate or unowned boundary ' + n)
    require(io is None, where + ': missing I/O end')
    require(command_io == pairs, where + ': I/O brackets differ from enclosing CMD')
    require(list(by_inv) == list(range(spec.invocations)), where + ': missing or out-of-order invocation')
    for ep in spec.expected(rank, step, phase, mb):
        if ep['comm_func'] == 'irecv':
            rounds[ep['invocation']].append(ep)
    for i, events in by_inv.items():
        invocation(events, phase, rank, step, mb, i, rounds[i], ends, exclusions, waits, joins, parent['preload_ready_ms'], where+f' invocation {i}')
    ends.append((spec.invocations-1, 'after', rows[-1]))
    # Partition each adjacent serial increment on its issuing stream. Wait has priority inside
    # replay I/O (notably preload); the same nanosecond cannot be subtracted twice.
    start = 0.; roles = defaultdict(float); excluded = Counter()
    for inv, role, r in ends:
        stop = r['offset_ms']; stream = r['stream']
        require(stop >= start, where + f': nonserial or out-of-order boundary {coordinate(r)} after {start}')
        active = [(k, max(a,start), min(b,stop), j) for j,(k,s,a,b) in enumerate(exclusions)
                  if s == stream and max(a,start) < min(b,stop)]
        cuts = sorted({start, stop, *(v for _,a,b,_ in active for v in (a,b))})
        roles[inv,role] += 0.
        for a,b in zip(cuts,cuts[1:]):
            matches = [(k,j) for k,x,y,j in active if x <= a and b <= y]
            if matches:
                k,j = min(matches, key=lambda item: not item[0].endswith('_wait'))
                excluded[k] += b-a
                if k.endswith('_wait'):
                    waits[j]['exposed_ms'] += b-a
            else:
                roles[inv,role] += b-a
        start = stop
    transport = math.fsum(v for (_,role),v in roles.items() if role == 'transport')
    increments = [dict(invocation=i, role=role, elapsed_ms=v) for (i,role),v in roles.items() if role != 'transport']
    elapsed = math.fsum(r['elapsed_ms'] for r in increments)
    remainder = raw - math.fsum([elapsed, transport, *excluded.values()])
    require(abs(remainder) <= TICK_MS, where + ': conservation remainder exceeds event resolution')
    return dict(step=step, phase=phase, microbatch=mb, parent_ms=raw, serial_local_ms=elapsed,
        replay_io_ms=excluded['replay_io'], replay_validation_ms=excluded['validation'],
        exposed_wait_ms=excluded['peer_wait'] + excluded['preload_wait'], transport_ms=transport,
        remainder_ms=remainder, waits=list(waits.values()), local_joins=joins, roles=increments)


def read_business(path, purpose):
    business = json.loads(path.read_bytes())
    ident = business.get('attention_replay', {})
    require(business.get('passed') is True and business.get('execution_completed') is True and
            business.get('timing_mode') == 'on' and ident.get('protocol') == PROTOCOL and
            ident.get('purpose') == purpose and ident.get('report_only') is True, 'wrong run purpose or incomplete replay')
    require((purpose == 'landmarks') == ('landmarks_sha256' in business) and 'budget_diagnostic' not in business,
            'wrong instrument for replay purpose')
    require(ident.get('case') == business.get('case') == 'dense_te_cp2', 'wrong case')
    case = get_case(ident['case']).operand_window(business.get('pilot_steps'))
    rank = business['rank']
    require(type(rank) is int and rank in range(case.world) and ident.get('rank') == rank, 'wrong rank')
    require(ident.get('pilot_steps') == case.pilot_steps and case.pilot_steps in (None, 2)
            and (purpose != 'marker-free' or case.pilot_steps == 2), 'wrong replay window')
    require(re.fullmatch('[0-9a-f]{32}', ident.get('run', '')), 'missing run identity')
    files = case.evidence(); cert = files['qualification'].read_bytes(); qualified = json.loads(cert)
    digest = sha256(cert).hexdigest()
    require(ident.get('qualification_sha256') == business.get('qualification_sha256') == digest
            and qualified.get('case') == case.name and qualified.get('pilot_steps') == case.pilot_steps
            and qualified.get('passed') and qualified.get('execution_completed'), 'wrong qualification')
    require(ident.get('manifest') == seal(qualified['context_manifest']), 'wrong manifest')
    require_release(case, json.loads(files['qualification_submission'].read_bytes()), digest, rank)
    from target_dense_timing_matrix import PYTHON, TARGET
    policies = source_policies(case, TARGET, Path(PYTHON).parents[1] / 'lib/python3.12/site-packages')
    sources = ident['sources']
    for path, policy in policies.items():
        entry = sources.get(str(path), {})
        require(entry.get('policy') == policy and re.fullmatch('[0-9a-f]{64}', entry.get('sha256', '')),
                f'missing source policy or digest: {path}')
        if policy == 'gating':
            require(entry['sha256'] == qualified['context_manifest']['sources'].get(str(path)) == sha256(path.read_bytes()).hexdigest(),
                    f'changed gating source: {path}')
    require(all(ident['hardware'].get(k) for k in ('uuid','name','capability')) and
            all(ident['runtime'].get(k) for k in ('driver','cuda','python','torch','transformer_engine')) and
            'CUDA_DEVICE_MAX_CONNECTIONS' in ident, 'missing hardware or runtime identity')
    window = measured_window(case)
    samples = business['samples']
    require(business['recorded_steps'] == len(samples) == case.steps and business['warmup_steps'] == window.start
            and [s['ordinal'] for s in samples] == list(range(case.steps))
            and [s['ordinal'] for s in samples if s['measured']] == list(window), 'incomplete measured window')
    envelopes = {}
    for s in samples[window.start:]:
        require('capture_error' not in s, 'failed command capture')
        counts = Counter()
        for cmd in s['commands']:
            if cmd['name'] in ('forward_step','backward_step'):
                phase = cmd['name'].removesuffix('_step'); ms = cmd['duration_ms']
                require(math.isfinite(ms) and ms > 0, 'invalid CMD envelope')
                envelopes[s['ordinal'], phase, counts[phase]] = ms
                counts[phase] += 1
        require(counts == dict.fromkeys(('forward','backward'), case.microbatches), 'missing command envelope')
    return ident, business, case, envelopes


def read_sidecar(path, business):
    raw = path.read_bytes(); side = json.loads(raw)
    identity = business['attention_replay']
    for k in ('run','rank','case','manifest','qualification_sha256','purpose','protocol'):
        require(side['identity'].get(k) == identity[k], f'sidecar from another {k}')
    require(side['identity'] == identity, 'sidecar identity differs from business report')
    require(sha256(raw).hexdigest() == business['landmarks_sha256'], 'sidecar digest differs from business report')
    return side


def conservation(path, business_path):
    ident, business, case, commands = read_business(business_path, 'landmarks')
    side = read_sidecar(path, business); spec = protocol(case); result = []
    require([s['step'] for s in side['steps']] == list(measured_window(case)), 'missing or duplicate measured step')
    for step in side['steps']:
        validate_events(step['events'], 'step')
        names = [r['boundary'] for r in step['events']]
        require(names[:3] == ['preload.start', 'preload.ready', 'preload.end'] and
                names[3:] == ['io.start', 'io.end']*((len(names)-3)//2), 'missing or out-of-order step I/O boundary')
        for p in step['parents']:
            key = step['step'], p['phase'], p['microbatch']
            require(key in commands, f'duplicate or unbound parent {key}')
            total = conserve(p, spec, ident['rank'], step['step'], commands.pop(key))
            require(total['waits'] == p.get('wait_exposure') and total['local_joins'] == p.get('local_joins'), 'sidecar wait exposure differs from stream boundaries')
            result.append(total)
    require(not commands, f'missing parents {list(commands)}')
    return dict(protocol=PROTOCOL, report_only=True, rank=ident['rank'], run=ident['run'],
                device_resolution_ms=TICK_MS, parents=result)


def intrusion(marked, control):
    a, _, _, left = read_business(marked, 'landmarks')
    b, _, _, right = read_business(control, 'marker-free')
    require(a['run'] != b['run'], 'duplicate run')
    for k in (a.keys() | b.keys()) - {'run','purpose'}:
        require(a.get(k) == b.get(k), f'intrusion pair differs in {k}')
    require(left.keys() == right.keys(), 'different measured command inventories')
    cells = []
    for key, ms in left.items():
        base = right[key]; diff = ms-base
        cells.append(dict(step=key[0], phase=key[1], microbatch=key[2], marked_ms=ms, marker_free_ms=base,
                          difference_ms=diff, absolute_difference_ms=abs(diff), relative_difference=diff/base))
    def spread(values):
        return dict(min_ms=min(values), median_ms=median(values), max_ms=max(values), population_sd_ms=pstdev(values))
    return dict(rank=a['rank'], marked_run=a['run'], control_run=b['run'], report_only=True,
        basis='Both ordinary on CMD durations: same CMD.replay_io_range exclusions and 0.01 ms rounding.', cells=cells,
        spread={phase:{k:spread([r[k] for r in cells if r['phase']==phase]) for k in
                      ('marked_ms','marker_free_ms','difference_ms')} for phase in ('forward','backward')})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--conservation', nargs=2, type=Path, metavar=('SIDECAR','BUSINESS'))
    modes.add_argument('--intrusion', nargs=2, type=Path, metavar=('MARKED_BUSINESS','MARKER_FREE_BUSINESS'))
    args = parser.parse_args(argv)
    print(json.dumps(conservation(*args.conservation) if args.conservation else intrusion(*args.intrusion),
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
