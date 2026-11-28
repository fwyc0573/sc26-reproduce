"""Pinned SQLite exporter: prove submission, prerequisite, grouped Work and first verified use."""

from collections import defaultdict
from bisect import bisect_left
from typing import NamedTuple

from cp_p2p_protocol import A, ClockMap, operation_order, require
from late_peer_profile import (
    ACTIVITY_TABLES,
    EventRecordings,
    breakdown,
    calls,
    columns,
    compatible_wait_times,
    contained,
    context_device,
    cupti_times,
    known_correlation,
    known_id,
    known_stream,
    time_columns,
    event_chain,
    one,
    record_activities,
    wait_activity,
    check_record_stream,
)


class ProfileIdentityError(ValueError):
    """A database from a different process/rank is not a partial acquisition."""


class ProfileSlotError(ValueError):
    """The rank and wave are known, but one of its NVTX ranges is unusable."""


BASE_ROLES = {'clock0', 'cal0', 'clock1', 'ready', 'post', 'group_end', 'wait', 'consume',
              'clock2', 'held', 'cal1', 'clock3'}


def call_key(api):
    return (api['tid'], api['corr'], api['start'], api['end'])


class WaitSubmission(NamedTuple):
    start: int | None
    end: int | None
    context: int | None
    stream: int | None
    submitter: tuple | None
    ownable: bool


def process_waits(conn, pid):
    """Join by process and correlation, including helper threads and missing submitters."""
    table = 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
    cols = columns(conn, table)
    kind = 'syncType' if 'syncType' in cols else 'null'
    syncs = defaultdict(list)
    for corr, ctx, stream, event, a, b, typ in conn.execute(
        f'select correlationId,contextId,streamId,eventId,{time_columns(cols)},{kind} from {table} where globalPid=?', (pid,)
    ):
        syncs[corr if known_correlation(corr) else None].append(
            (known_id(ctx), known_stream(stream), known_id(event), *cupti_times(a, b), typ))
    apis = defaultdict(list)
    for api_table in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER'):
        api_cols = columns(conn, api_table)
        if not api_cols:
            continue
        destination = ','.join('r.' + c if c in api_cols else 'null' for c in ('contextId', 'streamId'))
        for tid, corr, a, b, name, ctx, stream in conn.execute(
            f'select r.globalTid,r.correlationId,r.start,r.end,s.value,{destination} from {api_table} r '
            'left join StringIds s on s.id=r.nameId where (r.globalTid & ?)=?',
            (~breakdown.GLOBAL_TID_LOCAL_MASK, pid),
        ):
            apis[corr if known_correlation(corr) else None].append(
                ((tid, corr, a, b), name or '', known_id(ctx), known_stream(stream)))

    blockers = ('StreamWaitValue32', 'StreamWaitValue64', 'StreamBatchMemOp', 'WaitExternalSemaphoresAsync',
                'LaunchHostFunc', 'StreamAddCallback')
    def classify(key, name, api_ctx, api_stream, activity, unique):
        ctx, stream, event, a, b, typ = activity or (None,) * 6
        conflict = ((ctx is not None and api_ctx not in (None, ctx)) or
                    (stream is not None and api_stream not in (None, stream)))
        event_wait = 'StreamWaitEvent' in name
        wait_type = typ in (None, 0, 2) or (typ == 3 and stream is not None and event is not None)
        if not event_wait and not any(op in name for op in blockers):
            if not activity:
                return
            if 'Query' in name or 'Synchronize' in name:
                # Nsight 2024.4.2 uses 2 for EventQuery and 3 for both
                # StreamSynchronize and StreamWaitEvent. Check the operands.
                if 'Event' in name:
                    non_wait = (stream is None and event is not None and
                                (typ in (None, 0, 1) or (typ == 2 and 'EventQuery' in name)))
                elif 'Stream' in name:
                    non_wait = stream is not None and event is None and typ in (None, 0, 3)
                else:
                    non_wait = stream is event is None and typ in (None, 0, 4)
                if non_wait and not conflict:
                    return
            elif not (wait_type or (typ == 3 and event is not None)):
                return
        # Both observations must put the submission outside the scan to exclude it.
        api_a, api_b = cupti_times(*key[2:]) if key else (None, None)
        times = (min((t for t in (api_a, a) if t is not None), default=None),
                 max((t for t in (api_b, b) if t is not None), default=None))
        if conflict:
            yield WaitSubmission(*times, None, None, key, False)
        else:
            yield WaitSubmission(*times, ctx if ctx is not None else api_ctx,
                                 stream if stream is not None else api_stream, key,
                                 bool(event_wait and unique and wait_type and compatible_wait_times(api_a, api_b, a, b)))

    for corr in apis.keys() | syncs.keys():
        submissions, activities = apis[corr], syncs[corr]
        if known_correlation(corr) and len(submissions) == 1:
            for activity in activities or [None]:
                yield from classify(*submissions[0], activity, len(activities) == 1)
        else:
            # A missing/ambiguous submitter cannot explain an orphan observation,
            # nor can that observation establish the destination of an API-only wait.
            for submission in submissions:
                yield from classify(*submission, None, False)
            for activity in activities:
                yield from classify(None, '', None, None, activity, False)


class Profile:
    def __init__(self, conn, settings):
        self.conn, self.settings = conn, settings
        self.scopes = defaultdict(dict)
        self.scope_errors = {}
        text = 'coalesce(n.text,s.value)' if 'textId' in columns(conn, 'NVTX_EVENTS') else 'n.text'
        join = 'left join StringIds s on s.id=n.textId' if 'textId' in columns(conn, 'NVTX_EVENTS') else ''
        tids = set()
        for a, b, tid, label in conn.execute(
            f"select start,end,globalTid,{text} from NVTX_EVENTS n {join} where {text} like 't05:%'"
        ):
            try:
                fields = label.split(':', 3)
                prefix, rank, slot = fields[:3]
                rank, slot = int(rank), int(slot)
            except ValueError as exc:
                raise ProfileIdentityError('unidentified NVTX rank or wave') from exc
            if prefix != 't05' or rank != settings['rank']:
                raise ProfileIdentityError('foreign NVTX rank')
            if type(tid) is not int or ((tid >> 24) & 0xFFFFFF, tid & 0xFFFFFF) != (
                settings['pid'], settings['tid']
            ):
                raise ProfileIdentityError('wrong profiler process/thread')
            tids.add(tid)
            scopes = self.scopes[slot]
            name = fields[3] if len(fields) == 4 else ''
            if name in scopes or type(a) is not int or type(b) is not int or a >= b:
                self.scope_errors.setdefault(slot, f'duplicate or invalid NVTX scope: {name}')
            else:
                scopes[name] = dict(start=a, end=b, tid=tid)
        require(tids, 'missing SQLite scope slots')
        if len(tids) != 1:
            raise ProfileIdentityError('ambiguous benchmark TID')
        (tid,) = tids
        self.pid = pid = breakdown.derive_global_pid(tid)
        if columns(conn, 'DIAGNOSTIC_EVENT'):
            require(
                not conn.execute(
                    "select 1 from DIAGNOSTIC_EVENT where (lower(text) like '%events were lost%' or "
                    "lower(text) like '%records dropped%') and (globalPid=? or globalPid is null) limit 1",
                    (pid,),
                ).fetchone(),
                'profiler lost activity',
            )
        self.apis = calls(conn, dict(tid=tid, start=0, end=2**63 - 1))
        self.starts = [r['start'] for r in self.apis]
        self.recordings = EventRecordings(conn, pid)
        self.waits = list(process_waits(conn, pid))
        self.wait_targets = defaultdict(set)
        for w in self.waits:
            if w.submitter is not None:
                self.wait_targets[w.submitter].add((w.context, w.stream))
        self.activities = defaultdict(list)
        self.streams = defaultdict(list)
        for kind, table in ACTIVITY_TABLES.items():
            if not columns(conn, table):
                continue
            name = 's.value' if kind == 'kernel' else "''"
            join = 'left join StringIds s on s.id=k.shortName' if kind == 'kernel' else ''
            for a, b, corr, ctx, dev, stream, kernel in conn.execute(
                f'select start,end,correlationId,contextId,deviceId,streamId,{name} '
                f'from {table} k {join} where globalPid=? order by start',
                (pid,),
            ):
                k = dict(
                    start_ns=a,
                    end_ns=b,
                    corr=corr,
                    context=ctx,
                    device=dev,
                    stream=stream,
                    kernel=kernel,
                    kind=kind,
                )
                if known_correlation(corr):
                    self.activities[corr].append(k)
                self.streams[ctx, dev, stream].append(k)

    def api(self, scope):
        rows = self.apis[bisect_left(self.starts, scope['start']) : bisect_left(self.starts, scope['end'])]
        require(all(contained(r, scope) for r in rows), 'CUDA API crosses owning NVTX boundary')
        return rows

    def kernels(self, scope):
        result = []
        for api in self.api(scope):
            activities = self.activities.get(api['corr'], ()) if known_correlation(api['corr']) else ()
            if 'LaunchKernel' in api['name']:
                require(activities, 'launch without CUDA activity')
            for k in activities:
                require(
                    k['kind'] == 'kernel'
                    and api['result'] == 0
                    and api['start'] <= k['start_ns'] < k['end_ns'],
                    'unidentified device work in measured scope',
                )
                require(
                    context_device(self.conn, self.settings['pid'], k['context'])
                    == k['device']
                    == self.settings['rank'],
                    'kernel does not match rank context/device',
                )
                require('LaunchKernel' in api['name'], 'kernel without a correlated launch API')
                result.append(dict(k, api_start=api['start'], api_end=api['end']))
        require(result, 'missing kernel correlation')
        return result

    def validate_roles(self, slot, stratum, orientation):
        if slot in self.scope_errors:
            raise ProfileSlotError(self.scope_errors[slot])
        names = self.scopes[slot].keys()
        order = operation_order(self.settings['rank'], stratum, orientation)
        required = BASE_ROLES | {'issue.' + op for op in order}
        if names != required:
            raise ProfileSlotError(f'wrong NVTX roles: missing {sorted(required - names)}, '
                                   f'unexpected {sorted(names - required)}')
        return order

    def endpoint(self, slot, raw, stratum=A, orientation=0):
        order = self.validate_roles(slot, stratum, orientation)
        s = self.scopes[slot]
        pid = self.settings['pid']
        clock = ClockMap(
            [
                (s[n]['start'], s[n]['end'], raw['anchors'][n])
                for n in ('clock0', 'clock1', 'clock2', 'clock3')
            ],
            self.settings['resolution_ns'],
        )

        ready = one(self.kernels(s['ready']), 'readiness marker not unique')

        def probe(n):
            k = one(self.kernels(s[n]), 'ambiguous calibration kernel')
            apis = self.api(s[n])
            sync = one(
                (a for a in apis if 'DeviceSynchronize' in a['name'] and a['result'] == 0),
                'GPU calibration marker lacks proven completion',
            )
            require(
                sync['start'] >= k['api_end'] and sync['end'] >= k['end_ns'], 'unordered GPU calibration sync'
            )
            target = (ready['context'], ready['device'])
            require((k['context'], k['device']) == target, 'calibration marker on foreign context/device')
            table = 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
            device = 'deviceId' if 'deviceId' in columns(self.conn, table) else 'null'
            rows = []
            if known_correlation(sync['corr']):
                rows = self.conn.execute(f'select contextId,{device} from {table} where globalPid=? and correlationId=? '
                                         "and typeof(correlationId)='integer'", (self.pid, sync['corr'])).fetchall()
            api_ctx = sync.get('context')
            if api_ctx is not None:
                require((api_ctx, context_device(self.conn, pid, api_ctx)) == target,
                        'calibration fence on foreign context/device')
            if rows:
                require(all((ctx, context_device(self.conn, pid, ctx)) == target and reported in (None, 0, target[1])
                            for ctx, reported in rows), 'calibration fence on foreign context/device')
            elif api_ctx is None:
                # Same-thread current-device marker immediately followed by its fence:
                # no intervening CUDA call can have switched the current context.
                adjacent = (any(known_correlation(a['corr']) and a['corr'] == k['corr'] and 'cudaLaunchKernel' in a['name'] for a in apis)
                            and not any(k['api_start'] < a['start'] <= sync['start'] and a != sync for a in apis))
                if not adjacent:
                    contexts = set(self.conn.execute('select contextId,deviceId from TARGET_INFO_CUDA_CONTEXT_INFO '
                                                     'where processId=?', (pid,)))
                    require(contexts == {target}, 'ambiguous calibration fence context')
            return dict(gpu_ns=[k['start_ns'], k['end_ns']], raw_ns=raw['probes'][n],
                        fence_ns=[sync['start'], sync['end']])

        calibration = {name: probe(name) for name in ('cal0', 'held', 'cal1')}
        clock.calibrate([calibration['cal0'], calibration['cal1']], [calibration['held']])
        use = one(self.kernels(s['consume']), 'consumer kernel not unique')
        require(
            'indexselect' in use['kernel'].lower() or 'index_select' in use['kernel'].lower(),
            'unidentified sentinel gather',
        )
        require(
            s['cal0']['end'] <= s['ready']['start']
            and s['ready']['end'] <= s['post']['start']
            and contained(s['group_end'], s['post'])
            and s['post']['end'] <= s['wait']['start']
            and s['wait']['end'] <= s['consume']['start'],
            'wrong Work scope order',
        )
        kernels = self.kernels(s['group_end'])
        post = self.api(s['post'])
        # Nsight shortName and the pinned libnccl identify the actual device function.
        # A grouped send+recv may share one launch or split into two distinct launches.
        require(all((k['kernel'] or '').partition('(')[0] == 'ncclDevKernel_SendRecv' for k in kernels),
                'group-end kernel is not the registered NCCL SendRecv')
        require(len({k['corr'] for k in kernels}) == len(kernels) <= len(order),
                'SendRecv launches exceed or cannot be attributed to the registered operations')
        ctx, dev, pg = one(
            {(k['context'], k['device'], k['stream']) for k in kernels}, 'ambiguous PG kernel stream'
        )
        require(
            all((k['context'], k['device']) == (ctx, dev) for k in (ready, use))
            and len({pg, ready['stream'], use['stream']}) == 3,
            'wrong ready, PG or consuming stream',
        )
        for stream in (pg, ready['stream'], use['stream']):
            pri = one(
                {
                    v
                    for (v,) in self.conn.execute(
                        'select priority from TARGET_INFO_CUDA_STREAM where processId=? '
                        'and contextId=? and streamId=?',
                        (pid, ctx, stream),
                    )
                },
                'unresolved stream priority',
            )
            require(pri == 0, 'different stream priority')
        group = s['group_end']
        dependencies = []
        owned_waits = set()
        endpoint_streams = {(ctx, st) for st in (pg, ready['stream'], use['stream'])}

        def relevant_wait(api, streams):
            targets = self.wait_targets.get(call_key(api))
            return not targets or any(c in (None, ec) and st in (None, es)
                                      for c, st in targets for ec, es in streams)

        def endpoint_apis(scope):
            return [a for a in self.api(scope) if 'StreamWaitEvent' not in a['name'] or relevant_wait(a, endpoint_streams)]

        prev = s['post']['start']
        for op in order:
            scope = s['issue.' + op]
            require(
                contained(scope, s['post']) and prev <= scope['start'] and scope['end'] <= group['start'],
                'wrong c10d operation order',
            )
            apis = endpoint_apis(scope)
            rec = one((a for a in apis if 'EventRecord' in a['name']), 'missing or ambiguous c10d record')
            wait = one((a for a in apis if 'StreamWaitEvent' in a['name']), 'missing or ambiguous c10d wait')
            require('EventRecordWithFlags' in rec['name'], 'prerequisite is not the pinned c10d stream record')
            require(rec['result'] == wait['result'] == 0 and rec['end'] <= wait['start'],
                    'failed or unordered c10d prerequisite')
            dep = wait_activity(self.conn, pid, wait, 'missing PG prerequisite wait')
            require((dep['context'], dep['device'], dep['stream']) == (ctx, dev, pg), 'PG wait on wrong stream')
            check_record_stream(self.conn, self.pid, rec, ctx, dev, ready['stream'],
                                'wrong c10d prerequisite record stream', wait=dep)
            self.recordings.prove_source(rec, dep)
            owned_waits.add(call_key(wait))
            dependencies.append([rec, wait, dep])
            prev = scope['end']
        first = min(k['api_start'] for k in kernels)
        last = max(k['api_end'] for k in kernels)
        group_apis = self.api(group)
        chain = event_chain(
            self.conn, group, s['wait'], kernels, post + endpoint_apis(s['wait']), [use], False, pid, self.recordings
        )
        owned_waits.add(call_key(chain['wait']['call']))
        plain = [a for a in group_apis if a['name'].split('_')[0] == 'cudaEventRecord']
        prepares = [a for a in plain if a['end'] <= first]
        finish = one((a for a in plain if a['start'] >= last), 'missing or ambiguous NCCL finish record')
        require(prepares and len(plain) == len(prepares) + 1, 'missing or unordered NCCL prepare record')

        # Prepare records identify the internal streams before we classify group waits.
        records = {}
        for rec in plain:
            rc, rd, stream, eid = one(record_activities(self.conn, self.pid, rec), 'missing NCCL record activity')
            require((rc, rd) == (ctx, dev), 'wrong NCCL record context/device')
            records[call_key(rec)] = stream, eid
        internal_streams = {records[call_key(rec)][0] for rec in prepares}
        require(len(internal_streams) == len(prepares) and all(known_id(st) is not None for st in internal_streams)
                and internal_streams.isdisjoint((pg, ready['stream'], use['stream'])), 'wrong NCCL prepare sequence')
        group_streams = endpoint_streams | {(ctx, st) for st in internal_streams}

        def plain_stream(rec, wait):
            stream, eid = records[call_key(rec)]
            require(rec['result'] == wait['call']['result'] == 0 and rec['end'] <= wait['call']['start']
                    and (eid is None or eid == wait['event']),
                    'wrong NCCL record order, context or event')
            self.recordings.prove_source(rec, wait)
            return stream

        waits = [wait_activity(self.conn, pid, a, 'missing group wait activity') for a in group_apis
                 if 'StreamWaitEvent' in a['name'] and relevant_wait(a, group_streams)]
        pg_waits = [w for w in waits if (w['context'], w['stream']) == (ctx, pg)]
        require(len(prepares) == len(pg_waits), 'unexplained PG wait or missing NCCL prepare wait')
        internal = []
        prev = group['start']
        for rec, dep in zip(prepares, pg_waits):
            wait = dep['call']
            plain_stream(rec, dep)
            require(prev <= rec['start'] and wait['end'] <= first, 'wrong NCCL prepare sequence')
            owned_waits.add(call_key(wait))
            internal.append([rec, wait, dep])
            prev = wait['end']
        # On the uncaptured path one finish record on PG advances the internal streams.
        finishes = [w for w in waits if w['context'] == ctx and w['stream'] in internal_streams]
        require(len(finishes) == len(internal_streams) and {w['stream'] for w in finishes} == internal_streams,
                'missing or ambiguous NCCL finish wait')
        # ncclLaunchPrepare and ncclLaunchFinish both record sharedRes->scratchEvent.
        # Even on schemas without a record-side ID, the corresponding wait IDs are visible.
        scratch_events = {dep['event'] for dep in pg_waits + finishes}
        require(len(scratch_events) == 1 and None not in scratch_events, 'wrong NCCL scratch event')
        for dep in finishes:
            require(plain_stream(finish, dep) == pg and dep['call']['end'] <= chain['record']['call']['start'],
                    'wrong NCCL finish stream or Work order')
            owned_waits.add(call_key(dep['call']))

        # cal0 drains the device. From that fence through consumer submission every
        # stream wait capable of delaying this batch needs an identified submitter.
        streams = internal_streams | {pg, ready['stream'], use['stream']}
        for a, b, context, stream, key, ownable in self.waits:
            if (context is None or context == ctx) and (stream is None or stream in streams):
                if (b is None or b >= calibration['cal0']['fence_ns'][0]) and (a is None or a <= use['api_end']):
                    require(ownable and key in owned_waits, 'unexplained wait on measured stream')
        require(ready['end_ns'] <= min(k['start_ns'] for k in kernels), 'no ordered local PG prerequisite')
        # The producer and consumer streams are otherwise idle. Refuse foreign work,
        # including an unowned kernel on a helper thread or a second NCCL stream.
        ids = {k['corr'] for k in [ready, *kernels, use]}
        for (_, device, _), activities in self.streams.items():
            if device == dev:
                require(
                    not any(
                        (not known_correlation(k['corr']) or k['corr'] not in ids)
                        and k['start_ns'] < use['end_ns']
                        and k['end_ns'] > s['ready']['start']
                        for k in activities
                    ),
                    'unrelated activity in measured device interval',
                )
        # No independent local gate: use the full submission/eligibility envelope. Kernel start
        # is an upper witness, never treated as the exact post. The gather read is inside its kernel.
        post_lo = max(clock.gpu(ready['end_ns'])[0], clock.host(s['group_end']['start'])[0])
        host_witness = max(clock.gpu(ready['end_ns'])[1], clock.host(group['end'])[1])
        # All submissions in the batch must be eligible. The first of several
        # kernels is insufficient; a late host return cannot undo device evidence.
        device_witness = max(clock.gpu(k['start_ns'])[1] for k in kernels)
        post_hi = min(host_witness, device_witness)
        require(post_lo <= post_hi, 'contradictory effective-post witnesses')
        release = [
            max(
                clock.gpu(max(k['end_ns'] for k in kernels))[0],
                clock.host(chain['record']['call']['start'])[0],
            ),
            clock.gpu(use['end_ns'])[1],
        ]
        interiors = [[clock.gpu(k['start_ns'])[1], clock.gpu(k['end_ns'])[0]] for k in kernels]
        return dict(
            post=[post_lo, post_hi],
            release=release,
            device=[x for x in interiors if x[0] < x[1]],
            ready=ready,
            kernels=kernels,
            consumer=use,
            dependency=dependencies,
            nccl_internal_dependencies=internal,
            nccl_finish=dict(record=finish, waits=finishes),
            post_upper_witness_ns=dict(host=host_witness, device=device_witness),
            completion=chain,
            host_anchors=clock.anchors,
            raw_resolution_ns=clock.resolution,
            gpu_resolution_allowance_ns=clock.gpu_resolution_ns,
            gpu_residuals=clock.gpu_anchors,
            calibration=calibration,
            held_slack_ns=clock.held_slack,
        )
