"""Ask whether a capture can attribute the late-peer drain and join waits to their event records.

The late-peer diagnostic refuses with "ambiguous completion: no unique grouped Work event" when it
cannot name the CUDA event a wait consumes. This reads an exported Nsight Systems capture and
reports, per rank, two things: whether CUPTI emitted an event identity for each record API, and
whether the instrument's own NVTX ranges already bracket each record with the wait that consumes it.
"""
import argparse
import json
from pathlib import Path
import sqlite3

PURPOSE = 'native-late-peer-order'
RECORD_APIS = ('cudaEventRecord_v3020', 'cudaEventRecordWithFlags_v11010')
WAIT_APIS = ('cudaStreamWaitEvent_v3020', 'cudaEventQuery_v3020', 'cudaStreamSynchronize_v3020')


def connect(path):
    return sqlite3.connect(f'file:{path}?mode=ro', uri=True)


def api_identity(db):
    """Per record/wait API: call count, and how many carry an event identity in an activity row."""
    rows = db.execute(
        '''select s.value, count(*),
                  sum(case when ce.correlationId is not null then 1 else 0 end),
                  sum(case when sy.correlationId is not null then 1 else 0 end)
           from CUPTI_ACTIVITY_KIND_RUNTIME r
           join StringIds s on s.id = r.nameId
           left join CUPTI_ACTIVITY_KIND_CUDA_EVENT ce on ce.correlationId = r.correlationId
           left join CUPTI_ACTIVITY_KIND_SYNCHRONIZATION sy on sy.correlationId = r.correlationId
           where s.value in (%s) group by 1''' % ','.join('?' * len(RECORD_APIS + WAIT_APIS)),
        RECORD_APIS + WAIT_APIS).fetchall()
    return {name: dict(calls=calls, event_rows=events, sync_rows=syncs)
            for name, calls, events, syncs in rows}


def unrecorded_events(db):
    waited = {r[0] for r in db.execute(
        'select distinct eventId from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where eventId is not null')}
    recorded = {r[0] for r in db.execute('select distinct eventId from CUPTI_ACTIVITY_KIND_CUDA_EVENT')}
    return dict(waited=len(waited), recorded=len(recorded), waited_never_recorded=len(waited - recorded))


def ranges(db, event):
    like = f'{PURPOSE}|event={event}'
    return db.execute(
        'select text, start, end, globalTid from NVTX_EVENTS where text = ? or text like ? order by start',
        (like, like + '|%')).fetchall()


def contained(db, tid, start, end):
    return db.execute(
        '''select s.value, r.correlationId, sy.eventId, sy.streamId
           from CUPTI_ACTIVITY_KIND_RUNTIME r
           join StringIds s on s.id = r.nameId
           left join CUPTI_ACTIVITY_KIND_SYNCHRONIZATION sy on sy.correlationId = r.correlationId
           where r.globalTid = ? and r.start >= ? and r.end <= ?
             and s.value in (%s) order by r.start''' % ','.join('?' * len(RECORD_APIS + WAIT_APIS)),
        (tid, start, end) + RECORD_APIS + WAIT_APIS).fetchall()


def bracketing(db, event):
    """For each NVTX range of this event, the record and wait APIs it brackets on its own thread."""
    out = []
    for text, start, end, tid in ranges(db, event):
        calls = contained(db, tid, start, end)
        out.append(dict(
            label=text,
            records=[c[1] for c in calls if c[0] in RECORD_APIS],
            waits=[dict(correlation=c[1], event=c[2], stream=c[3]) for c in calls if c[0] in WAIT_APIS]))
    return out


def rank_report(path):
    with connect(path) as db:
        report = dict(capture=str(path), api_identity=api_identity(db), events=unrecorded_events(db))
        for event in ('drain', 'join'):
            report[event] = bracketing(db, event)
    for event in ('drain', 'join'):
        rows = report[event]
        report[f'{event}_unique_pairing'] = bool(rows) and all(
            len(r['waits']) == 1 and len({w['event'] for w in r['waits']}) == 1 for r in rows)
        report[f'{event}_wait_events_distinct'] = len(
            {w['event'] for r in rows for w in r['waits']}) == sum(len(r['waits']) for r in rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True, help='directory of exported <rank>.sqlite files')
    parser.add_argument('--output', type=Path, required=True, help='where to write the JSON report')
    args = parser.parse_args()

    captures = sorted(args.directory.glob('rank*.sqlite'))
    if not captures:
        raise SystemExit(f'no rank*.sqlite under {args.directory}')
    report = {c.stem: rank_report(c) for c in captures}
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))

    for name, rank in report.items():
        identity = rank['api_identity']
        print(f'{name}:')
        for api, counts in sorted(identity.items()):
            print(f"  {api:34s} calls={counts['calls']:>6d} event_rows={counts['event_rows']:>6d} "
                  f"sync_rows={counts['sync_rows']:>6d}")
        print(f"  waited={rank['events']['waited']} recorded={rank['events']['recorded']} "
              f"never_recorded={rank['events']['waited_never_recorded']}")
        for event in ('drain', 'join'):
            print(f"  {event}: ranges={len(rank[event])} unique_pairing={rank[f'{event}_unique_pairing']} "
                  f"wait_events_distinct={rank[f'{event}_wait_events_distinct']}")
    print(f'\nwrote {args.output}')


if __name__ == '__main__':
    main()
