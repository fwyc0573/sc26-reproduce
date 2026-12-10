"""The final-stage MIN, MAX and loss SUM have indistinguishable operation names."""
import json
from pathlib import Path
import sqlite3

import pytest


@pytest.mark.parametrize('change', ['original', 'insert_collective', 'drop_loss', 'wrong_width',
                                    'wrong_thread', 'straddling_scope', 'crossed_commands', 'extra_read'])
def test_rank4_scalar_tail(monkeypatch, change):
    here = Path(__file__).resolve().parent
    monkeypatch.syspath_prepend(str(here.parents[1] / 'integration/megatron_fidelity'))
    from analyze_nsys_launches import analyze
    from expert_overlap_scalars import scalar_witness

    trace = json.loads((here / 'fixtures/expert_overlap_scalar_tail.json').read_text())
    tid = trace['tid']
    with sqlite3.connect(':memory:') as db:
        db.executescript('''CREATE TABLE NVTX_EVENTS(start,end,globalTid,text);
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY,value);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,globalTid,correlationId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,streamId,globalPid,correlationId,demangledName);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,streamId,globalPid,correlationId,copyKind,bytes);''')
        db.executemany('INSERT INTO NVTX_EVENTS VALUES (?,?,?,?)', [(a,b,tid,t) for a,b,t in trace['nvtx']])
        db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?)', trace['api'])
        for kind, rowid, *values in trace['device']:
            if kind == 'kernel':
                db.execute('INSERT INTO StringIds VALUES (?,?)', (rowid, values[-1]))
                values[-1] = rowid
            fields = ','.join('?' for _ in [rowid,*values])
            db.execute(f'INSERT INTO CUPTI_ACTIVITY_KIND_{kind.upper()}(rowid,start,end,streamId,globalPid,'
                       f'correlationId,{"demangledName" if kind == "kernel" else "copyKind,bytes"}) VALUES ({fields})',
                       [rowid,*values])
        uid = 'cmd-13b99b7cb2b8'  # The original last-stage loss SUM (after MAX).
        a,b,text = db.execute('SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE ?', ('%'+uid+'%',)).fetchone()
        if change == 'drop_loss':
            db.execute('DELETE FROM NVTX_EVENTS WHERE text=?', (text,))
        elif change == 'insert_collective':
            db.execute('INSERT INTO NVTX_EVENTS VALUES (?,?,?,?)', (b+1,b+2,tid,text.replace(uid,'another')))
        elif change == 'crossed_commands':
            db.execute('INSERT INTO NVTX_EVENTS VALUES (?,?,?,?)', (a+1,b+1,tid,text.replace(uid,'crossing')))
        elif change == 'wrong_width':
            db.execute('UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=8 WHERE rowid=8816')
        elif change == 'wrong_thread':
            db.execute('UPDATE NVTX_EVENTS SET globalTid=globalTid+1 WHERE text=?', (text,))
        elif change == 'straddling_scope':
            t, = db.execute('SELECT start FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=2127917').fetchone()
            db.execute("UPDATE NVTX_EVENTS SET end=? WHERE text LIKE 'aten::item%' AND start<=? AND end>?", (a+1,t,t))
        elif change == 'extra_read':
            db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY SELECT start,end,streamId,globalPid,123,copyKind,bytes '
                       'FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE rowid=8820')
            db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME SELECT start+1,globalTid,123 FROM '
                       'CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=2127917')
        step, = analyze(db, 'dense_native_sample', warmup_steps=5, residual_witness=scalar_witness)['steps']
        actual = sorted([e['activity'], e['activity_id'], e['residual_role']]
                        for e in step['unknown_activities'] if 'residual_role' in e)
        assert actual == (sorted(trace['roles']) if change == 'original' else [])
