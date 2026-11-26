"""Adversarial CPU controls for the diagnostic reader, freeze and numerical consumer."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest.mock import patch

from context_budget import (ForwardLanes, STRATEGIES, bound_budget, compare_held, digest, freeze, pool,
                            readiness_summary, report_profile, source_classes)
from context_budget_protocol import budget_windows, measured_window
from context_operands import protocol, seal


def launch_controls(case, pair, refused):
    from analyze_nsys_launches import analyze
    from context_budget import observed_phase_producer
    business, db = pair
    window = measured_window(case); uid = f'r0-{window.start}-forward-0'
    diagnostic = json.loads(business.read_bytes())['budget_diagnostic']
    opt = dict(strategy=STRATEGIES[case.context_operands], rank=0, degree=case.cp,
               invocations=protocol(case).invocations, microbatches=case.microbatches,
               run=diagnostic['run'], observed_phases=observed_phase_producer(diagnostic['sources']))
    result = {}
    with sqlite3.connect(':memory:') as conn, sqlite3.connect(db.as_uri()+'?mode=ro', uri=True) as source:
        source.backup(conn)
        def run(): return analyze(conn, 'dense_native_sample', warmup_steps=window.start, budget=opt)
        parent = conn.execute('SELECT text FROM NVTX_EVENTS WHERE text LIKE ? ORDER BY length(text) LIMIT 1',
                              ('%cmd_uid='+uid+'%',)).fetchone()[0]
        opt_cmd = parent.replace('forward_step','optimizer_step').replace(uid,'optimizer-uid')
        def add_cmd(start, end, label): conn.execute('INSERT INTO NVTX_EVENTS VALUES(?,?,1,?)', (start, end, label))
        for key, col, pos, corr in [('short_prefix','start',17,1), ('short_tail','end',417,146)]:
            conn.execute(f'UPDATE NVTX_EVENTS SET {col}=? WHERE text LIKE ? AND text LIKE ?',
                         (pos, 'cmd_trace|%', '%cmd_uid='+uid+'%'))
            result[key] = refused(run, f'correlation {corr} tid 1'); conn.rollback()
        for key, label in [('foreign_compute_under_comm', parent.replace('forward_step', 'all_reduce')
                            .replace(uid, 'cmd-abcdef987654').replace('batch=0', 'batch=None')+'|phase=comm'),
                           ('foreign_compute_under_io', 'scaling_replay_io|rank=0')]:
            add_cmd(15,17,opt_cmd+'|phase=compute'); add_cmd(16,17,label)
            result[key] = refused(run, 'Conflicting launch owners for correlation 1 tid 1'); conn.rollback()
        add_cmd(16,17,opt_cmd+'|phase=compute')
        result['conflict'] = refused(run, 'Conflicting launch owners for correlation 1 tid 1')
        add_cmd(16,17,opt_cmd)  # matching nested parent + phase: a legitimate exclusion
        # Also launch on the step thread in the gap between two attention commands.
        edge = conn.execute('SELECT end FROM NVTX_EVENTS WHERE text=?',(parent,)).fetchone()[0]
        add_cmd(edge,edge+1,opt_cmd); add_cmd(edge,edge+1,opt_cmd+'|phase=compute')
        conn.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(?,1,999998)',(edge,))
        conn.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(9999988000,9999989000,17,0,999998)')
        step = run()['steps'][window.start]; rows = {r['correlation_id']:r for r in step['activities']}
        for key,corr in [('nested_optimizer',1),('between_commands',999998)]:
            owner = rows[corr]['budget_owner']; assert (owner['op'],owner['cmd_uid'],owner['role']) == ('optimizer_step','optimizer-uid','outside_parent')
            result[key] = owner
        worker = next(r for r in rows.values() if r['launch_tid']==2 and r['budget_owner']['role']=='partial.0')
        result['worker'] = {k:worker[k] for k in ('launch_tid','correlation_id','budget_owner')}; conn.rollback()
        start = step['start_ns']
        for key,a,b in [('before',start-7,start-6), ('straddling',start-1,start+1), ('inside',start+1,start+2)]:
            conn.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,17,0,999999)',(a,b))
            if key=='before':
                orphan, = [r for r in run()['orphans_before_window'] if r['correlation']==999999]; assert (orphan['start_ns'],orphan['end_ns'])==(a,b)
                result['orphan_'+key] = orphan
            else: result['orphan_'+key] = refused(run,'correlations [999999]')
            conn.rollback()
    return result


def training_launch_controls(case, directory, rank, refused):
    """Replay the training call order with one TE invocation per parent and late device completions."""
    from contextlib import ExitStack
    from types import SimpleNamespace
    from analyze_nsys_launches import analyze
    from context_budget import observed_phase_producer, source_snapshot
    from probe_context_budget import Profile, attention_parent, causal_pair, CopyCompletion, fake_pair

    p = Profile(rank)
    p.unit = 1000
    p.step, p.phase, p.mb, p.inv = 1, None, None, None
    cp = SimpleNamespace(active=True, rank=rank, ordinal=p.step, parent=SimpleNamespace())
    cap = SimpleNamespace(warmup_steps=1, active_command=SimpleNamespace())
    te = fake_pair(p, cp)
    run_id = f'{rank+1:032x}'
    def command(op, mb=None, phase=None, state='steady'):
        uid = f'cmd-{p.host:012x}'
        tag = f'cmd_trace|rank={rank}|op={op}|state={state}|stage={rank//2}|batch={mb}|iter=1|cmd_uid={uid}'
        return tag if phase is None else tag+'|phase='+phase

    def boundary(op, mb=None, phase=None):
        with p.range(command(op, mb, phase)):
            pass

    def aten(kind, *stack):
        with ExitStack() as scopes:
            for op in stack:
                scopes.enter_context(p.range('aten::'+op+', op_id = 1'))
            p.launch('step_bookkeeping', activity=kind)

    def construct(): aten('MEMCPY', 'to', '_to_copy', 'copy_')
    def read(): aten('MEMCPY', 'item', '_local_scalar_dense')
    def reduction(): boundary('all_reduce', phase='comm')
    def pipeline(): boundary('_communicate', phase='comm')
    def forward(mb):
        boundary('get_batch', mb)
        attention_parent(p, cp, cap, te, 'forward', mb, 1, False)
    def backward(mb): attention_parent(p, cp, cap, te, 'backward', mb, 1, False)

    captures = []
    corr = {0: 483089, 3: 355480}[rank]
    with causal_pair(te, cp, cap, p, CopyCompletion, run_id), p.range(f'dense_native_sample|rank={rank}|sample=1'):
        boundary('optimizer_step', phase='compute')
        wrong_gap = p.host + 5
        p.host += 10
        boundary('optimizer_step', phase='compute')
        aten('KERNEL', 'zeros', 'zero_', 'fill_')
        zeros = p.launches[-1]
        if rank == 3: pipeline()
        for mb in range(4):
            forward(mb)
            if rank == 3: boundary('loss_func', mb)
            elif mb == 0: pipeline()
            aten('KERNEL', 'add_')
            if rank == 3:
                backward(mb); pipeline()
            elif mb:
                pipeline(); backward(mb-1)
        if rank == 0:
            pipeline(); backward(3)
        dp = command('dp_allreduce', 0, state='finalize')
        with p.range(dp), p.range(dp+'|phase=compute'), p.range(dp+'|phase=comm'):
            for op in ('all_reduce', 'broadcast'):
                tag = command(op, phase='comm', state='cooldown' if rank == 0 else 'steady')
                with p.range(tag):
                    if op == 'all_reduce':
                        with p.range(f'scaling_replay_io|rank={rank}'):
                            aten('KERNEL', 'add_')
                    else:
                        p.launch('communication')
                    captures.append((tag, p.launches[-1][-1]))
        construct(); reduction(); read(); construct(); boundary('broadcast', phase='comm'); read()
        boundary('optimizer_step', 0); read(); construct(); reduction(); read(); read(); construct(); reduction(); read(); read()
        if rank == 3:
            aten('KERNEL', 'vstack', 'cat'); aten('KERNEL', 'sum'); reduction(); aten('KERNEL', 'div')
    path = directory/f'training-rank{rank}.sqlite'
    p.db(path)
    opt = dict(strategy=STRATEGIES[case.context_operands], rank=rank, degree=case.cp, invocations=1,
               microbatches=4, run=run_id, training_schedule=True, observed_phases=observed_phase_producer(source_snapshot(case)[1]))
    with sqlite3.connect(path) as db:
        collective, original = captures[0]
        for table in ('RUNTIME', 'KERNEL'):
            db.execute(f'UPDATE CUPTI_ACTIVITY_KIND_{table} SET correlationId=? WHERE correlationId=?', (corr, original))
        db.commit()
        def run(**changes): return analyze(db, 'dense_native_sample', warmup_steps=1, budget=opt | changes)['steps'][0]
        step = run(); report = step['budget']; excluded = report['exclusions']['step_bookkeeping']
        assert step['qualified'] and not step['unknown_activities']
        assert excluded['count'] == (16 if rank == 0 else 19)
        assert sum(g['count'] for g in report['step_bookkeeping']) == excluded['count']
        assert len(report['collectives']) == 2
        for r, (tag, _), role in zip(report['collectives'], captures, ('replay_io', 'communication'), strict=True):
            assert r['issuer'] == dict(op='dp_allreduce', cmd_uid=dp.split('cmd_uid=')[1])
            assert r['collective'] == dict(op=tag.split('|op=')[1].split('|')[0], cmd_uid=tag.split('cmd_uid=')[1].split('|')[0])
            assert r['role'] == role
        assert report['collectives'][0]['correlation_id'] == corr
        result = dict(witnessed_gap=excluded, nested_collectives=report['collectives'])
        # An entered optimizer between the DP command and the collective starts a new ownership level.
        left, right = db.execute('SELECT start,end FROM NVTX_EVENTS WHERE text=?', (collective,)).fetchone()
        nested = command('optimizer_step', 0, state='finalize')
        for label in (nested, nested+'|phase=compute', nested+'|phase=comm'):
            db.execute('INSERT INTO NVTX_EVENTS VALUES(?,?,1,?)', (left, right, label))
        owner = run()['budget']['collectives'][0]
        assert owner['issuer'] == dict(op='optimizer_step', cmd_uid=nested.split('cmd_uid=')[1])
        assert owner['role'] == 'replay_io' and owner['collective'] == report['collectives'][0]['collective']
        result['entered_collective_issuer'] = owner; db.rollback()
        for key, tag in [('invented_comm', collective.replace('all_reduce', 'invented')),
                         ('wrong_child_stage', collective.replace(f'stage={rank//2}', 'stage=9')),
                         ('wrong_child_rank', collective.replace(f'rank={rank}', 'rank=9')),
                         ('wrong_child_iteration', collective.replace('iter=1', 'iter=2'))]:
            db.execute('UPDATE NVTX_EVENTS SET text=? WHERE text=?', (tag, collective))
            result[key] = refused(run, f'Conflicting launch owners for correlation {corr}'); db.rollback()
        result['unregistered_producer'] = refused(lambda: run(observed_phases=False), f'Conflicting launch owners for correlation {corr}')
        db.execute('UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET globalTid=3 WHERE correlationId=?', (corr,))
        db.execute('UPDATE NVTX_EVENTS SET globalTid=3 WHERE text=?', (collective,))
        result['collective_wrong_thread'] = refused(run, f'Conflicting launch owners for correlation {corr} tid 3'); db.rollback()
        # Move the complete zeros stack and its API together, retaining the recognizable ancestry.
        delta = wrong_gap - zeros[0]
        db.execute('UPDATE NVTX_EVENTS SET start=start+?,end=end+? WHERE start<=? AND end>? AND text LIKE ?',
                   (delta, delta, zeros[0], zeros[0], 'aten::%'))
        db.execute('UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET start=start+? WHERE correlationId=?', (delta, zeros[2]))
        result['wrong_position'] = refused(run, f'correlation {zeros[2]} tid 1'); db.rollback()
        db.execute('DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE correlationId=?', (zeros[2],))
        result['missing_count'] = refused(run, 'expected one gap with 1 activities'); db.rollback()
        for table in ('KERNEL', 'RUNTIME'):
            cols = 'start,end,streamId,globalPid' if table == 'KERNEL' else 'start,globalTid'
            db.execute(f'INSERT INTO CUPTI_ACTIVITY_KIND_{table} SELECT {cols},999999 FROM CUPTI_ACTIVITY_KIND_{table} WHERE correlationId=?', (zeros[2],))
        result['extra_count'] = refused(run, 'expected one gap with 1 activities');
        db.execute('UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET globalTid=3 WHERE correlationId=999999')
        db.execute('INSERT INTO NVTX_EVENTS SELECT start,end,3,text FROM NVTX_EVENTS WHERE start<=? AND end>? AND text LIKE ?',
                   (zeros[0], zeros[0], 'aten::%'))
        result['same_time_wrong_thread'] = refused(run, 'correlation 999999 tid 3'); db.rollback()
        db.execute('INSERT INTO NVTX_EVENTS SELECT start,end,globalTid,text FROM NVTX_EVENTS WHERE text LIKE ?', ('aten::zeros,%',))
        result['ambiguous_stack'] = refused(run, f'correlation {zeros[2]} tid 1'); db.rollback()
        db.execute("UPDATE NVTX_EVENTS SET start=? WHERE text LIKE 'aten::zeros,%'", (step['start_ns']+1,))
        result['stack_crosses_command'] = refused(run, f'correlation {zeros[2]} tid 1'); db.rollback()
        if rank == 3:
            start = step['start_ns'] - 5
            for i, op in enumerate(('loss_func', 'backward_step')):
                tag = command(op, 0)
                db.execute('INSERT INTO NVTX_EVENTS VALUES(?,?,1,?)', (start+2*i, start+2*i+1, tag))
            db.execute('UPDATE NVTX_EVENTS SET start=? WHERE text=?', (start-1, step['label']))
            result['ambiguous_gap'] = refused(run, 'found 2 gaps'); db.rollback()
        db.execute("UPDATE NVTX_EVENTS SET text=replace(text,'|cmd_uid=', '|cmd_uid=foreign-') WHERE globalTid=2 AND text LIKE '%autograd_node=%'")
        result['invented_worker_cmd'] = refused(run, 'autograd provenance does not identify an entered command'); db.rollback()
        return result


def inventory_controls(case, directory, budget, refused):
    result = {}; held = budget_windows(case)[1]; path = directory/'incomplete.json'
    for label, token in [('one_parent', 'parent inventory'), ('all_held', 'parent inventory'),
                         ('landmark','join'), ('exchange', 'exchange inventory'), ('invocation','role inventory'),
                         ('first_prefix','before'), ('last_tail','after')]:
        b = deepcopy(budget); held_samples = [s for s in b['samples'] if s['step'] in held]
        parents = held_samples[0]['parents']; p = parents[0]
        if label=='one_parent': parents.pop()
        elif label=='all_held':
            for sample in held_samples: sample['parents'].clear()
            b['comparisons'] = []
        elif label=='landmark': del p['waits'][0]['positions']['join']
        elif label=='exchange': p['waits'].pop()
        elif label=='invocation': p['roles'] = [r for r in p['roles'] if r['invocation'] != 1]
        else: p['roles'] = [r for r in p['roles'] if r['role'] != token]
        # A consistent new sample seal and matching artifact digest must not manufacture coverage.
        for x in b['inputs']: x['samples_sha256'] = seal([s for s in b['samples'] if s['rank']==x['rank']])
        path.write_text(json.dumps(b,separators=(',',':')))
        result[label] = refused(lambda: bound_budget(case,path,digest(path)),token)
        assert refused(lambda: pool(case,b['samples']),token) == result[label]
    return result


def landmark_controls(case):
    # Independent one-invocation clocks. Move 5 ms across the same 17.2 ms parent in both directions.
    result = {}
    for before in (1.,6.):
        after = 11.-before; orig = dict(before=before,after=after,setup=0.)
        waits=[]; t=active=before
        for i in (0,1):
            orig.update({f'partial.{i}':3.,f'correction.{i}':.1})
            release=t+.02; local=release+3.
            waits.append(dict(invocation=0,block=i,copy_ready_ms=release,exposed_ms=0.,copy_active_ms=.02,
                local_ready_ms=local,positions=dict(post=t,local_ready=local), compute_positions=dict(post=active,local_ready=active+3.)))
            t=local+.1;active+=3.1
        p=dict(phase='backward',active_ms=17.2,roles=[dict(invocation=0,role=k,active_ms=v) for k,v in orig.items()],waits=waits)
        delta=7.-2*before; alt=orig|dict(before=before+delta,after=after-delta)
        assert compare_held(case, p,orig, forward_lanes=ForwardLanes.INDEPENDENT)['passed']
        c=compare_held(case, p,alt, forward_lanes=ForwardLanes.INDEPENDENT); post=c['waits'][0]['landmarks']['post']; assert not c['passed'] and abs(c['compute_error_ms'])<1e-12
        assert post['observed_error_ms']==post['occurrence_graph_error_ms']==delta
        result[f'backward_shift_{delta:+g}']=dict(accepted=c['passed'], limit_ms=c['tolerance_ms'], compute_error_ms=c['compute_error_ms'],post=post)
    # Only the graph join moves; repay the displacement in attention_finish. Test the same local prices
    # with a released peer and a delayed one. Both the replay and graph see that peer unchanged.
    for release in (0.,5.):
        orig={'before':2.,'setup':0.,'partial.0':4.,'correction.0':1.,'partial.1':1.,'correction.1':1.,'finish':2.,'after':2.}
        start=max(2.,release); join=start+6.; p=dict(phase='forward', active_ms=12., roles=[dict(invocation=0,role=k,active_ms=v) for k,v in orig.items()],
            waits=[dict(invocation=0, block=0, positions=dict(post=2.,local_ready=2.,partial_start=start,correction_start=start+4.,join=join),
                        compute_positions=dict(post=2.,local_ready=2.,partial_start=2.,correction_start=6.,join=8.),
                        copy_ready_ms=release, local_ready_ms=2.,exposed_ms=max(0.,release-2.),copy_active_ms=.02)])
        assert compare_held(case, p,orig, forward_lanes=ForwardLanes.INDEPENDENT)['passed']
        c=compare_held(case, p,orig|{'correction.1':2.,'finish':1.}, forward_lanes=ForwardLanes.INDEPENDENT); w=c['waits'][0]
        assert not c['passed'] and abs(c['compute_error_ms'])<1e-12 and w['landmarks']['join']['observed_error_ms']==1. and w['readiness_error_ms']==0.
        result['forward_exposed' if release else 'forward_hidden']=dict(accepted=c['passed'],exposed_ms=w['exposed_ms'],landmarks=w['landmarks'])
        small=compare_held(case, p,orig|{'correction.1':1.4,'finish':1.6}, forward_lanes=ForwardLanes.INDEPENDENT); assert small['passed']
        _,bias=readiness_summary(case,[dict(rank=0,phase='forward',**small)])
        assert any(r['cell'].endswith('join.0') and r['basis']=='observed' for r in bias['flagged'])
        result['non_gating_bias']=dict(accepted=small['passed'],flags=bias['flagged'],join_segment=bias['by_cell'][next(k for k in bias['by_cell'] if k.endswith('join.0'))])
    return result


def freeze_controls(case,directory,profiles,budget,refused):
    from submit_target_dense_q6_analysis import source_files
    from target_dense_timing_matrix import DEFAULT_MATRIX
    result={}; business,db,strict=profiles[0]; out=directory/'invalid-freeze.json'
    result['missing_strict']=refused(lambda: freeze(case,[(business,db)],out),'rank 0: need one strict business report')
    result['absent_strict_file']=refused(lambda: freeze(case,[(business,db,directory/'absent.strict')],out),'missing strict business report')
    for name,fields,token in [('failed',dict(passed=False),'failed'),('pilot',dict(pilot_steps=2),'pilot report'),
            ('rank',dict(rank=1),'wrong case or rank'),('case',dict(case='dense_te_cp1'),'wrong case or rank'),
            ('window',dict(recorded_state_steps=2),'incomplete strict replay window'),('manifest',dict(context_manifest_sha256='0'*64),'wrong manifest'),
            ('qualification',dict(qualification_sha256='0'*64),'wrong qualification')]:
        changed=directory/f'{name}.strict.json'; changed.write_text(json.dumps(json.loads(strict.read_bytes())|fields))
        result[name]=refused(lambda: freeze(case,[(business,db,changed)],out),token)
    partial=directory/'partial-state.strict.json'; data=json.loads(strict.read_bytes())
    del data['comparison']['steps'][-1]['fields_equal']['optimizer_state']; partial.write_text(json.dumps(data))
    result['missing_state_field']=refused(lambda:freeze(case,[(business,db,partial)],out),'missing or non-exact optimizer_state')
    tmp=directory/'changed-strict-budget.json'; changed=directory/'redigested.strict.json';changed.write_bytes(strict.read_bytes()+b' ')
    b=dict(budget,inputs=[dict(budget['inputs'][0],strict_business=str(changed)),*budget['inputs'][1:]])
    tmp.write_text(json.dumps(b,separators=(',',':')));result['changed_strict_bytes']=refused(lambda: bound_budget(case,tmp,digest(tmp)), 'changed strict replay input')
    changed=directory/'mixed-instrument-business.json'; report=json.loads(business.read_bytes())
    key=next(k for k in report['budget_diagnostic']['sources'] if k.endswith('/context_budget_diagnostic.py'))
    report['budget_diagnostic']['sources'][key]='0'*64; changed.write_text(json.dumps(report))
    result['mixed_instrument']=refused(lambda:freeze(case,[(changed,db,strict),*profiles[1:]],out),key)
    assert 'ranks' in result['mixed_instrument'] and not out.exists()
    # Admission preparation needs no live or released capture. Bind the same reader sources in formal jobs.
    with patch('submit_target_dense_q6_analysis.require_prerequisites',return_value=[]):
        files=set(source_files('admission',directory,DEFAULT_MATRIX,case=case))
    needed={'context_budget.py','context_budget_analysis.py','context_budget_protocol.py','context_budget_diagnostic.py','context_operands.py','context_exchanges.py','probe_target_model_constructors.py','target_dense_fake_work.py'}
    assert needed <= {p.name for p in files} and DEFAULT_MATRIX in files
    result['cpu_reader_modules']=sorted(needed); result['source_classes']={k:sorted(str(p) for p,v in source_classes(case).items() if v==k) for k in ('gating','instrument','reported')}
    return result


def lane_controls(case,directory,pair,refused):
    from context_budget_analysis import forward_overlap
    result={}; business,db=pair; wd=directory/'lanes';wd.mkdir()
    # Actual SQL and report-only reader, including unresolved mixed scopes when a lane landmark is absent.
    for label,mutation,expected in [('empty','DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE correlationId=6','partial.1'),
            ('missing_scope',"DELETE FROM NVTX_EVENTS WHERE rowid=(SELECT rowid FROM NVTX_EVENTS WHERE text LIKE '%|event=lane|sweep=1|slot=1' ORDER BY start LIMIT 1)",'lane scopes')]:
        dest=wd/f'{label}.sqlite'
        with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as source, sqlite3.connect(dest) as conn:
            source.backup(conn);conn.execute(mutation)
        report=report_profile(case,business,dest); row=report['samples'][0]['parents'][0]['forward_overlap'][0]
        assert expected in row['missing'] and next(iter(report['forward_overlap'].values()))['missing']==1
        full=directory/'rank0.strict.json'
        result[label]=dict(row=row,freeze=refused(lambda:freeze(case,[(business,dest,full), *[(directory/f'rank{r}.json',directory/f'rank{r}.sqlite',
                               directory/f'rank{r}.strict.json') for r in range(1,case.world)]],wd/'invalid.json'),
                           'missing GPU activity' if label=='empty' else 'unexpected forward stream scopes'))
    def row(role, stream, launch, start, end, activity='kernel'):
        return dict(activity=activity, launch_ns=launch, start_ns=start, end_ns=end, stream=stream,
                    correlation_id=launch, budget_owner=dict(role=role))
    groups = {k: [row(k, *args)] for k, args in {
        'setup': (17, 1, 2, 3), 'partial.0': (17, 4, 5, 14), 'partial.1': (23, 8, 10, 17),
        'correction.0': (17, 12, 15, 20, 'memcpy'), 'correction.1': (23, 19, 21, 24, 'memset')}.items()}
    overlap = forward_overlap(groups, 0, [], True)
    assert overlap['verdict'] == 'overlapping' and overlap['kernels']['overlap_ms'] == 4/1e6
    assert overlap['issue_gaps_ns']['partial.1->correction.0'] == -5
    assert overlap['issue_gaps_ns']['partial.0->partial.1'] == -6
    result['positive_overlap'] = overlap
    groups['correction.0'][0]['launch_ns'] = 7
    mixed = forward_overlap(groups, 0, [], True)
    assert mixed['verdict'] == 'refused' and mixed['overlap_ms'] > 0
    result['mixed_order'] = mixed
    for name, first, device_start, intersection in [('partial', 11, 13, 3), ('no_opportunity', 21, 22, 0)]:
        groups = {'setup': [row('setup', 17, 0, 0, 1)], 'partial.0': [row('partial.0', 17, 1, 10, 16)],
                  'correction.0': [row('correction.0', 17, 22, 30, 35, 'memcpy')],
                  'partial.1': [row('partial.1', 23, first, device_start, device_start+6),
                                row('partial.1', 23, 23, 31, 34, 'memset')],
                  'correction.1': [row('correction.1', 23, 36, 37, 38)]}
        measured = forward_overlap(groups, 0, [], True)
        assert measured['kernels']['overlap_ms'] == intersection/1e6 and measured['memory']['overlap_ms'] == 3/1e6
        assert measured['verdict'] == 'refused'  # A second remote partial launch follows the local correction.
        result[name] = measured
    return result


def formal_controls(case,directory,budget,refused):
    from analyze_target_dense_q6 import analyze_admission, capture_samples, Inputs
    from target_dense_timing_matrix import validate_capture, expected_counts
    result={}; samples={}; reports={}
    for rank in range(case.world):
        path=directory/f'window-rank{rank}/business.json'; reports[rank]=path
        sidecar,grouped=capture_samples(Inputs(path.parent),path.name,f'rank{rank}.txt',rank,'on',case,allow_fixture=True)
        samples[rank]=grouped[measured_window(case)[-1]]
    nvtx=json.loads(reports[0].read_bytes()); nvtx['timing_mode']='nvtx'
    for s in nvtx['samples']: s['commands']=[]
    row=dict(case=case.name,rank=0,mode='nvtx',expected=expected_counts(0,'nvtx',case))
    validate_capture(nvtx,row,[],allow_fixture=True)  # positive control for the fixture reader
    result['fixture_as_formal']=refused(lambda:validate_capture(nvtx,row,[]),'synthetic fixture is not formal evidence')
    diagnostic=json.loads((directory/'rank0.json').read_bytes())['budget_diagnostic']
    result['full_diagnostic_as_nvtx']=refused(lambda:validate_capture(nvtx|dict(budget_diagnostic=diagnostic),row,[]),'budget diagnostic')
    short=nvtx|dict(samples=nvtx['samples'][:case.operand_window(2).steps]);short.pop('pilot_steps',None)
    result['stripped_pilot_as_full']=refused(lambda:validate_capture(short,row,[],allow_fixture=True),'incomplete full sample coverage')
    result['pilot_as_full']=refused(lambda:validate_capture(short|dict(pilot_steps=2),row,[]),'pilot is not full')
    result['generic_admission']=refused(lambda:analyze_admission(None,{'case':case.name},directory),'use simulate_sample')
    # Exercise the actual non-fixture budget validator, with *only* the location of a test
    # wire release substituted. These temporary receipts simulate a released budget; no GPU evidence.
    with TemporaryDirectory(dir=directory) as tmp:
        tmp=Path(tmp); cert=tmp/'wire.json'; receipt=tmp/'release.json'; manifest={'test_only':True}
        cert.write_text(json.dumps(dict(case=case.name,passed=True,execution_completed=True,context_manifest=manifest)))
        sha=digest(cert); receipt.write_text(json.dumps(dict(case=case.name,qualification_sha256=sha,
                    freeze_released=True,terminal=dict(phase='Succeeded'),owner_exit_code=0)))
        inputs=[]
        for x in budget['inputs']:
            x=dict(x, synthetic_fixture=False); inputs.append(x)
            for key in ('business','strict_business'):
                data=json.loads(Path(x[key]).read_bytes());del data['synthetic_fixture']
                if key=='business': data['budget_diagnostic'].update(manifest=seal(manifest),qualification_sha256=sha)
                else: data.update(context_manifest_sha256=seal(manifest),qualification_sha256=sha)
                sub=tmp/f'{key}-{x["rank"]}.json';sub.write_text(json.dumps(data));x[key]=str(sub);x[key+'_sha256']=digest(sub)
        path=tmp/'nonfixture-reader-control.json';path.write_text(json.dumps(budget|dict(synthetic_fixture=False,
                        manifest=seal(manifest),qualification_sha256=sha,inputs=inputs),separators=(',',':')))
        binding=dict(path=str(path),sha256=digest(path),qualification_sha256=sha)
        with patch.object(type(case),'evidence',return_value=dict(qualification=cert,qualification_submission=receipt)):
            from context_budget import bound_budget
            assert bound_budget(case,path,binding['sha256'],qualification=sha).cells
            result['union_as_formal']=refused(lambda:bound_budget(case,path,binding['sha256'],qualification=sha,formal=True),
                                               'GPU-active union')
            result['synthetic_on_sidecars']=refused(lambda:capture_samples(Inputs(reports[0].parent),reports[0].name,
                'rank0.txt',0,'on',case),'synthetic fixture is not formal evidence')
    return result
