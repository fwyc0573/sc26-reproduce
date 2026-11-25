"""Adversarial CPU controls for the diagnostic reader, freeze and numerical consumer."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest.mock import patch

from context_budget import (STRATEGIES, bound_budget, compare_held, digest, freeze, pool,
                            readiness_summary, report_profile, source_classes)
from context_budget_protocol import budget_windows, measured_window
from context_operands import protocol, seal


def launch_controls(case, pair, refused):
    from analyze_nsys_launches import analyze
    business, db = pair
    window = measured_window(case); uid = f'r0-{window.start}-forward-0'
    opt = dict(strategy=STRATEGIES[case.context_operands], rank=0, degree=case.cp,
               invocations=protocol(case).invocations, microbatches=case.microbatches,
               run=json.loads(business.read_bytes())['budget_diagnostic']['run'])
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
        assert compare_held(p,orig)['passed']
        c=compare_held(p,alt); post=c['waits'][0]['landmarks']['post']; assert not c['passed'] and abs(c['compute_error_ms'])<1e-12
        assert post['observed_error_ms']==post['occurrence_graph_error_ms']==delta
        result[f'backward_shift_{delta:+g}']=dict(accepted=c['passed'], limit_ms=c['tolerance_ms'], compute_error_ms=c['compute_error_ms'],post=post)
    # Only the graph join moves; repay the displacement in attention_finish. Test the same local prices
    # with a released peer and a delayed one. Both the replay and graph see that peer unchanged.
    for release in (0.,5.):
        orig={'before':2.,'setup':0.,'partial.0':4.,'correction.0':1.,'partial.1':1.,'correction.1':1.,'finish':2.,'after':2.}
        join=max(2.,release)+6.; p=dict(phase='forward', active_ms=12., roles=[dict(invocation=0,role=k,active_ms=v) for k,v in orig.items()],
            waits=[dict(invocation=0, block=0, positions=dict(post=2.,local_ready=2.,join=join),compute_positions=dict(post=2.,local_ready=2.,join=8.),
                        copy_ready_ms=release, local_ready_ms=2.,exposed_ms=max(0.,release-2.),copy_active_ms=.02)])
        assert compare_held(p,orig)['passed']
        c=compare_held(p,orig|{'correction.1':2.,'finish':1.}); w=c['waits'][0]
        assert not c['passed'] and abs(c['compute_error_ms'])<1e-12 and w['landmarks']['join']['observed_error_ms']==1. and w['readiness_error_ms']==0.
        result['forward_exposed' if release else 'forward_hidden']=dict(accepted=c['passed'],exposed_ms=w['exposed_ms'],landmarks=w['landmarks'])
        small=compare_held(p,orig|{'correction.1':1.4,'finish':1.6}); assert small['passed']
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
    def row(role,kind,launch,start,end): return dict(activity=kind,launch_ns=launch,start_ns=start,end_ns=end,
                    correlation_id=launch,budget_owner=dict(role=role))
    for name,first,device_start,expected_opp,overlap in [('partial',11,13,True,3),('no_opportunity',21,22,False,0)]:
        # Local launches issued *after* remote submission must not create a spurious opportunity.
        groups={'partial.0':[row('partial.0','kernel',1,10,16)],'correction.0':[row('correction.0','memcpy',22,30,35)],
            'partial.1':[row('partial.1','kernel',first,device_start,device_start+6),row('partial.1','memset',23,31,34)]}
        r=forward_overlap(groups,0,[],True);assert r['kernels']['overlap_ms']==overlap/1e6 and r['memory']['overlap_ms']==3/1e6
        assert r['lane1_issued_with_lane0_outstanding'] is expected_opp and r['launch_order']==['partial.0','partial.1','correction.0','partial.1']
        result[name]=r
    return result


def formal_controls(case,directory,budget,refused):
    from analyze_target_dense_q6 import analyze_admission, capture_samples, Inputs, simulate_sample
    from target_dense_timing_matrix import validate_capture, expected_counts
    result={}; samples={}; reports={}
    for rank in range(case.world):
        path=directory/f'window-rank{rank}/business.json'; reports[rank]=path
        sidecar,grouped=capture_samples(Inputs(path.parent),path.name,f'rank{rank}.txt',rank,'on',case,allow_fixture=True)
        samples[rank]=grouped[measured_window(case)[-1]]
    nvtx=json.loads(reports[0].read_bytes()); nvtx.pop('synthetic_fixture'); nvtx['timing_mode']='nvtx'
    for s in nvtx['samples']: s['commands']=[]
    row=dict(case=case.name,rank=0,mode='nvtx',expected=expected_counts(0,'nvtx',case))
    validate_capture(nvtx,row,[])  # ordinary positive control
    diagnostic=json.loads((directory/'rank0.json').read_bytes())['budget_diagnostic']
    result['full_diagnostic_as_nvtx']=refused(lambda:validate_capture(nvtx|dict(budget_diagnostic=diagnostic),row,[]),'budget diagnostic')
    short=nvtx|dict(samples=nvtx['samples'][:case.operand_window(2).steps]);short.pop('pilot_steps',None)
    result['stripped_pilot_as_full']=refused(lambda:validate_capture(short,row,[]),'incomplete full sample coverage')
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
            x=dict(x); inputs.append(x)
            for key in ('business','strict_business'):
                data=json.loads(Path(x[key]).read_bytes());del data['synthetic_fixture']
                if key=='business': data['budget_diagnostic'].update(manifest=seal(manifest),qualification_sha256=sha)
                else: data.update(context_manifest_sha256=seal(manifest),qualification_sha256=sha)
                sub=tmp/f'{key}-{x["rank"]}.json';sub.write_text(json.dumps(data));x[key]=str(sub);x[key+'_sha256']=digest(sub)
        path=tmp/'nonfixture-reader-control.json';path.write_text(json.dumps(budget|dict(synthetic_fixture=False,
                        manifest=seal(manifest),qualification_sha256=sha,inputs=inputs),separators=(',',':')))
        binding=dict(path=str(path),sha256=digest(path),qualification_sha256=sha)
        with patch.object(type(case),'evidence',return_value=dict(qualification=cert,qualification_submission=receipt)):
            result['synthetic_on_sidecars']=refused(lambda:simulate_sample('event_on',0,measured_window(case)[-1],samples,1.,tmp,
                case=case,context_reports=reports,attention_budget=binding),'synthetic fixture is not formal evidence')
    return result
