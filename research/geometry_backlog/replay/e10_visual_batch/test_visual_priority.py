"""Fixture exercises actual installed logical_rows/eligible/stage_finished; no writes to live FIFO."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import visual_priority as P


def refuses(f):
    try:f()
    except (ValueError,AssertionError):return
    raise AssertionError('unsafe schedule wrongly accepted')


def main():
    m=P.load_worker(P.WORKER)
    real=P.rd(P.Q/'state.json')
    raw=deepcopy(real)
    old=P.rd(P.check(P.BEFORE_CROP,P.OLD_CROP_SHA))
    crop=P.rd(P.check(P.SYNCHRONOUS_CROP,P.SYNCHRONOUS_CROP_SHA))  # only logical fixture; prod refuses sync
    presence=P.rd(P.check(P.KNOWN3,P.KNOWN3_SHA))
    edge=P.rd(P.check(P.EDGE,P.EDGE_SHA))
    assert P.gpu_seconds(presence)==900 and presence['audit']['formal_score_separate'] is True
    assert edge['protected_cpu_tail'] and edge['after']==[P.L]
    refuses(lambda:P.gpu_seconds({'resource_envelope':{'gpu_s':900,'gpu_cap_s':899}}))
    s=deepcopy(real)
    row=next(x for x in s['tasks'] if x['spec']['id']==P.L)
    row.update(status='done',pid=None,release_proof={'safe':True})
    s['paused']=True;s['pause_policy']={'manual':True,'system':None}
    s.pop('release_fence',None)
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        def placeholder(j,cap):
            return dict(id='fixture-short-'+str(j),directory=str(work/f'visual-{j}'/'fifo'),authorized=True,
                       authorization=P.AUTH,cwd=str(P.ROOT),gpu=False,terminal_receipt=str(work/f'visual-{j}'/'complete.json'),
                       stages=[dict(name='fixture',argv=['/usr/bin/true'])],resource_envelope={'gpu_s':cap})
        spec=[crop,edge,presence]
        bars=[placeholder(j,1) for j in (4,5,6)]
        for j,b in enumerate(bars,1):
            b['id']=P.END+'-section-'+str(j)
            P.arm_barrier(b);P.arm_barrier(b)
        plan='9'*64
        revised=P.derive(s,m,old,spec,bars,plan)
        assert P.derive(s,m,old,spec,bars,plan)['tasks'][:175]==revised['tasks'][:175]
        assert m.eligible(revised) is None and revised['paused']
        assert all(x==y for i,(x,y) in enumerate(zip(s['tasks'],revised['tasks']),1) if i!=173)
        assert revised['tasks'][172]['spec']==crop and len(revised['tasks'])==180
        refuses(lambda:P.derive(revised,m,old,spec,bars,plan))
        for fault in (
          dict(paused=False),dict(release_fence={'id':'old-trained'}),dict(pause_policy={'manual':True,'system':'unverified-release'}),
          dict(tasks=[dict(r,status='running') if r['spec']['id']==P.L else r for r in s['tasks']]),
          dict(tasks=[dict(r,status='queued') if r['spec']['id']==P.L else r for r in s['tasks']])):
            refuses(lambda:P.derive(dict(s,**fault),m,old,spec,bars,plan))
        wrong=deepcopy(spec);wrong[2]['after']=[P.KEEP[175]]
        refuses(lambda:P.derive(s,m,old,wrong,bars,plan))
        current=deepcopy(revised)
        for j,(gpu,bar,gpu_result) in enumerate(zip(spec,bars,('failed','done','blocked')),1):
            current.update(paused=False,pause_policy={'manual':False,'system':None})
            t,pre=m.eligible(current)
            assert t['spec']==gpu and not m.outcome.unmet(t,pre)
            t['status']=gpu_result;t['release_proof']={'safe':True}
            t,pre=m.eligible(current)
            assert t['spec']==bar and not m.outcome.unmet(t,pre)
            mark=Path(bar['directory'])/'pause.request'
            m.stage_finished(current,t,{'safe':True},0,last=True,value={'outcome':'COMPLETE'},pause_requested=mark.is_file())
            assert current['paused'] and current['pause_policy']['manual'] and m.eligible(current) is None
            path=Path(bar['terminal_receipt'])
            P.atomic(path,dict(outcome='COMPLETE',section=j,plan_sha256=plan))
            t['formal_terminal']=dict(path=str(path),sha256=P.sha(path),kind='fresh')
            if j==1:
                true_failure=P.close_prior(current,j,{},spec,bars,m,plan,None,None)
                assert true_failure['disposition']=='GPU_NOT_ADMITTED_OR_NOT_COMPLETE'
                t['release_proof']={'safe':False}
                refuses(lambda:P.close_prior(current,j,{},spec,bars,m,plan,None,None))
                t['release_proof']={'safe':True}
            elif j==2:
                # A genuinely released/hashed successful GPU extraction alone
                # still must not unlock the next study on a missing CPU closure.
                a=P.named(current,edge['id'])
                q=work/'actual-data-format-fixture-extract-terminal.json'
                P.atomic(q,dict(outcome='COMPLETE',exit_code=0,verified_gpu_release=True))
                a['formal_terminal']=dict(kind='fresh',path=str(q),sha256=P.sha(q))
                local=deepcopy(spec);local[j-1]['terminal_receipt']=str(q)
                try:P.close_prior(current,j,dict(items=[{},{},{}]),local,bars,m,plan,None,None)
                except ValueError as error:assert 'pin prior CPU outcome' in str(error),str(error)
                else:raise AssertionError('GPU-only completion illegally opened next task')
        assert [x['spec']['id'] for x in m.logical_rows(current) if x['status']=='queued']==list(P.KEEP.values())
        x=work/'durability.json';P.atomic(x,{'phase':1});P.atomic(x,{'phase':2},replace=True)
        assert json.loads(x.read_bytes())=={'phase':2} and not list(work.glob('*.pending'))
    assert raw['tasks'][172]['spec']==old and len(raw['tasks'])==175
    print('PASS: actual worker logic pauses each extraction at its own barrier; GPU-only not complete; history and negative admission tested')


if __name__=='__main__':main()
