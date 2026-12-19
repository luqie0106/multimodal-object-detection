"""Fixture exercises the actual installed logical_rows/eligible/stage_finished; never writes live FIFO."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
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
    crop=P.rd(P.check(P.SYNCHRONOUS_CROP,P.SYNCHRONOUS_CROP_SHA))  # only logical fixture; forbidden as an actual staged extraction
    presence=P.rd(P.check(P.KNOWN3,P.KNOWN3_SHA))
    assert P.gpu_seconds(presence)==900 and presence['audit']['formal_score_separate'] is True
    refuses(lambda:P.gpu_seconds({'resource_envelope':{'gpu_s':900,'gpu_cap_s':899}}))
    # Original operational state is never changed. Stable historical metadata
    # are read from the real approved queue. Train exit is synthetic here.
    s=deepcopy(real)
    row=next(x for x in s['tasks'] if x['spec']['id']==P.L)
    row.update(status='done',pid=None,release_proof={'safe':True})
    s['paused']=True;s['pause_policy']={'manual':True,'system':None}
    s.pop('release_fence',None)
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        def placeholder(j,cap):
            return dict(id='fixture-short-'+str(j),directory=str(work/f'visual-{j}'/'fifo'),
                      authorized=True,authorization=P.AUTH,cwd=str(P.ROOT),gpu=False,
                      terminal_receipt=str(work/f'visual-{j}'/'complete.json'),
                      stages=[dict(name='fixture',argv=['/usr/bin/true'])],
                      resource_envelope={'gpu_s':cap})
        spec=[crop,placeholder(2,1200),placeholder(3,900)]
        bar=placeholder(4,1);bar['id']=P.END
        marker=Path(bar['directory'])/'pause.request'
        P.arm_barrier(bar);P.arm_barrier(bar)
        assert marker.is_file()
        plan='9'*64
        revised=P.derive(s,m,old,spec,bar,plan)
        assert P.derive(s,m,old,spec,bar,plan)['tasks'][:175]==revised['tasks'][:175]
        assert m.eligible(revised) is None and revised['paused']
        assert all(x==y for i,(x,y) in enumerate(zip(s['tasks'],revised['tasks']),1) if i!=173)
        assert revised['tasks'][172]['spec']==crop and len(revised['tasks'])==178
        refuses(lambda:P.derive(revised,m,old,spec,bar,plan))
        for fault in (
          dict(paused=False),dict(release_fence={'id':'old-trained'}),dict(pause_policy={'manual':True,'system':'unverified-release'}),
          dict(tasks=[dict(r,status='running') if r['spec']['id']==P.L else r for r in s['tasks']]),
          dict(tasks=[dict(r,status='queued') if r['spec']['id']==P.L else r for r in s['tasks']])):
            refuses(lambda:P.derive(dict(s,**fault),m,old,spec,bar,plan))
        wrong=deepcopy(spec);wrong[2]['after']=[P.KEEP[175]]
        refuses(lambda:P.derive(s,m,old,wrong,bar,plan))
        current=deepcopy(revised)
        current.update(paused=False,pause_policy={'manual':False,'system':None})
        for expected,result in zip((*spec,bar),('failed','done','blocked','done')):
            t,pre=m.eligible(current)
            assert t['spec']==expected and not m.outcome.unmet(t,pre)
            if expected!=bar:
                t['status']=result
            else:
                m.stage_finished(current,t,{'safe':True},0,last=True,value={'outcome':'COMPLETE'},pause_requested=marker.is_file())
        assert current['paused'] and current['pause_policy']['manual'] and m.eligible(current) is None
        assert [x['spec']['id'] for x in m.logical_rows(current) if x['status']=='queued']==list(P.KEEP.values())
        x=work/'durability.json';P.atomic(x,{'phase':1});P.atomic(x,{'phase':2},replace=True)
        assert json.loads(x.read_bytes())=={'phase':2} and not list(work.glob('*.pending'))
    assert raw['tasks'][172]['spec']==old and len(raw['tasks'])==175
    print('PASS: actual worker logic gives §1→§2→§3→native hold, retains all old slots; active/fence/L queued/order-invalid/duplicate/atomic write tested')


if __name__=='__main__':main()
