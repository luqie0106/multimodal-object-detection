"""Inspect the live worker and public schedule metadata; exercise only temporary fixture state."""
from copy import deepcopy
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import e7_visual as V

def deny(f):
    try:f()
    except ValueError:return
    raise ValueError('unsafe visual continuation not rejected')

def main():
    m=V.load_worker(V.WORKER)
    known=importlib.util.spec_from_file_location('test_e7_parent',V.check(V.P_SCRIPT,V.P_SHA))
    P=importlib.util.module_from_spec(known);known.loader.exec_module(P)
    q=V.rd(V.Q/'state.json')
    if len(q['tasks'])!=175:raise ValueError('fixture expects original real pre-registration queue')
    before=deepcopy(q)
    q.update(paused=True,pause_policy={'manual':True,'system':None});q.pop('release_fence',None)
    P.lookup(q,P.L).update(status='failed',pid=None,release_proof={'safe':True,'gpu':{'compute_apps':[]}})
    old=V.rd(V.check(V.BEFORE_CROP,V.OLD_CROP_SHA))
    crop=V.rd(V.check(V.SYNCHRONOUS_CROP,V.SYNCHRONOUS_CROP_SHA)) # schedule-only fixture, actual old extractor forbidden
    edge=V.rd(V.check(V.EDGE,V.EDGE_SHA))
    presence=V.rd(V.check(V.KNOWN3,V.KNOWN3_SHA))
    assert V.gpu_seconds(presence)==900 and V.rd(V.check(V.EDGE.with_name('boundary-authority.json'),
           V.EDGE_AUTH))['absolute_updates']==4900
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        prod=P.new_hold(d/'production-test.plan','2'*64)
        candidates=P.stage_state(q,prod,[P.slot_source(x)[3] for x in (P.MEDOID,P.R16)],m,'2'*64)
        for n in (P.MEDOID,P.R16,P.END):
            r=P.lookup(candidates,n);r.update(status='done',release_proof={'safe':True})
        candidates[P.KEY]['state']='ONLY_PRODUCTION_PAIR_RELEASED'
        h='9'*64
        bars=[]
        for j in (1,2,3):
            b=V.barrier_spec(d/'visual-test.plan',h,j)
            b['directory']=str(d/('b_'+str(j))/'fifo')
            b['terminal_receipt']=str(d/('b_'+str(j))/'hold.json')
            V.arm_barrier(b)
            bars.append(b)
        args=([crop,edge,presence],bars,h)
        n=V.derive(candidates,m,old,*args)
        assert m.eligible(n) is None and n['paused']
        assert all(a==b for i,(a,b) in enumerate(zip(candidates['tasks'],n['tasks']),1) if i!=173)
        assert len(n['tasks'])==181
        rejected=deepcopy(candidates);P.lookup(rejected,P.MEDOID)['release_proof']['safe']=False
        deny(lambda:V.derive(rejected,m,old,*args))
        rejected=deepcopy(candidates);P.lookup(rejected,P.END)['status']='queued'
        deny(lambda:V.derive(rejected,m,old,*args))
        for j,(r,b) in enumerate(zip((crop,edge,presence),bars),1):
            n.update(paused=False,pause_policy={'manual':False,'system':None})
            t,_=m.eligible(n);assert t['spec']==r
            t['status']='done';t['release_proof']={'safe':True}
            t,_=m.eligible(n);assert t['spec']==b
            m.stage_finished(n,t,{'safe':True},0,last=True,value={'outcome':'COMPLETE'},
                             pause_requested=(Path(b['directory'])/'pause.request').exists())
            assert n['paused'] and m.eligible(n) is None
        assert [r['spec']['id'] for r in m.logical_rows(n) if r['status']=='queued']==[P.C4,P.B]
    assert before['tasks'][168]['spec']['id']==P.R16
    print('PASS: actual queue semantics keep E7 production priority intact; each of three visual extractions stops at its own native hold; C4/B stay queued')


if __name__=='__main__':main()
