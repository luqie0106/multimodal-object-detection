"""Actual FIFO operator logic, unrelated temp directories and metadata only."""
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path
import e7_production as P


def deny(f):
    try:f()
    except ValueError:return
    raise ValueError('unsafe release/order not denied')


def main():
    m=P.worker()
    q=P.rd(P.Q/'state.json')
    raw=deepcopy(q)
    q.update(paused=True,pause_policy={'manual':True,'system':None})
    q.pop('release_fence',None)
    P.lookup(q,P.L).update(status='failed',pid=None,release_proof={'safe':True})
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        with (d/'simulate.plan').open('w') as f:f.write('not live')
        h='e'*64
        bar=P.new_hold(d/'simulate.plan',h)
        bar.update(directory=str(d/'hold-dir'),terminal_receipt=str(d/'hold.json'))
        baseline=[P.slot_source(n)[3] for n in (P.MEDOID,P.R16)]
        st=P.stage_state(q,bar,baseline,m,h)
        assert m.eligible(st) is None
        assert all(a==b for i,(a,b) in enumerate(zip(q['tasks'],st['tasks']),1) if i not in (169,174))
        assert [n['spec']['id'] for n in m.logical_rows(st) if n['status']=='queued']==[
            P.MEDOID,P.R16,P.END,P.C4,P.CROP,P.B]
        for mut in ({'paused':False},{'release_fence':{'id':'any'}},{'pause_policy':{'manual':True,'system':'unverified'}}):
            deny(lambda:P.stage_state(dict(q,**mut),bar,baseline,m,h))
        for falsestatus in ('running','queued','interrupted'):
            reject=deepcopy(q);P.lookup(reject,P.L)['status']=falsestatus
            deny(lambda:P.stage_state(reject,bar,baseline,m,h))
        P.arm(bar);P.arm(bar)
        st.update(paused=False,pause_policy={'manual':False,'system':None})
        row,_=m.eligible(st);assert row['spec']['id']==P.MEDOID
        row.update(status='failed',release_proof={'safe':True})
        row,_=m.eligible(st);assert row['spec']['id']==P.R16
        row.update(status='done',release_proof={'safe':True})
        row,_=m.eligible(st);assert row['spec']['id']==P.END
        m.stage_finished(st,row,{'safe':True},0,last=True,value={'outcome':'COMPLETE'},
                         pause_requested=(Path(bar['directory'])/'pause.request').exists())
        assert st['pause_policy']['manual'] and m.eligible(st) is None
        A=d/'original';B=d/'alternative';A.mkdir();B.mkdir()
        (A/'original-code').write_text('retained');(B/'new-code').write_text('fixed')
        P.swap(A,B)
        assert (A/'new-code').exists() and (B/'original-code').exists()
        P.swap(A,B)
        assert (B/'new-code').exists() and (A/'original-code').exists()
    P.verify_prepared_inputs()
    assert raw['tasks'][168]['spec']['id']==P.R16 and raw['tasks'][173]['spec']['id']==P.MEDOID
    print('PASS E7-only preflight metadata and real worker: exact code seals, sealed S0 preserved, Medoid safe-fail→R16→manual pause, no old task launched')


if __name__=='__main__':main()
