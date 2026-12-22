"""Only new streams. Reuse exact legacy F and CT rather than recomposing them."""
from pathlib import Path
import fcntl,os,sys,tempfile
import box_score as B
from box_score import S
D=Path(__file__).resolve().parents[1]
# Adapted from pinned score_pair.py (6121ec3b). Reuse full 2x600 parent verification
# from the immediately preceding field replay. Verify parent once again per pool.
def replay(banks,beat,o,term):
    from score_pair import mod,pin,rd,R,need,gz,A,P,emit
    AS=S.AS
    prior=D/'out/partsH/pool'
    assert S.rd(prior/'before-labels.json')['A']==P and S.rd(prior/'summary.json')['seal']==S.sha(prior/'before-labels.json')
    M=mod(pin(AS/'run_a.py','3cd89c4903d8913085bd51a3536c1acbd333911ea7490a941a48628e75740367'),'r7_original_A')
    M.select_overlay(rd(pin(AS/'permit.json','ad49ce803d4d650c6b7c9fa79d1ea62c312a8f8f50f09ca52f19c51d4857b449')))
    for p,h in M.SOURCE_PINS.items():pin(p,h)
    sys.path[:0]=[str(R),str(M.LB)]
    import numpy as np
    pin(R/'e05_competition_eval.py','22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2')
    import e05_competition_eval as E
    O=mod(M.CORE,'guided_mature_core');LF=mod(M.LB/'e6_mature_replay.py','e6_mature_replay');BF=mod(M.LB/'lb_frozen_mature_replay.py','lb_frozen_mature_replay')
    l,_=LF.bank(O);b=BF.swb(O);idx=O.labels.index('C3');stems=O.stems
    need(len(stems)==600 and len(O.labels)==25 and all(set(stems)==set(b) for b in banks.values()),'corrupt cohort')
    raw=gz(pin(M.H2/'h600/native.json.gz',M.SOURCE_PINS[M.H2/'h600/native.json.gz']))
    h2=O.E.unpack({s:raw[s]['id']+raw[s]['hflip'] for s in stems})
    h2={s:O.nms([x for x in v if x.confidence>=.001],.7) for s,v in h2.items()};del raw
    aa={p:gz(pin(A/f'{p}-noGT.json.gz',v)) for p,v in P.items()}
    streams={arm:O.E.unpack(bank) for arm,bank in banks.items()}
    hashes={}
    chosen=stems
    for p in P:
        O.switch(p)
        def comp(s,z):
            pp=[v[s] for _,v,_ in O.streams]+[l[s],b[s]];pp[idx]=h2[s]
            if z is not None:pp.append(z)
            return [[q.category,*q.xywh,q.confidence] for q in O.compose(pp,s,'REF')['REF']]
        with BF.append(O,np,2):
            need(O.ww[idx]==4 and set(aa[p])==set(stems),'wrong exact A parent')
            for s in chosen[:1]:
                ref,replay=aa[p][s],comp(s,None)
                need(len(ref)==len(replay) and all(x[0]==y[0] and np.allclose(x[1:],y[1:],rtol=0,atol=1e-10)
                     for x,y in zip(ref,replay)),'A replay mismatch '+p+' '+s)

        with BF.append(O,np,3):
            need(len(O.ww)==28 and O.ww[-1]==2 and abs(O.ww.sum()-(48.5 if p=='P13E2' else 44.5))<1e-12,'exact append')
            for arm,ab in streams.items():
                out={}
                for i,s in enumerate(chosen):
                    out[s]=comp(s,ab[s])
                    if i%100==0:print(arm,'S0',p,i,beat(),flush=True)
                key=p+'-'+arm
                hashes[key]=emit(o/(key+'-noGT.json.gz'),out)
    for arm,ab in streams.items():
        single={s:[[q.category,*q.xywh,q.confidence] for q in E.top_predictions(ab[s])] for s in stems}
        key='single-'+arm
        hashes[key]=emit(o/(key+'-noGT.json.gz'),single)
    seal=emit(o/'before-labels.json',dict(export=term,A=P,append_weight=2,native_NMS=.70,assets=hashes,labels_read=False))
    def sealed(key):
        return pin(o/(key+'-noGT.json.gz'),hashes[key])
    for key in hashes:sealed(key)
    return np,E,O,stems,aa,streams,l,b,idx,h2,sealed,seal


def run(tag,resume):
    folder=D/'out'/tag
    receipt,banks=B.read(folder)
    o=folder/'pool'
    if not resume:
        o.mkdir(exist_ok=True)
        assert not any(o.iterdir())
        view=Path(tempfile.mkdtemp(dir=D/'tmp',prefix='view-'))
        for name in ('run_a.py','permit.json','compat.json'):
            (view/name).write_bytes((S.AS/name).read_bytes())
        (view/'compat').mkdir()
        for name,info in S.rd(view/'compat.json')['objects'].items():
            src=S.AS/'compat'/name
            assert src.is_symlink() and src.resolve()==Path(info['origin'])
            (view/'compat'/name).symlink_to(src.resolve())
        S.AS=view
        os.environ['NUMBA_CACHE_DIR']=str(o/'numba')
        result=replay(banks,B.beat,o,receipt)
        np,E=result[:2]
        del result
    else:
        import numpy as np
        import e05_competition_eval as E
    seal=S.rd(o/'before-labels.json')
    assert seal['export']==receipt and seal['A']==S.P and seal['append_weight']==2
    paths=lambda k:S.pin(o/(k+'-noGT.json.gz'),seal['assets'][k])
    out,stems=B.reports(np,E,o,[key for key in seal['assets'] if not key.startswith('single-')],paths)
    for k in banks:
        single='single-'+k
        assert S.gz(paths(single))==S.gz(folder/'single'/(k+'.json.gz'))
        source=folder/'single'/(k+'.npz')
        z=dict(np.load(source))
        assert z['original_e05_verified'] and z['stems'].tolist()==list(stems)
        out[single]=z
        if not (o/(single+'.npz')).exists():
            (o/(single+'.npz')).write_bytes(source.read_bytes())
    summary={'native':receipt['arms'],'seal':S.sha(o/'before-labels.json'),
             'scores':{k:B.stats(v) for k,v in out.items()},'contrasts':{}}
    for p in ('single',*S.P):
        arms={k:out[p+'-'+k] for k in banks}
        for k in ('F','CT'):
            f=B.D/'out/regions/pool'/(p+'-'+k+'.npz')
            a=dict(np.load(f))
            assert a['original_e05_verified'] and a['stems'].tolist()==list(stems)
            arms[k]=a
            summary['scores'][p+'-'+k]=B.stats(a)
        pairs=[('N','Q'),('N','F'),('Q','F'),('N','CT')]
        if tag=='irH':pairs=[('OI','OV'),('OI','OM')]+[(k,'F') for k in banks]
        if p!='single':
            arms['A']=B.baseline(np,stems,p+'-A')
            summary['scores'][p+'-A']=B.stats(arms['A'])
            pairs+=[(k,'A') for k in banks]
        summary['contrasts'][p]={y+'-'+x:B.contrast(np,arms[x],arms[y]) for y,x in pairs}
    summary['resources']=B.beat()
    S.emit(o/'summary.json',summary)
    print('COMPLETE',B.beat())

if __name__=='__main__':
    assert sys.argv[1] in ('conditionalH','irH')
    os.sched_setaffinity(0,{6})
    with B.LOCK.open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(sys.argv[1],'resume' in sys.argv)
