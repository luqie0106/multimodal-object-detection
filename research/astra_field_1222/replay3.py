"""Only new streams. Reuse exact legacy F and CT rather than recomposing them."""
from pathlib import Path
import fcntl,os,sys,tempfile
import box_score as B
from box_score import S
D=Path(__file__).resolve().parents[1]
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
        result=S.replay(banks,B.beat,o,receipt)
        np,E=result[:2]
        del result
    else:
        import numpy as np
        import e05_competition_eval as E
    seal=S.rd(o/'before-labels.json')
    assert seal['export']==receipt and seal['A']==S.P and seal['append_weight']==2
    paths=lambda k:S.pin(o/(k+'-noGT.json.gz'),seal['assets'][k])
    out,stems=B.reports(np,E,o,list(seal['assets']),paths)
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
        pairs=[('J','D'),('D','K'),('K','Y'),('Y','CT')]+[(k,'F') for k in banks]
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
    os.sched_setaffinity(0,{6})
    with B.LOCK.open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(sys.argv[1],'resume' in sys.argv)
