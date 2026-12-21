"""Only fixed source NMS70 and archived A single-append x2. Use TX Fusion for replay."""
import fcntl, gzip, hashlib, json, os, resource, sys, time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=Path.cwd()
RUN=ROOT/'runs/research'
pair=RUN/'dot62-v8-initpair-20261221a'
assert hashlib.sha256((pair/'score_pair.py').read_bytes()).hexdigest()=='6121ec3bc64e1363914b0412393fb01bf7b01dd65328b6055f374f3cd6313d9f'
assert os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path[:0]=[str(pair),str(ROOT)]
import score_pair as S
names=['mask','shift','real']


def native():
    import e05_competition_eval as E
    from r9_cpu.d2_rt_duplicates_lib import nms
    pred=S.gz(HERE/'predictions.json.gz')
    assert set(pred)==set(names)
    out={}
    for k in names:
        bank={}
        for s,rows in pred[k].items():
            assert all((r[:3],r[-1])==(a[:3],a[-1]) for r,a in zip(rows,pred['mask'][s],strict=True))
            b=[E.Box(int(c),tuple(r[:4]),r[4]) for c,*r in rows]
            assert len(b)<=300 and all(E.valid_box(x) and x.confidence>=.001 for x in b)
            bank[s]=[[x.category,*x.xywh,x.confidence] for x in nms(b,.7)]
        assert len(bank)==600
        out[k]=S.emit(HERE/(k+'.json.gz'),bank)
        print(k,sum(map(len,bank.values())),out[k])
    S.emit(HERE/'native.json',out)


def beat():
    return dict(cpu_s=round(time.process_time(),2),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run(o):
    o.mkdir()
    os.environ['NUMBA_CACHE_DIR']=str(o/'numba')
    receipts=S.rd(HERE/'native.json')
    banks={k:S.gz(S.pin(HERE/(k+'.json.gz'),receipts[k])) for k in names}
    np,E,O,stems,aa,streams,l,b,idx,h2,sealed,seal=S.replay(banks,beat,o,receipts)
    del banks
    EA=S.mod(RUN/'e4-independent-set-20261219a-r2/source/e4_assets.py','frozen_ea')
    BA=S.mod(RUN/'astra-fusion-round3-b1-20261219a-source/b1.py','frozen_ba')
    spec,canon=EA.canonical()
    assert list(canon)==list(stems)
    group,novel=EA.subgroup_inputs(spec,stems)
    gt=BA.truth_from_spec(EA,spec,stems,E)
    w,n=BA.get_weights(E,np,group,stems,novel,gt)
    def assess(key):
        r=BA.assess(E,np,gt,S.gz(sealed(key)),stems,w,n,beat,official=True)
        np.savez_compressed(o/(key+'.npz'),stems=stems,**r)
        return r
    def report(x):
        return dict(pct=x['ap'][0,:11].tolist(),novel_pct=x['ap'][606,:11].tolist(),
                    classes_pct=x['per_class'].mean(1).tolist())
    def contrasts(out):
        return {f'real-{k}':S.paired(np,out[k],out['real']) for k in ['shift','mask']}
    singles={k:assess('single-'+k) for k in names}
    summary={'native':receipts,'seal':seal,'classes':list(E.CLASSES),'single':{k:report(x) for k,x in singles.items()},
             'single_delta':contrasts(singles),'pools':{}}
    for pool in S.P:
        O.switch(pool)
        def cached(s):
            src=[v[s] for _,v,_ in O.streams]+[l[s],b[s]]
            src[idx]=h2[s]
            return [q for seq in src for q in seq]
        # These are the archived A results of the same E05 pairing, not a re-fit.
        ref=RUN/'astra-mask-vanilla-extend-prep-20261221a/E5/score'
        key=pool+'-A.npz'
        a=dict(np.load(S.pin(ref/key,S.rd(ref/'complete.json')['arrays'][key])))
        assert list(a['stems'])==list(stems)
        out={k:assess(pool+'-'+k) for k in names}
        p={'delta':contrasts(out),'reference':report(a)}
        for k,y in out.items():
            metrics,m=S.compare(np,E,stems,gt,cached,O.E.unpack(aa[pool]),streams[k],a,y)
            metrics.pop('light_counts')
            m['exclusive_and_single']=m['exclusive_vs_cached_anyclass'] & (singles[k]['winners']>=0)
            metrics['exclusive_and_single']=m['exclusive_and_single'].sum(0).tolist()
            p[k]=dict(**metrics,**report(y))
        summary['pools'][pool]=p
    summary['resources']=beat()
    S.emit(o/'summary.json',summary)
    print('complete',beat())


if __name__=='__main__':
    if sys.argv[1]=='native':
        native()
    else:
        with (ROOT/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock').open('rb') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(HERE/sys.argv[1])
