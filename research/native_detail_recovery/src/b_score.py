"""Reuse G's matched C and original F_A fixed pool. Same native NMS, 2/4/4 WBF, E05."""
import sys,os,json,pickle,gzip,hashlib,collections
from pathlib import Path
ROOT=Path.cwd();JOB=Path(__file__).resolve().parent.parent
G=ROOT/'runs/research/native-g-paired-20261216a'
sys.path.insert(0,str(G/'source'))
import score as b
import numpy as np
def main():
    names,gt,_=b.c.annotation('B')
    _,grp,draws,masks=b.c.partition(names,gt,'B')
    weights=np.vstack([np.ones(len(names),dtype=int),draws,*[masks['fold'+str(i)] for i in range(5)],
                       *[np.array([int(grp[s]!=g) for s in names]) for g in sorted(set(grp.values()))]])
    assert len(names)==700 and len(draws)==600 and len(set(grp.values()))==290
    assert b.c.sha(b.c.B)==b.BSHA and b.c.sha(b.c.SCENES)==b.c.read(JOB/'inputs.json')['scenes_sha256']
    assert b.c.sha(b.OLD/'base.pkl')==b.c.read(JOB/'inputs.json')['base_pickle_sha256']
    with (b.OLD/'base.pkl').open('rb') as f:bank,_,_=pickle.load(f)
    view=b.SimpleNamespace(c=b.SimpleNamespace(trace=lambda per,ww:b.c.trace(per,ww,verify=False)),top_predictions=b.top_predictions)
    with (G/'C/score-internal.pkl').open('rb') as f:
        result={k:r['score'] for k,r in pickle.load(f).items()}
    assert abs(result['F0']['single'][0,0,0]-42.0728)<.000055 and abs(result['F0']['pool'][0,0,0]-43.30130565)<1e-7
    for arm in ('H','L'):
        out=JOB/arm
        assert b.c.sha(out/'native.json.gz')==b.c.read(out/'native.json')['exported_sha']
        with gzip.open(out/'native.json.gz','rt') as f:d=json.load(f)
        assert d['stems']==names and len(names)==len(d['raw'])
        pool={};single={}
        for name,r in zip(names,d['raw']):
            p=b.nms(b.tagged(r,arm))
            single[name]=b.top_predictions(b.only(p))
            pool[name]=b.s.pool(view,(p,bank['R0'][name],bank['D'][name]))[0]
        result[arm]={}
        for role,pp in [('single',single),('pool',pool)]:
            with (out/f'b-{role}.pkl').open('xb') as f:pickle.dump(pp,f,5)
            z,cls=b.exact_arrays(pp,gt,names,weights)
            assert np.isfinite(z).all() and abs(z[0,0,0]-100*b.ledger.eval_exact(gt,pp)['metrics']['mAP50-95'])<1e-7
            result[arm][role]=z
            print('B700',arm,role,z[0,0,0],flush=True)
    np.savez_compressed(JOB/'b700.npz',**{f'{a}_{r}':k for a,v in result.items() for r,k in v.items()})
    output={}
    for role in ('single','pool'):
        z={a:v[role] for a,v in result.items()}
        output[role]={'ap':{a:v[0,0].tolist() for a,v in z.items()},
            'delta':{a+'-'+k:b.delta_summary(z[a]-z[k]) for a,k in [('H','L'),('H','C'),('H','F0'),('L','C'),('C','F0')]}}
    b.c.write(JOB/'b700.json',output)
if __name__=='__main__':main()
