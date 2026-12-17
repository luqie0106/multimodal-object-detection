"""Fixed 25-slot H600 migration (S0, real fold heads; not the 26-stream production back-end)."""
from pathlib import Path
import sys,os,numpy as np,json,gzip,pickle,math
ROOT=Path.cwd();JOB=Path(__file__).resolve().parent.parent
M=ROOT/'runs/research/mature-replay-20261217a/stage2-recovery'
sys.path.insert(0,str(M))
import core as O
from e05_competition_eval import top_predictions,valid_box
from r9_cpu.d2_rt_duplicates_lib import nms
ST=O.stems
def write(path,data):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2,default=lambda x:x.tolist())+'\n')
    tmp.replace(path)
def load(p,prefix=''):
    with np.load(p,allow_pickle=False) as a:
        assert list(a['stems'])==ST
        score=a[prefix+'ap'][:606,:11]
        assert score.shape==(606,11) and np.isfinite(score).all()
        return score
def precomputed(domain):
    old={'F0':load(M/'results'/f'primary-{domain}-F_A.npz'),'C':load(M/'results'/f'g-{domain}-G-C.npz')}
    if domain=='P2E2':old['REF']=load(M.parent/'P2E2-REF.npz')
    if domain=='P13E2':
        old['REF']=load(O.R/'compression-20261217a/adaptation/p13/ledger-ap.npz','ref_')
        assert abs(old['REF'][0,0]-60.46407914)<1e-7
    return old
def main():
    S,gt,ws,cnt,keys=O.evaluation()
    assert len(ST)==600 and len(ws)==606
    domains=['single','P2E2','P13E2']
    z={d:precomputed(d) for d in domains}
    for arm in ('H','L'):
        dest=JOB/arm
        path=dest/'h600.json.gz'
        assert O.C.sha(path)==O.P.read(dest/'h600.json')['raw']
        raw=O.P.read(path);assert set(raw)==set(ST)
        assert all(len(v)<=300 and all(len(r)==6 and 0<=r[0]<12 and r[0]==int(r[0]) and all(map(math.isfinite,r)) for r in v) for v in raw.values())
        table=O.E.unpack({s:raw[s] for s in ST})
        bank={s:nms([b for b in table[s] if b.confidence>=.001],.70) for s in ST}
        for d in domains:
            if d=='single':pred={s:top_predictions(bank[s]) for s in ST}
            else:
                O.switch(d)
                pred={}
                for s in ST:
                    pp=[v[s] for _,v,_ in O.streams]
                    pp[O.ix['ECDet']]=bank[s]
                    pred[s]=O.compose(pp,s,'REF')['REF']
            assert len(pred)==600 and all(len(row)<=100 and all(valid_box(b) for b in row) for row in pred.values())
            with (dest/f'{d}-h600.pkl').open('xb') as f:pickle.dump(pred,f,5)
            a=S.assess_arm(pred,gt,ST,ws,cnt,keys,None,d+'-'+arm)
            np.savez_compressed(dest/f'{d}-h600.npz',stems=ST,**{k:a[k] for k in ('ap','winners','per_class','lengths','tp','fp')})
            z[d][arm]=a['ap'][:606,:11]
            print('H600',arm,d,z[d][arm][0,0],flush=True)
    out={}
    for d,data in z.items():
        pairs=[('H','L'),('H','C'),('H','F0'),('L','C'),('C','F0')]
        if 'REF' in data:pairs+=[('H','REF'),('L','REF'),('C','REF'),('F0','REF')]
        delta={}
        for a,b in pairs:
            diff=data[a]-data[b]
            delta[a+'-'+b]=dict(point=diff[0],ci95=np.quantile(diff[1:601],[.025,.975],axis=0).T,folds=diff[601:606].T)
        out[d]=dict(ap={k:v[0] for k,v in data.items()},delta=delta)
    write(JOB/'h600.json',out)
if __name__=='__main__':main()
