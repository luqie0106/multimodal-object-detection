"""Account for new/lost matches separately from support. Never infer a fused winner's source."""
import sys,time
from common import np,OUT,write,resources,E
from box_score import read,ground,baseline,S
from measure import ROOT,count,TH
from audit import load_ledger,coverage

def main(tag):
    tic=time.monotonic()
    folder=ROOT/'out'/tag
    o=folder/'pool'
    summary=S.rd(o/'summary.json')
    _,banks=read(folder)
    BA,stems,g,w,n,novel=ground(np,E)
    ledger=load_ledger(stems,g)
    new=np.array([r['s'] in novel for r in ledger])[:,None]
    scenes=np.array([r['sc'] for r in ledger])
    prev=OUT/'regions/pool'
    res=dict(gt=len(ledger),novel_gt=int(new.sum()),thresholds=TH.tolist(),pools={})
    native={}
    hits={}
    sealed=S.rd(o/'before-labels.json')
    for k,bank in banks.items():
        native[k]=np.concatenate([coverage(g[s],bank[s])[:,:,:2] for s in stems if g[s]]).astype(bool)
        single=np.load(o/('single-'+k+'.npz'))
        check=np.load(folder/'single'/(k+'.npz'))
        assert np.array_equal(single['winners'],check['winners']) and np.allclose(single['ap'],check['ap'],atol=1e-8,rtol=0)
        hits[k]=single['winners']>=0
    out={}
    for p in S.P:
        base=baseline(np,stems,p+'-A')['winners']>=0
        assert np.array_equal(base,np.asarray([v[p]['wins'] for v in ledger])>0)
        strict=np.asarray([v[p]['any'] for v in ledger])[:,None]<TH
        wrong=~strict&(np.asarray([v[p]['same'] for v in ledger])[:,None]<TH)
        def load(path):
            z=np.load(path)
            assert z['stems'].tolist()==list(stems) and z['original_e05_verified']
            return z['winners']>=0
        target=out[p]={k:load(o/f'{p}-{k}.npz') for k in banks}
        target['F']=load(prev/f'{p}-F.npz')
        target['CT']=load(prev/f'{p}-CT.npz')
        target['A']=base
        stats=res['pools'][p]={}
        for k in banks:
            same=native[k][:,:,1]
            y=target[k]
            name=p+'-'+k
            final=S.gz(S.pin(o/(name+'-noGT.json.gz'),sealed['assets'][name]))
            ready=np.concatenate([coverage(g[s],final[s])[:,:,1] for s in stems if g[s]]).astype(bool)
            assert not (y&~ready).any()
            fields=dict(strict_native=same&strict,strict_single=hits[k]&strict,strict_old=same&strict&base,
                strict_supported_gain=same&strict&~base&y,strict_supported_novel_gain=same&strict&~base&y&new,
                strict_single_gain=hits[k]&strict&~base&y,strict_final_unmatched=same&strict&~base&ready&~y,
                strict_absent_final=same&strict&~base&~ready,wrong_supported_gain=same&wrong&~base&y,
                raw_supported_gain=same&~base&y,raw_unsupported_gain=~same&~base&y)
            stats[k]={name:count(m) for name,m in fields.items()}
            stats[k]['supported_gain_scenes']=[len(set(scenes[m])) for m in fields['strict_supported_gain'].T]
        for key,q in summary['contrasts'][p].items():
            k,b=key.split('-')
            y,a=target[k],target[b]
            gain,loss=y&~a,a&~y
            assert q['gained']==count(gain) and q['lost']==count(loss)
            stats[key]=dict(gained=count(gain),lost=count(loss),novel_gained=count(gain&new),novel_lost=count(loss&new),
                gained_with_native=count(gain&native[k][:,:,1]),gained_with_single=count(gain&hits[k]),
                gained_no_native=count(gain&~native[k][:,:,1]),saved_old=count(gain&base),broke_old=count(loss&base))
    l,r=out.values()
    res['both']={k:dict(gained=count(l[k]&r[k]&~l['A']&~r['A']),lost=count(~l[k]&~r[k]&l['A']&r['A'])) for k in banks}
    res['resources']=resources(tic)
    write(o/'diagnostic.json',res)
    print('COMPLETE',res['resources'])
if __name__=='__main__':main(sys.argv[1])
