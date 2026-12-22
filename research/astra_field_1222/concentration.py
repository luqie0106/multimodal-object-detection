"""Sensitivity of the largest observed class contribution to deleting one scene.
Diagnostic only. Freeze all predictions; no refitting or validation rules."""
from common import E,np,write,OUT,time,resources
from box_score import ground,S
from b_scene import flags
from measure import ROOT,count
from audit import load_ledger

def main():
    tic=time.monotonic()
    BA,stems,g,w,n,novel=ground(np,E)
    ledger=load_ledger(stems,g)
    scene={r['s']:r['sc'] for r in ledger}
    # Use the complete scene membership including frames without this class or any GT.
    EA=S.mod(S.pin(S.X/'e4-independent-set-20261219a-r2/source/e4_assets.py',
        '4cef65d4c5d34270ddc2af7c3b1251e5fff5ec7bd0b4f004d265f78fb9f035ff'),'full_scene')
    spec,names=EA.canonical()
    group,_=EA.subgroup_inputs(spec,names)
    assert list(stems)==list(names)
    scenes,ix=np.unique([group[s][0] for s in stems],return_inverse=True)
    assert len(scenes)==364
    wt=np.vstack([np.ones(len(ix),int),np.arange(len(scenes))[:,None]!=ix])
    q=E.CLASSES.index('tricycle')
    tri=np.array([r['c']=='tricycle' for r in ledger])[:,None]
    sc=np.array([r['sc'] for r in ledger])
    out=dict(gt=int(n[:,q].sum()),scenes=len(set(ix[n[:,q]>0])),
             novel_gt=int(sum(n[j,q] for j,s in enumerate(stems) if s in novel)),pools={})
    def compute(path,k):
        seal=S.rd(path/'before-labels.json')
        rows=S.gz(S.pin(path/(k+'-noGT.json.gz'),seal['assets'][k]))
        z=np.load(path/(k+'.npz'))
        allpred=[]
        for i,s in enumerate(stems):
            seq=E.top_predictions([E.Box(int(c),tuple(v[:4]),v[-1]) for c,*v in rows[s] if int(c)==q])
            for b,h in zip(seq,flags(g[s],seq)):allpred.append((b.confidence,i,h))
        allpred.sort(key=lambda x:-x[0])
        a=BA.pair_rank(np.array([v[1] for v in allpred]),np.array([v[2] for v in allpred]).T,
                       wt,wt@n[:,q],np,lambda:None)
        assert np.allclose(a[0],z['per_class'][q],atol=1e-8,rtol=0)
        return a,(z['winners']>=0)&tri
    for p in S.P:
        base,h=compute(OUT/'regions/pool',p+'-F')
        out['pools'][p]={}
        for k in 'JDKY':
            ap,z=compute(ROOT/'out/partsH/pool',p+'-'+k)
            d=(ap-base).mean(1)
            plus=z&~h
            minus=h&~z
            out['pools'][p][k]=dict(delta_pp=float(d[0]),by_iou_pp=(ap-base)[0].tolist(),
                leave_one_scene_min_max_pp=[float(d[1:].min()),float(d[1:].max())],
                leave_one_nonpositive=int((d[1:]<=0).sum()),max_abs_change_pp=float(np.max(abs(d[1:]-d[0]))),
                gained=count(plus),lost=count(minus),changed_scenes=len(set(sc[(plus|minus).any(1)])),
                gains_scenes=len(set(sc[plus.any(1)])),losses_scenes=len(set(sc[minus.any(1)])))
    out['resources']=resources(tic)
    write(ROOT/'out/concentration.json',out)
    print('COMPLETE',out['gt'],out['scenes'],out['pools']['P2E2']['J'])
if __name__=='__main__':main()
