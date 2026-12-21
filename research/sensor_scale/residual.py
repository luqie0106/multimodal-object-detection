"""How much of the lower-threshold winner error concerns scale? No box intervention."""
from assess import truth, groups, paired
from points import json,HERE,E,E5,RUN,getbank,np,gzip

def audit():
    gt=truth()
    wh,scene,sets=groups(gt)
    keys=[(s,i) for s in gt for i in range(len(gt[s]))]
    bank=getbank()
    b={s:sorted(bank[s],key=lambda r:-r[5])[:100] for s in gt}
    off=dict(zip(gt,np.cumsum([0]+[len(b[s]) for s in gt])))
    t=dict(np.load(HERE/'blind-pred.npz'))
    e=np.load(E5/'score/single-vanilla.npz')
    assert list(gt)==e['stems'].tolist()
    hits=e['winners'][:,0]
    for (s,i),a in zip(keys,hits):
        if a>=0:
            u=b[s][a]
            q=gt[s][i]
            assert q.category==u[0] and E.iou(q.xyxy,E.Box(u[0],u[1:5]).xyxy)>=.5
    out={}
    for pool in ['P2E2','P13E2']:
        a=np.load(E5/'score'/(pool+'-A.npz'))
        with gzip.open(RUN/'astra-fusion-round3-a-20261219a-r1'/(pool+'-noGT.json.gz')) as fp:
            src=json.load(fp)
        for k,lo,hi in [('gap75',0,5),('gap90',5,8),('gap95',8,9)]:
            ids=np.where(sets[k])[0]
            target=np.asarray([gt[keys[j][0]][keys[j][1]].xywh for j in ids])
            win=np.asarray([src[keys[j][0]][a['winners'][j,lo]][1:5] for j in ids])
            level=E.IOU_THRESHOLDS[hi]
            def crosses(xy,extent):
                return np.array([E.iou(E.Box(0,g).xyxy,E.Box(0,p).xyxy)>=level for g,p in
                                 zip(target,np.column_stack([xy,extent]))])
            center=win[:,:2]
            dims=win[:,2:]
            scale=np.log(target[:,2:]/dims).mean(1)
            now=crosses(center,dims)
            assert not now.any()
            answer=dict(n=len(ids),center_only=int(crosses(target[:,:2],dims).sum()),
                        wh_only=int(crosses(center,target[:,2:]).sum()),
                        area_only=int(crosses(center,dims*np.exp(scale[:,None])).sum()),
                        too_small=int((scale>0).sum()))
            # The same E5 center and class; direction induced by the information change.
            # No added signal is computed from ground truth or from the A box.
            good=hits[ids]>=0
            sel=ids[good]
            ix=[off[keys[j][0]]+hits[j] for j in sel]
            r=scale[good]
            def agrees(key):
                delta=np.log(t[key][ix]/t['PRM'][ix]).mean(1)
                return ((1+np.sign(delta*r))/2)
            real=agrees('PRMD')
            sham=agrees('PRMS')
            answer.update(e5_matched=len(sel),real_sign=round(float(real.mean()),5),
                shift_sign=round(float(sham.mean()),5),paired=paired(real-sham,scene[sel]))
            out[pool+'_'+k]=answer
    print(json.dumps(out,indent=1))
    (HERE/'residual.json').write_text(json.dumps(out,indent=1)+'\n')

if __name__=='__main__':
    audit()
