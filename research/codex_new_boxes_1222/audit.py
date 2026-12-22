"""GT-wise accounting. No inference, tuning, editing, fitting or re-ranking."""
import sys
import json
import numpy as np
from box_score import read,ground,baseline,beat,ROOT,RUN,D,S
import e05_competition_eval as E

TH = np.array(E.IOU_THRESHOLDS)
LEDGER = RUN/'dot62-blank-search-20261221/mature-ledger.json'


def iou(t,p):
    a = np.maximum(np.minimum(t[:,None,2:],p[None,:,2:])-np.maximum(t[:,None,:2],p[None,:,:2]),0).prod(2)
    return a/((t[:,2:]-t[:,:2]).prod(1)[:,None]+(p[:,2:]-p[:,:2]).prod(1)-a)


def xy(b):
    return np.c_[b[:,:2]-b[:,2:]/2,b[:,:2]+b[:,2:]/2]


def count(m):
    return m.sum(0).tolist()


def coverage(g,rows):
    t = np.array([b.xyxy for b in g])
    p = np.asarray(rows).reshape(-1,6)
    if len(p)==0:
        return np.zeros((len(t),len(TH),3))
    v = iou(t,xy(p[:,1:5]))
    same = (np.equal.outer([b.category for b in g],p[:,0])*v)
    return np.stack([v.max(1)[:,None]>=TH,same.max(1)[:,None]>=TH,
                     np.stack([((same>=u)*p[:,5]).max(1) for u in TH],1)],-1)


def load_ledger(stems,gt):
    ledger = S.rd(S.pin(LEDGER,'e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6'))
    order = [(s,i,b) for s in stems for i,b in enumerate(gt[s])]
    assert len(order)==len(ledger)==4028
    assert all((s,i,E.CLASSES[b.category])==(r['s'],r['i'],r['c']) and
               np.allclose(b.xywh,r['bbox'],rtol=0,atol=1e-8) for (s,i,b),r in zip(order,ledger))
    return ledger


def arrays(path,stems):
    a = dict(np.load(path))
    assert a['stems'].tolist()==stems and a['original_e05_verified']
    return a['winners']>=0


def main(tag,pooled):
    folder = D/'out'/tag
    receipt,banks = read(folder)
    BA,stems,g,w,n,novel = ground(np,E)
    rows = load_ledger(stems,g)
    test = np.array([r['s'] in novel for r in rows])[:,None]
    classes = np.array([E.CLASSES.index(r['c']) for r in rows])
    scenes = np.array([r['sc'] for r in rows])
    result = dict(gt=len(rows),novel_gt=int(test.sum()),thresholds=TH.tolist(),arms={},pairs={})
    single = {}
    native = {}
    scores = {}
    for k,bank in banks.items():
        path = folder/'pool'/('single-'+k+'.npz') if tag=='regions' else folder/'single'/(k+'.npz')
        single[k]=arrays(path,stems)
        c=np.concatenate([coverage(g[s],bank[s]) for s in stems if g[s]])
        a,h,score = c[:,:,0]>0,c[:,:,1]>0,c[:,:,2]
        native[k] = h
        scores[k] = score
        assert not (single[k]&~h).any()
        result['arms'][k]=dict(any_class=count(a),same=count(h),wrong_only=count(a&~h),
                               single=count(single[k]),novel_single=count(single[k]&test),
                               class_same=[count((classes[:,None]==j)&h) for j in range(12)])
    previous = {}
    final = {}
    for pool in S.P:
        old = baseline(np,stems,pool+'-A')['winners']>=0
        assert np.array_equal(old,np.array([r[pool]['wins'] for r in rows])>0)
        old_any = np.array([r[pool]['any'] for r in rows])[:,None]>=TH
        old_same = np.array([r[pool]['same'] for r in rows])[:,None]>=TH
        strict = ~old_any
        wrong = old_any & ~old_same
        previous[pool] = old
        result[pool]=dict(missing_geometry=count(strict),missing_category_only=count(wrong))
        final[pool]={}
        for k,h in native.items():
            exclusive = h&strict
            cat = h&wrong
            d = dict(strict=count(exclusive),strict_scenes=[len(set(scenes[t])) for t in exclusive.T],
                     strict_novel=count(exclusive&test),class_rescue=count(cat),
                     strict_single=count(exclusive&single[k]),class_single=count(cat&single[k]),
                     strict_score_median=[float(np.median(u[z])) if z.any() else None
                                          for u,z in zip(scores[k].T,exclusive.T)])
            if pooled:
                y = arrays(folder/'pool'/f'{pool}-{k}.npz',stems)
                final[pool][k]=y
                gain = y&~old
                loss = old&~y
                d.update(gained=count(gain),lost=count(loss),net=count(gain)-np.array(count(loss)),
                         gained_novel=count(gain&test),lost_novel=count(loss&test),
                         strict_gain=count(exclusive&gain),strict_single_gain=count(exclusive&single[k]&gain),
                         class_gain=count(cat&gain),native_gain=count(h&gain),no_native_support_gain=count(~h&gain),
                         native_support_loss=count(h&loss))
                d['net']=d['net'].tolist()
                # A fused reference can already be a TP even if none of its inputs alone
                # met this IoU. Separate those cases before asking about conversion.
                dest = folder/'pool'
                name = pool+'-'+k
                sealed = S.rd(dest/'before-labels.json')['assets'][name]
                post = S.gz(S.pin(dest/(name+'-noGT.json.gz'),sealed))
                same_final = np.concatenate([coverage(g[s],post[s])[:,:,1]>0 for s in stems if g[s]])
                assert not (y&~same_final).any()
                for bucket,m in [('strict_fates',exclusive),('class_fates',cat)]:
                    pending=m&~old
                    d[bucket]=dict(old_hit=count(m&old),new_hit=count(pending&y),
                        final_geometry_not_matched=count(pending&same_final&~y),
                        no_final_same_geometry=count(pending&~same_final),
                        single_hit_no_final_geometry=count(pending&single[k]&~same_final),
                        final_gain_novel=count(pending&y&test))
            result[pool][k]=d
    both_missing=~(previous['P2E2']|previous['P13E2'])
    both_found=previous['P2E2']&previous['P13E2']
    result['both_missing']=count(both_missing)
    for k,h in native.items():
        result['arms'][k].update(both_missing_same=count(both_missing&h),
                                both_missing_single=count(both_missing&single[k]))
        if pooled:
            a,b = final['P2E2'][k],final['P13E2'][k]
            result['arms'][k].update(both_gain=count(both_missing&a&b),both_loss=count(both_found&~a&~b))
    pairs = [('V','O')] if tag=='vote' else [('GT','GS'),('CT','CS'),('GT','F'),('CT','F')]
    for new,old in pairs:
        plus=native[new]&~native[old]
        minus=native[old]&~native[new]
        p = dict(new_same=count(plus),lost_same=count(minus),
                 single_gain=count(single[new]&~single[old]),single_loss=count(single[old]&~single[new]),
                 new_same_and_single=count(plus&single[new]))
        if pooled:
            for pool in S.P:
                y,a,r = final[pool][new],final[pool][old],previous[pool]
                p[pool] = dict(new_same_and_gain=count(plus&y&~a),
                               saved_parent=count(r&~a&y),broke_parent=count(r&a&~y),
                               additional_gain=count(~r&~a&y),forfeit_gain=count(~r&a&~y))
        result['pairs'][new+'-'+old]=p
    result['resources']=beat()
    S.emit(folder/('audit-pools.json' if pooled else 'audit.json'),result)
    print('AUDIT_PASS',tag,pooled,beat())


if __name__=='__main__':
    main(sys.argv[1],len(sys.argv)>2)
