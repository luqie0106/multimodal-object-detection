"""Relate each sealed new stream to the union of the previous thirteen, after evaluation."""
from points import np,HERE,json,gzip,E,sys
from assess import truth,groups,coverage

gt=truth()
wh,scene,sets=groups(gt)
where=HERE if len(sys.argv)==2 else HERE/sys.argv[2]
score=where/sys.argv[1]
classes=np.array([b.category for seq in gt.values() for b in seq])
out={}
for name in ('mask','shift','real'):
    with gzip.open(where/(name+'.json.gz')) as f:
        bank=json.load(f)
    rows={s:[E.Box(int(c),tuple(r[:4]),r[4]) for c,*r in bank[s]] for s in gt}
    def wins(a):
        q=np.load(score/(a+'-'+name+'.npz'))
        assert q['stems'].tolist()==list(gt)
        return q['winners']>=0
    s,p,r=[wins(a) for a in ('single','P2E2','P13E2')]
    q=coverage(gt,rows)
    groups_out={}
    for t in [50,75,90,95]:
        j=E.IOU_THRESHOLDS.index(t/100)
        for suffix in ['', '_uncovered', '_unrecovered']:
            key=f'gap{t}'+suffix
            mask=sets[key]
            m=mask & (q>=t/100)
            groups_out[key]=dict(n=int(mask.sum()),covered=int(m.sum()),scenes=len(set(scene[m])),
                    class_counts=np.bincount(classes[m],minlength=12).tolist(),single=int((mask&s[:,j]).sum()),
                    p2_gain=int((mask&p[:,j]).sum()),p13_gain=int((mask&r[:,j]).sum()),
                    covered_and_either_gain=int((m&(p[:,j]|r[:,j])).sum()))
    out[name]=groups_out
(where/'cross.json').write_text(json.dumps(out,indent=1)+'\n')
