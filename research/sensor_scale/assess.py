"""Read the saved point probes and existing paired evidence. No refitting to H600."""
from points import HERE, E, E5, RUN, val, train, size, np, getbank, json, gzip, hashlib, Path, time
from probe import arms, ExtraTreesRegressor, matrix

def truth():
    p=Path('runs/val/mmd-r9b/joint-v1/truth.json.gz')
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d'
    with gzip.open(p) as f:
        data=json.load(f)['truth']
    return {p.stem:[E.Box(int(c),tuple(r[:4]),r[4]) for c,*r in data[p.stem]] for p in val}


def groups(gt):
    names=list(gt)
    keys=[(s,i) for s in gt for i in range(len(gt[s]))]
    ids={k:j for j,k in enumerate(keys)}
    cats=np.array([gt[s][i].category for s,i in keys])
    wh=np.array([gt[s][i].xywh[2:] for s,i in keys])*size
    z=json.loads(Path('runs/val/mmd-r4a-scene-reviewed.json').read_bytes())['scene_groups']
    seen={z[p.stem] for p in train if p.stem in z}
    novel={s for s in names if s in z and z[s] not in seen}
    assert len(novel)==145
    folds=json.loads(Path('docs/evidence/r31_astra/split.json').read_bytes())['folds']
    scenes={x['stem']:str(x['scene']) for f in folds for x in f}
    scene=np.array([scenes[s] for s,i in keys])
    a=[]
    for pool in ['P2E2','P13E2']:
        f=np.load(E5/'score'/(pool+'-A.npz'))
        assert names==f['stems'].tolist()
        a.append(f['winners']>=0)
    miss=~(a[0]|a[1])
    hit=a[0]&a[1]
    cov=np.zeros_like(miss)
    gain=np.zeros_like(miss)
    p=RUN/'dot62-h600-proof-20261221a/output-r2/target-events.jsonl.gz'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='99474ae05f1a812a8233118eeba1e00e19b1cfd856a9cda1790d1e287450b3d9'
    with gzip.open(p) as fp:
        for row in map(json.loads,fp):
            i=ids[row['stem'],row['gt_idx']]
            assert row['cat']==cats[i]
            j=E.IOU_THRESHOLDS.index(row['threshold'])
            gain[i,j]|=row['status']=='gained'
            cov[i,j]|=row['native_iou']>=row['threshold']
    sets={'all':cats>=0,'novel':np.array([s in novel for s,i in keys]),'small':wh.prod(1)<1024}
    for k,j in [(0,0),(0,5),(5,8),(8,9)]:
        sel=miss[:,j] if j==0 else miss[:,j]&hit[:,k]
        name='gap'+str(round(100*E.IOU_THRESHOLDS[j]))
        sets[name]=sel
        sets[name+'_unrecovered']=sel&~gain[:,j]
        sets[name+'_uncovered']=sel&~cov[:,j]
    for c,name in enumerate(E.CLASSES):
        sets[name]=cats==c
    return wh,scene,sets


def coverage(gt,bank):
    return np.asarray([max((E.iou(b.xyxy,r.xyxy) for r in bank[s] if r.category==b.category),default=0.)
                       for s in gt for b in gt[s]])


def row(v,m):
    return [round(float(v[m].mean()),5),*[int((v[m]>=t).sum()) for t in [.5,.75,.9]]]


def paired(d,scene):
    _,ix=np.unique(scene,return_inverse=True)
    n=np.bincount(ix)
    delta=np.bincount(ix,weights=d)
    rng=np.random.default_rng(46)
    w=rng.multinomial(len(n),np.full(len(n),1/len(n)),1000)
    return np.round([d.mean(),*np.quantile((w@delta)/(w@n),[.025,.975])],5).tolist()


def main():
    gt=truth()
    wh,sc,sets=groups(gt)
    assert [sets[k].sum() for k in ['gap50','gap75','gap90','gap95']]==[115,629,1808,834]
    t=dict(np.load(HERE/'train.npz'))
    b=dict(np.load(HERE/'blind.npz'))
    o=dict(np.load(HERE/'oracle.npz'))
    assert np.allclose(o['wh'],wh) and np.array_equal(o['P'][:,:12].argmax(1),[x.category for seq in gt.values() for x in seq])
    bank=getbank()
    src={s:E.top_predictions([E.Box(int(c),tuple(r[:4]),r[4]) for c,*r in bank[s]]) for s in gt}
    scores={}
    by_wh=dict(np.load(HERE/'blind-pred.npz'))
    predicted={}
    actual={}
    for k in ['source']+arms:
        if k=='source':
            boxes=src
        else:
            xy=b['P'][:,12:14]
            boxes={s:[] for s in gt}
            j=0
            for i,s in enumerate(gt):
                for r in src[s]:
                    assert b['img'][j]==i and b['P'][j,r.category]==1
                    boxes[s].append(E.Box(r.category,(*xy[j],*by_wh[k][j]),r.confidence))
                    j+=1
            assert j==len(xy)
            model=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=4,random_state=46,n_jobs=1)
            model.fit(matrix(t,k),np.log(t['wh']))
            pred=np.exp(model.predict(matrix(o,k)))
            inter=np.minimum(pred,wh).prod(1)
            predicted[k]=inter/(pred.prod(1)+wh.prod(1)-inter)
        assert all(E.valid_box(r) for seq in boxes.values() for r in seq)
        actual[k]=coverage(gt,boxes)
        a=E.score_competition(gt,boxes)
        scores[k]={x:round(float(a[x])*100,5) for x in ['mAP50-95','mAP50','AP75']}
        print(k,scores[k])
    out={'scores_pct':scores,'groups':{}}
    for k,m in sets.items():
        d={'n':int(m.sum()),'scenes':len(set(sc[m])),'size':{},'proposals':{}}
        for label,aa in [('size',predicted),('proposals',actual)]:
            d[label]={a:row(v,m) for a,v in aa.items()}
            if k in ['all','novel','gap50','gap75','gap90','gap75_uncovered','gap90_uncovered']:
                d[label+'_paired']={a+'-'+c:paired((aa[a]-aa[c])[m],sc[m]) for a,c in [
                    ('PRMD','PRM'),('PRMD','PRMS'),('PRMI','PRMJ'),('PRMID','PRMI')]}
        out['groups'][k]=d
    out['time_cpu']=time.process_time()
    (HERE/'result.json').write_text(json.dumps(out,ensure_ascii=False,indent=1)+'\n')

if __name__=='__main__':
    main()
