"""R22-R, P3 only. Run only upon a R22-0 pass of the R-all projection gate."""
from r22 import *
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from r9_cpu.util import arr,iou_matrix

def support(rows,native):
    # r31_astra.credit: unrestricted and not-yet-used best witness at each threshold.
    c,x,_=arr(rows)
    k,z,p=arr(native)
    sim=iou_matrix(x,z)*(c[:,None]==k[None,:])
    out=np.zeros((len(rows),8))
    if len(native):
        for j,t in enumerate((.50,.75,.90,.95)):
            rem=np.where(sim>=t,sim*p,0.)
            out[:,2*j]=rem.max(1)
            for i in range(len(rows)):
                w=rem[i].argmax()
                out[i,2*j+1]=rem[i,w]
                if rem[i,w]>0:rem[i+1:,w]=0
    return out

def permute(d,train,rng):
    # A within-fit-fold bijection. Shift contiguous scene blocks by their largest size.
    src=train.copy()
    strata=3*d.cls[train]+d.size[train]
    scene=np.repeat([d.groups[s] for s in d.stems],100)
    for s in np.unique(strata):
        loc=np.flatnonzero(strata==s)
        _,code,n=np.unique(scene[train[loc]],return_inverse=True,return_counts=True)
        assert 2*n.max()<=len(loc),(s,len(loc),n.max())
        ids=np.lexsort((rng.random(len(loc)),rng.permutation(len(n))[code]))
        src[loc[ids]]=train[loc[np.roll(ids,int(n.max()))]]
    assert np.all(scene[train]!=scene[src]) and np.all(3*d.cls[src]+d.size[src]==strata)
    return src

def run_rank():
    report=read(JOB/'report.json')
    assert report['gate']['R'] is True
    d=initialize()
    assert d.info['paths']==read(JOB/'admission.json')['identity']['paths']
    x=[np.load(JOB/'features.npy')]
    for p in (C.FA['B'],A.R20/'R/B.json.gz',A.R20/'D/B.json.gz'):
        seen=C.candidates(p,d.stems)
        x.append(np.vstack([support(d.ref[s],seen[s]) for s in d.stems]))
        del seen
    x=np.column_stack(x).astype('float32')
    y=np.zeros(len(x))
    groups,_=A.group_data(d)
    for g in groups:
        y[100*d.index[g.stem]+np.array([i for i,b in g.rows])]=(g.base>=0).mean(0)
    cfg=read(ROOT/'r31_astra_config.json')['head']
    assert cfg['max_iter']==80 and cfg['max_leaf_nodes']==15
    pred={name:np.zeros(len(y)) for name in ('learned','isotonic','perm')}
    rng=np.random.default_rng(20261220)
    for f in range(5):
        train=np.flatnonzero(d.fo!=f);test=d.fo==f
        pred['isotonic'][test]=IsotonicRegression(out_of_bounds='clip').fit(d.s[train],y[train]).predict(d.s[test])
        for k,idx in [('learned',train),('perm',permute(d,train,rng))]:
            pred[k][test]=HistGradientBoostingRegressor(**cfg).fit(x[idx],y[train]).predict(x[test])
        info('Rank fold',f)
    arms={};raw={}
    for k,v in pred.items():
        score=np.sqrt(d.s*np.clip(v,.001,1))
        ap,hit=measure(d,rescore(d,score))
        raw[k]=ap
        arms[k]=dict(ap=ap[0],delta=describe(ap-d.ref_ap,d.scene),net_hits=hitdiff(d,hit))
    z=arms['learned']['delta']; v=z['point']
    passed=bool(v[0]>=.10 and z['ci95'][0,0]>0 and v[1]>=-.10 and v[0]>arms['isotonic']['delta']['point'][0])
    out=dict(config=cfg,features=x.shape[1],W0=d.ref_ap[0],rows=len(y),source=os.environ['R22_SOURCE'],
          passed=passed,arms=arms,contrasts={k:describe(raw['learned']-raw[k],d.scene) for k in ['isotonic','perm']})
    compact(JOB/'rank.json',out)
    info('R verdict',passed,v)

if __name__=='__main__':run_rank()

