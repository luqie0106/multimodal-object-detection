"""Secondary diagnostic: classify each correction sign directly with identical fixed ridge.
Fit on scene-disjoint folds, only axes requiring >=0.5 px correction. Raw inference input:
predicted geometry + visual signal. One (no tuning) electrode-sign draw per object per side.
"""
from probe import *
out=Path(sys.argv[1]); t=time.monotonic()
mf=json.loads((out/'manifest.json').read_text());bits=[]
for name,sha0 in mf['shards'].items():
    p=out/'shards'/name;assert sha(p)==sha0
    with np.load(p,allow_pickle=False) as z:
        if 'empty' not in z:bits.append({k:z[k] for k in z.files})
a={k:np.concatenate([v[k] for v in bits]) for k in bits[0]}
box=a['p'][:,1:5];truth=a['gt'][:,1:5];diff=(truth-box)*1024
z=a['z'];sign=a['signs'];sc=a['sc'];cls=a['gt'][:,0];M='M';arms=['G','T','M','S','P','K']
pred={k:np.zeros_like(diff) for k in arms};state={}
for c in range(4):
    for arm in arms:
        if arm=='G':x=box
        else:
            if arm=='T':v=z
            if arm=='M':v=abs(z)
            if arm=='S':v=z*sign[:,:,None,None]
            if arm=='P':v=z[:,[0,2] if c in (0,2) else [1,3]].reshape(len(z),2,5,4,2).mean(-1)
            if arm=='K':v=z[:,[2,0,3,1][c]]
            x=np.c_[box,v.reshape(len(z),-1)]
        for f in range(5):
            te=sc%5==f;tr=(~te)&(abs(diff[:,c])>=.5)
            mu=x[tr].mean(0);std=np.maximum(x[tr].std(0),1e-6);z1=np.c_[np.ones(len(x)),(x-mu)/std]
            pen=np.eye(z1.shape[1])*10;pen[0,0]=0
            w=np.linalg.solve(z1[tr].T@z1[tr]+pen,z1[tr].T@np.sign(diff[tr,c]));pred[arm][te,c]=z1[te]@w
            k=f'{arm}_{c}_{f}';state[k+'_mu']=mu;state[k+'_std']=std;state[k+'_w']=w
def summarize(mask):
    res={}
    for c in range(4):
        m=mask&(abs(diff[:,c])>=.5);targ=diff[:,c]>0
        assert np.sum(m&targ) and np.sum(m&~targ)
        hits={k:((v[:,c]>=0)==targ) for k,v in pred.items()}
        def ba(arm,m):
            return float((hits[arm][m&targ].mean()+hits[arm][m&(~targ)].mean())/2)
        d={'N':int(m.sum()),'neg_pos':[int(sum(m&~targ)),int(sum(m&targ))],'BA':{k:ba(k,m) for k in arms}}
        for a1,a0 in [('T','M'),('T','S'),('P','K')]:
            w=np.where(targ,0.5/max(1,sum(m&targ)),0.5/max(1,sum(m&~targ)))
            contribution={int(s):float((w*(hits[a1].astype(int)-hits[a0].astype(int)))[m&(sc==s)].sum()) for s in set(sc[m])}
            best=max(contribution,key=contribution.get);without=m&(sc!=best)
            d[a1+'-'+a0]=dict(delta=ba(a1,m)-ba(a0,m),drop_most_helpful_scene=ba(a1,without)-ba(a0,without),positive_negative_tied_scenes=[sum(v>1e-12 for v in contribution.values()),sum(v< -1e-12 for v in contribution.values()),sum(abs(v)<=1e-12 for v in contribution.values())],target_disagreement_wins=int(sum(m&hits[a1]&~hits[a0])),target_disagreement_losses=int(sum(m&hits[a0]&~hits[a1])))
        res[['cx','cy','width','height'][c]]=d
    return res
archive(out/'sign-ridge-state.npz',**state)
archive(out/'sign-oof-readouts.npz',**pred)
result=dict(all=summarize(np.ones(len(sc),bool)),no_padding=summarize(~a['pad']),state_sha256=sha(out/'sign-ridge-state.npz'),oof_sha256=sha(out/'sign-oof-readouts.npz'),cpu_cuda_initialized=torch.cuda.is_initialized(),wall_s=time.monotonic()-t)
js(out/'sign.json',result);print('sign regression complete',len(sc),flush=True)
