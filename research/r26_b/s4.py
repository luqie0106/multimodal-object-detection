"""R26-B §6 only: fixed seats and fixed u, change the terminal old-credit environment."""
from s3 import R, TOP, HFILE, SPECPATH, METRICS, bank, build, order, calc, anchors, compare, effect, summary, metrics, clip
from e05_competition_eval import Box, score_competition
from types import SimpleNamespace as NS
from pathlib import Path
import os, sys, resource, time
import numpy as np

S3=TOP.parent/'r26-b-s3-20261216-1050a'
SHA={
    **{p:HFILE[p] for p in (TOP/'h_parents.npz', TOP/'scores_locked.npz', R.C.C3/'hgroups.json')},
    S3/'ledger.npz':'3bac61ef13a43ef53b7b4183ebec3b9c2962b46ecc2696d6a38941af4cd7fbb8',
    S3/'result.json':'942a966455a22275484a0f397a5563c5d2554458042eb391d6e097c9800bc306',
}
OUT=Path(__file__).resolve().parent

def load_locked():
    for p,digest in SHA.items():assert R.sha(p)==digest,('identity failure',str(p))
    prev=R.read(S3/'result.json')
    assert prev['ledger']==SHA[S3/'ledger.npz']
    spec=R.read(SPECPATH)
    assert dict((k,spec[k]) for k in ('truth','dimensions','folds','manifest'))==prev['v16']
    with np.load(S3/'ledger.npz') as body,np.load(TOP/'h_parents.npz') as p,np.load(TOP/'scores_locked.npz') as z:
        stems=p['stems'].tolist()
        off,cls,box,s,c,v,r,dim=[p[k] for k in ('offsets','cls','p','raw','credit','v','old','dims')]
        assert np.array_equal(z['stems'],stems) and np.array_equal(z['offsets'],off)
        assert np.array_equal(z['class_ids'],cls) and np.array_equal(z['xywh'],box) and np.array_equal(z['raw'],s)
        assert z['arms'].tolist()==['REF','M','N','D','V-only']
        scores=z['score']
        assert np.array_equal(scores[:,0],r)
        b=scores[:,1];u=clip(z['utility'][:,0])
        for k,v0 in [('stems',stems),('offsets',off),('cls',cls),('raw',s),('c',c),('u',u),('REF_v',v),('REF_s',r),('M_s',b)]:
            assert np.array_equal(body[k],v0),k
        wr={k:body[k] for k in ('raw_hit','REF_hit','M_hit','REF_ap','M_ap','REF_rank','M_rank','fold','sid','Z')}
        assert np.array_equal(r,np.sqrt(s*c)) or np.allclose(r,np.sqrt(s*c),atol=2e-16,rtol=0)
        assert np.array_equal(b,np.sqrt(s*(c+u)/2))
    assert len(stems)==600 and len(cls)==59968 and off[-1]==len(cls)
    assert np.all((s>0)&(s<=1)) and np.any(s!=c)
    w=np.sqrt(s*(s+u)/2)  # only new arithmetic arm; s is used exactly, without credit floor
    # Before any label read, lock the two ranking endpoints and original indices.
    np.savez(OUT/'ranks_locked.npz',stems=stems,offsets=off,cls=cls,S=s,W=w,
             prior_s3=SHA[S3/'ledger.npz'])
    R.info('two approved rankings locked',R.sha(OUT/'ranks_locked.npz'))
    E=R.C.E
    assert stems==[p.stem for p in E.validation_images(E.checked(R.ROOT,spec['manifest']),R.ROOT)]
    gt,dims=E.truth_inputs(R.ROOT,spec,stems)
    assert np.array_equal(dim,[dims[p] for p in stems])
    fold,groups,draws,masks=R.C.partition(stems,gt,'H')
    scene,sid=np.unique([groups[p] for p in stems],return_inverse=True)
    wf=np.vstack([np.ones(600,int),draws,*[masks[f'fold{i}'] for i in range(5)],*[sid!=i for i in range(len(scene))]])
    gs=wf@np.array([np.bincount([b.category for b in gt[p]],minlength=12) for p in stems])
    assert wf.shape==(970,600) and gs[601:606].sum(1).tolist()==[892,833,823,749,731]
    co=NS(stems=stems,gt=gt,w=wf,gt_n=gs,scene=scene,imgsid=sid,imgfold=np.array([fold[p] for p in stems]))
    a=bank(co,off,box,cls,r)
    assert np.array_equal(a.fold,wr['fold']) and np.array_equal(a.sid,wr['sid']) and np.array_equal(a.z,wr['Z'])
    a.bins=np.asarray([a.slot<10,v[:,0]==0,(v[:,1::2]<v[:,::2]).any(1)],int)
    return a,prev,wr,s,w,c,u

def cached_raw(a,s,hit):
    # Match identities already stored by S3. Do not rerun that assignment.
    ids=order(a,s)
    rank=np.empty(len(s),int);local=np.empty_like(rank)
    for ix in ids:rank[ix]=np.arange(len(ix))
    for g in a.tables:
        loc=g.ix[np.argsort(-s[g.ix],kind='stable')]
        local[loc]=np.arange(len(loc))
    ap=calc(a,ids,hit)
    pred={stem:[Box(int(a.cls[j]),tuple(a.box[j]),float(s[j])) for j in range(a.off[i],a.off[i+1])]
          for i,stem in enumerate(a.stems)}
    official=score_competition(a.gt,pred)
    gold=np.array([list(official['per_class'][c]['by_iou'].values()) for c in R.CLASSES])*100
    err=abs(ap[:,0]-gold).max()
    assert err<1e-8
    return NS(hit=hit,local=local,s=s,ids=ids,rank=rank,ap=ap,err=err)

def check_pressure():
    # At each read/evaluation boundary, yield rather than compete for a pressured host.
    avg10=lambda k: float(Path('/proc/pressure/'+k).read_text().splitlines()[0].split('avg10=')[1].split()[0])
    mem=int([x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')][0])
    if mem<4*(2**20) or avg10('memory')>1 or avg10('io')>10 or avg10('cpu')>20:
        raise RuntimeError('stop for host resource competition')

def main():
    assert sys.argv[1:]==['S4'] and os.environ['CUDA_VISIBLE_DEVICES']==''
    check_pressure()
    a,prev,wr,s,w,c,u=load_locked()
    check_pressure()
    # W's cached labels may be reused from REF only where its relative same-class order stayed REF.
    rr=cached_raw(a,s,wr['raw_hit'])
    ww=build(a,w,wr['REF_hit'])
    for v in (rr,ww):v.env=anchors(a,v)
    d1=wr['M_ap']-wr['REF_ap']
    effect1=effect(d1)
    assert abs(np.asarray(prev['REF_to_M']['delta']['point'])-effect1['delta']['point']).max()<1e-8
    assert abs(np.asarray(prev['REF_to_M']['delta']['ci95'])-effect1['delta']['ci95']).max()<1e-8
    check_pressure()
    d0=ww.ap-rr.ap
    effect0=compare(a,rr,ww,boot=False,strict_only=True)
    delta=effect(d1-d0)
    z=metrics(d1-d0)[:,0]
    lo,hi=np.quantile(z[1:601],[.0125,.9875])
    loss1=effect1['delta']['point'][0];loss0=effect0['delta']['point'][0]
    assert abs(z[0]-(loss1-loss0))<1e-12
    result=dict(negative=bool(hi<0),positive=bool(lo>0),both_down=bool(loss1<0 and loss0<0),
                point_net_offset=bool(loss0>0 and loss1<=0),
                net_offset_with_negative_evidence=bool(hi<0 and loss0>0 and loss1<=0),
                excludes_delta=bool(lo>-.10 and hi<.10))
    np.savez_compressed(OUT/'new_ledger.npz',stems=a.stems,offsets=a.off,cls=a.cls,parent=a.slot,fold=a.fold,scene=a.scene,sid=a.sid,
       S_s=s,W_s=w,S_ap=rr.ap,W_ap=ww.ap,S_env=rr.env,W_env=ww.env,S_hit=rr.hit,W_hit=ww.hit,
       S_rank=rr.rank,W_rank=ww.rank,S_local=rr.local,W_local=ww.local)
    R.compact(OUT/'result.json',dict(stage='S4',domain='H600 P13E2 fixed B1-T seats',source=os.environ['SRC'],
       protocol='d92aa4a9c9ba708efa704299df4e69b1cf8ed2a6',prior='22984cdaca21fd5d344c51b5ef2346faaae4cfcd',
       inputs={str(p):v for p,v in SHA.items()},v16=prev['v16'],metrics=METRICS,classes=R.CLASSES,iou=R.T,
       rows=len(s),scenes=len(a.scene),s_eq_c=int((s==c).sum()),s_below_credit_floor=int((s<.001).sum()),
       fixed_u_minmax=[u.min(),u.max()],arms={'REF':prev['REF_AP'],'M':prev['M_AP'],
           'S':summary(metrics(rr.ap)),'W':summary(metrics(ww.ap))},replay_new_ap_max_abs_pp=[rr.err,ww.err],
       known_RC_effect=prev['REF_to_M'],identity_effect=effect0,
       J=dict(point=z[0],ci975=[lo,hi],details=delta,criteria=result),
       sampling='original 600 joint scene draws, 364 scenes, seed 20261207',
       locked=R.sha(OUT/'ranks_locked.npz'),ledger=R.sha(OUT/'new_ledger.npz'),
       cpu_s=time.process_time(),maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    R.info('J',z[0],lo,hi,result)
    R.info('complete S4, STOP R26-B')

if __name__=='__main__':main()
