"""First independent B700 spatial selection: no V1/V2 inputs or H/Test paths."""
import argparse
import collections as co
from dataclasses import replace
import importlib.util,json,os,sys,time
from pathlib import Path
import numpy as np
from spatial_witness import Witness,feature_arm,geometry_input,roi_evidence,project_actual_map,iou,labels,evidence_scores
ROOT=Path.cwd().resolve(); R=ROOT/'runs/research'; sys.path.insert(0,str(ROOT))
PBJ=R/'pbj-x0-20261217a'; PBJS=PBJ/'source/research/pbj'
FOLD=R/'r20-lgf-20261215a/results/Bfolds.json'
SCENES=ROOT/'runs/val/mmd-r4a-scene-reviewed.json'; A=R/'c3r-20261214a/A.json'
PINS={FOLD:'a57832845eb45d60868bec1efcfe13a27fc0d21717642052e63af5c04c2388d6',
SCENES:'2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2',
A:'69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665'}
ARMS=('GEOM','REAL','PERM'); KINDS=('replacement','reserve')
APP='Sentinel_dd23dd0b87e881918aa8383639ebb32e'

def mod(name,path,paths=()):
    sys.path[:0]=list(map(str,paths))
    spec=importlib.util.spec_from_file_location(name,path)
    o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o);return o

def cfg(j):return r.read(j/'freeze.json')

def sources():
    with np.load(r.checked('REF'),allow_pickle=False) as z:
        stems=z['stems'].tolist()
        b=np.concatenate((z['cls'].reshape(700,100,1),z['boxes'].reshape(700,100,4),z['confidence'].reshape(700,100,1)),2).astype('float64')
    g={}
    with r.checked('GD').open() as f:
        for l in f:
            s,wh,rows=r.parse_gd(json.loads(l));assert s not in g;g[s]=(wh,rows)
    assert len(set(stems))==700 and set(g)==set(stems)
    return stems,b,g,[r.bank(k,stems) for k in ('D','F','R')]

def prepare(j):
    from r9_cpu.d2_rt_duplicates_lib import nms
    for p,h in PINS.items():assert r.sha(p)==h,p
    stems,ref,gd,d=sources()
    B=r.read(r.checked('gt'))
    md={Path(x['file_name']).stem:x for x in B['images']}
    scenes=r.read(SCENES)['scene_groups']; folds=r.read(FOLD)
    assert set(md)==set(stems)==set(folds) and len(B['annotations'])==5296
    old={scenes[Path(x['file_name']).stem] for x in r.read(A)['images']}
    held={scenes[s] for s in stems};assert len(held)==290 and not old&held
    fs=co.defaultdict(set)
    for s in stems:fs[scenes[s]].add(folds[s])
    assert all(len(f)==1 for f in fs.values()) and len(set(folds.values()))==5
    params=cfg(j);frames=[]; rows=[]; src=[]; ords=[];qids=[]
    for i,s in enumerate(stems):
        m=md[s]; h,w=m['height'],m['width']; assert (w,h)==gd[s][0] and Path(m['file_name']).name==m['file_name']
        base=[r.asbox(x) for x in ref[i]];assert r.top_predictions(base)==base
        start=len(rows)
        for k,v in [(6,list(enumerate(base)))]+[(k,[(a,r.asbox(x)) for a,x in enumerate(d[k][s])]) for k in range(3)]+[(3,gd[s][1])]:
            indices={id(x):(a,n) for a,(n,x) in enumerate(v)}
            seen=set()
            keep=[b for _,b in v] if k==6 else sorted(nms([b for _,b in v if b.confidence>=.001],params['nms_iou']),key=lambda b:-b.confidence)[:params['per_source']]
            for b in keep:
                ident=b.category,*b.xywh
                if k!=6 and ident in seen:continue
                seen.add(ident)
                idx,qid=indices[id(b)]
                rows.append(r.row(b));src.append(k);ords.append(idx);qids.append(qid if k==3 else -1)
        frames.append(dict(stem=s,filename=m['file_name'],hw=[h,w],group=scenes[s],fold=folds[s],begin=start,end=len(rows)))
    np.savez(j/'geometry.npz',rows=np.asarray(rows,np.float64),source=np.asarray(src,np.int8),
             ordinal=np.asarray(ords,np.int16),native_query_id=np.asarray(qids,np.int16))
    r.write(j/'manifest.json',dict(images=700,count=len(rows),source_count=dict(co.Counter(src)),frames=frames,
            geometry_sha=r.sha(j/'geometry.npz'),pins={k:r.P[k][1] for k in ('D','F','R','GD','REF','gt')},
            no_query_embedding=True))
    print('SEALED',len(rows),dict(co.Counter(src)),flush=True)

def geometry(j):
    m=r.read(j/'manifest.json');assert r.sha(j/'geometry.npz')==m['geometry_sha']
    with np.load(j/'geometry.npz',allow_pickle=False) as f:z={k:f[k] for k in f.files}
    assert len(z['rows'])==m['count'] and len(m['frames'])==700
    return m,z

def extract(j):
    import torch
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name()
    torch.set_num_threads(1);torch.set_num_interop_threads(1); torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    cap=4<<30
    torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory)
    fd=int(os.environ['SW_GPU_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock').stat())
    start=float(os.environ['SW_GPU_T0']);deadline=start+353.
    assert (cfg(j)['vision_dim'],cfg(j)['stride'])==(16,8)
    m,z=geometry(j)
    x=mod('pbj_rgb_stride8',PBJS/'extract.py',(PBJS,))
    pin=r.read(PBJ/'weight-identity.json'); st=x.WEIGHT.stat()
    assert (pin['sha256'],pin['size'],pin['inode'],pin['mtime_ns'])==(x.WEIGHT_SHA,st.st_size,st.st_ino,st.st_mtime_ns)
    assert (x.NFEAT,x.STRIDE)==(384,8)
    model,mean,std=x.model()
    n=m['count']
    vis=np.lib.format.open_memmap(j/'vision.part.npy',mode='w+',dtype=np.float16,shape=(n,10,16))
    mask=np.lib.format.open_memmap(j/'mask.part.npy',mode='w+',dtype=np.bool_,shape=(n,10))
    times=[]; last=0
    with torch.inference_mode(), (j/'extracted.jsonl').open('x') as f:
        for i,row in enumerate(m['frames'],1):
            a,b=row['begin'],row['end'];assert a==last
            H,W=row['hw']; box=np.asarray([r.asbox(q).xyxy for q in z['rows'][a:b]])*[W,H,W,H]
            im,sha=x.read_rgb(row['filename'],(H,W),mean,std)
            projected=project_actual_map(x.infer(model,im))
            v,g=roi_evidence(projected,box,(H,W));assert np.isfinite(v).all()
            vis[a:b]=v.astype(np.float16);mask[a:b]=g;last=b
            now=time.monotonic();times.append(now);reserve=torch.cuda.max_memory_reserved()
            f.write(json.dumps(dict(stem=row['stem'],image_sha=sha,begin=a,end=b))+'\n')
            if i%16==0 or i==700:
                f.flush();os.fsync(f.fileno());vis.flush();mask.flush()
            if reserve>cap or now+5>=deadline:raise TimeoutError('VRAM or GPU hard clock')
            if i in (32,100,200,300,400,500,600,700):
                rem=float(np.median(np.diff(times[-25:]))*1.20*(700-i)+6)
                q=dict(images=i,rows=b,elapsed=now-start,expected_remaining=rem,reserved=reserve)
                print(json.dumps(q),flush=True)
                if i==32:r.write(j/'gpu32.json',q)
                if now+rem>deadline:raise TimeoutError('projected export exceeds fixed limit')
    assert last==n
    del vis,mask
    (j/'vision.part.npy').rename(j/'vision.npy');(j/'mask.part.npy').rename(j/'mask.npy')
    r.write(j/'export.json',dict(images=700,rows=n,vision_sha=r.sha(j/'vision.npy'),mask_sha=r.sha(j/'mask.npy'),
            manifest_sha=r.sha(j/'manifest.json'),pixels_sha=r.sha(j/'extracted.jsonl'),weight_sha=x.WEIGHT_SHA,
            elapsed=time.monotonic()-start,reserved=int(torch.cuda.max_memory_reserved())))

def pairs_and_menus(x,cl):
    o=iou(x,x).astype(np.float32)
    center=(x[:,:2]+x[:,2:])*.5; wh=(x[:,2:]-x[:,:2]).clip(.008)
    d=(np.abs(center[:,None]-center[None,:])/((wh[:,None]+wh[None,:])*.5)).sum(2).astype(np.float32)
    q=o-.13*d;np.fill_diagonal(q,-np.inf)
    top=np.argsort(-q,axis=1,kind='stable')[:,:4]
    pa={tuple(sorted((a,int(b)))) for a,s in enumerate(top) for b in s if a!=b and (o[a,b]>.05 or d[a,b]<1.5)}
    rep=[];res=[]
    for a in range(100,len(x)):
        same=cl[:100]==cl[a]
        strong=np.flatnonzero(same&(o[a,:100]>=.70))
        if len(strong)==1 and strong[0]!=99 and not np.array_equal(x[a],x[strong[0]]):
            b=int(strong[0]);rep.append((a,b));pa.add((b,a))
        if (o[a,:100]*same).max(initial=0)<.50:
            near=np.flatnonzero(same&((o[a,:100]>.02)|(d[a,:100]<1.5)))
            near=sorted(near,key=lambda b:(-float(q[a,b]),int(b)))[:4]
            res.append((a,near));pa.update((int(b),a) for b in near)
    # Keep the identical no-extra-seat afterprocessor and deterministic,
    # label-free support. Avoid jointly outputting a duplicate or the same box.
    both=any(a!=b and (cl[a]!=cl[b] or o[a,b]<.70) for a,_ in rep for b,_ in res)
    if rep and not both:res=[]
    pa=np.asarray(sorted(pa),np.int32).reshape(-1,2); a,b=pa.T
    return o,pa,np.stack((o[a,b],d[a,b].clip(0,6)),1),rep,res

def load(j):
    m,z=geometry(j);ex=r.read(j/'export.json')
    assert ex['manifest_sha']==r.sha(j/'manifest.json') and ex['images']==700 and ex['rows']==m['count']
    assert ex['vision_sha']==r.sha(j/'vision.npy') and ex['mask_sha']==r.sha(j/'mask.npy')
    X=np.load(j/'vision.npy',mmap_mode='r',allow_pickle=False); M=np.load(j/'mask.npy',mmap_mode='r',allow_pickle=False)
    assert X.shape==(m['count'],10,16) and M.shape==(m['count'],10) and X.dtype==np.float16 and M.dtype==np.bool_
    SS=mod('sw_e05_assess',r.checked('assess'))
    stem_order,gt,dims=SS.C.annotation('B')
    assert stem_order==[f['stem'] for f in m['frames']]
    out=[]
    for frame in m['frames']:
        s=frame['stem'];a,b=frame['begin'],frame['end']; rows=z['rows'][a:b]
        considered=[r.asbox(q) for q in rows]
        box=np.asarray([q.xyxy for q in considered]);cl=rows[:,0].astype(int)
        sc=rows[:,5].astype(np.float32);src=z['source'][a:b]
        o,pa,rel,rep,res=pairs_and_menus(box,cl)
        a0,b0=pa.T
        addr={tuple(q):i for i,q in enumerate(pa.tolist())}
        kd=np.where(src==6,1,0); kd[np.asarray([p for p,_ in res],int)]=2
        agree=sum((np.any((o>=.5)&(cl[:,None]==cl[None,:])&(src[None,:]==s0),1)&(src!=s0)).astype(int) for s0 in range(4))
        features=geometry_input(box,sc,cl,kd,np.zeros(len(box),bool),agree)
        assert sum(frame['hw'])==sum(dims[s]) and (frame['hw'][1],frame['hw'][0])==dims[s]
        v=X[a:b];mask=M[a:b]
        perm,n=feature_arm(v,mask,np.zeros(len(v),int),src,kd,cl,sc,np.prod(box[:,2:]-box[:,:2],1),'PERM')
        y=labels(box,pa,np.asarray([p.xyxy for p in gt[s]]).reshape(-1,4),np.asarray([p.category for p in gt[s]],int))
        out.append(dict(stem=s,fold=frame['fold'],group=frame['group'],rows=considered,g=features,mask=mask,
                         REAL=v,PERM=perm,GEOM=np.zeros_like(v),pa=pa,rel=rel,src=src,addr=addr,y=y,
                         rep=rep,res=res,cl=cl,o=o,dose=(bool(rep),bool(res)),perm_moved=n))
    return SS,stem_order,gt,out

def choices(x,model,arm):
    p,_=model.forward(x['g'],x[arm],x['mask'],x['src'],x['pa'],x['rel'])
    gain,rel=evidence_scores(p,x['cl'])
    geom=sorted(((float(gain[a]-gain[b]+.25*(rel[x['addr'][(b,a)]]-.5)),a,b) for a,b in x['rep']),
                key=lambda t:(-t[0],t[1],t[2]))
    new=sorted(((float(gain[a]*(1-max((rel[x['addr'][(b,a)]] for b in n),default=0.))),a,99) for a,n in x['res']),
                key=lambda t:(-t[0],t[1]))
    if geom and new:
        u=np.asarray([a for _,a,_ in geom]);v=np.asarray([a for _,a,_ in new])
        ok=(u[:,None]!=v)&((x['cl'][u,None]!=x['cl'][v])|(x['o'][u[:,None],v]<.70))
        merit=np.asarray([k for k,_,_ in geom])[:,None]+np.asarray([k for k,_,_ in new])
        assert ok.any()
        i,j=np.unravel_index(np.where(ok,merit,-np.inf).argmax(),merit.shape)
        result=[('replacement',geom[i]),('reserve',new[j])]
    elif geom:result=[('replacement',geom[0])]
    elif new:result=[('reserve',new[0])]
    else:result=[]
    assert (any(k=='replacement' for k,_ in result),any(k=='reserve' for k,_ in result))==x['dose']
    return [(k,a,b) for k,(_,a,b) in result],p['same']

def seal_predictions(j,data):
    folds=sorted({z['fold'] for z in data}); acts={};stats={}; edge_out={}
    assert len({x['group'] for x in data if any(x['dose'])})>=20
    assert sum(x['perm_moved'] for x in data)>0
    for arm in ARMS:
        acts[arm]={};edge_out[arm]={}
        for f in folds:
            train=[x for x in data if x['fold']!=f];val=[x for x in data if x['fold']==f]
            assert not {x['group'] for x in train}&{x['group'] for x in val}
            model=Witness(60917+int(f));rng=np.random.default_rng(60917+int(f));steps=0
            for _ in range(2):
                for i in rng.permutation(len(train)):
                    z=train[i]
                    loss,g=model.loss_grad(z['g'],z[arm],z['mask'],z['src'],z['pa'],z['rel'],z['y'],step=.02)
                    if not np.isfinite(loss) or (steps==0 and not np.linalg.norm(g['w'])):
                        raise RuntimeError('absent/invalid real training gradient')
                    steps+=1
            stats[f'{arm}:{f}']=dict(updates=steps,last_loss=loss,train_images=len(train),heldout_images=len(val))
            for x in val:acts[arm][x['stem']],edge_out[arm][x['stem']]=choices(x,model,arm)
            print('fold',arm,f,steps,loss,flush=True)
    r.write(j/'oof_actions.json',dict(acts=acts,fit=stats,permuted_rows=sum(t['perm_moved'] for t in data),
                dose=dict(co.Counter(str(d['dose']) for d in data))))
    np.savez(j/'oof_edge_prob.npz',**{arm:np.concatenate([edge_out[arm][d['stem']] for d in data]).astype('float16') for arm in ARMS})
    return acts,edge_out

def score(j):
    s,stems,gt,data=load(j)
    assert stems==[x['stem'] for x in data]
    fold,groups,boot,masks=s.C.partition(stems,gt,'B')
    assert all(fold[x['stem']]==x['fold'] and groups[x['stem']]==x['group'] for x in data)
    acts,edge_out=seal_predictions(j,data)
    ref={x['stem']:x['rows'][:100] for x in data}
    w=np.vstack([np.ones(700,int),boot,*masks.values()])
    cnt=np.array([np.bincount([b.category for b in gt[t]],minlength=12) for t in stems])
    keys={(t,k):i for i,(t,k) in enumerate((t,k) for t in stems for k in range(len(gt[t])))}
    old=s.assess_arm(ref,gt,stems,w,cnt,keys,None,'REF')
    assert abs(old['ap'][0,0]-43.301305651336754)<1e-9
    with np.load(r.checked('hist'),allow_pickle=False) as hist:
        assert abs(old['ap'][1:601,:11]-hist['draws']).max()<1e-8
    # Once actions are sealed, read maxima on all four true raw lists only for
    # exclusive-TP attribution. Never feed these GT statistics to the scorer head.
    _,_,gd,d=sources(); raw={}
    for im in stems:
        raw[im]=np.asarray([r.coverage_ious([r.asbox(a) for a in v[im]],gt[im]).max(0,initial=0) for v in d]+
                            [r.coverage_ious([b for _,b in gd[im][1]],gt[im]).max(0,initial=0)])
    results={'REF':dict(AP=old['ap'][0],TP=old['tp'].sum(0),FP=old['fp'].sum(0))}
    diff={}
    for arm in ARMS:
        pp=ref.copy()
        for x in data:
            im=x['stem'];out=list(ref[im])
            for k,a,b in acts[arm][im]:
                n=x['rows'][a];out[b]=replace(n,confidence=out[b].confidence)
                assert out[b]!=ref[im][b] and out[b].xywh==n.xywh and (k!='replacement' or out[b].category==ref[im][b].category)
            assert len(out)==100 and r.top_predictions(out)==out
            pp[im]=out
        ev=s.assess_arm(pp,gt,stems,w,cnt,keys,None,arm)
        led={k:co.Counter() for k in KINDS}; novelty={k:np.zeros(10,int) for k in KINDS}
        win={k:np.zeros(10,int) for k in KINDS};crowd=co.Counter()
        for x in data:
            im=x['stem']; g=gt[im]; ii=[keys[im,k] for k in range(len(g))]
            yy=x['y']; L,R=x['pa'].T
            near=yy['duplicate_known'] & (~yy['paired']) & (yy['cls'][L]==yy['cls'][R]) & (x['rel'][:,0]>=.10)
            crowd['different_gt_close_pairs']+=int(near.sum())
            crowd['false_duplicate_alerts50']+=int((near&(edge_out[arm][im]>=.50)).sum())
            for k,a,b in acts[arm][im]:
                q=pp[im][b];src=int(x['src'][a]);c=led[k];c['actions']+=1;c[f'source_{src}']+=1
                ov=r.coverage_ious([q],g)[0];own=(ev['winners'][ii]==b)
                prior=old['winners'][ii];final=ev['winners'][ii]
                excl=raw[im][np.arange(4)!=src].max(0,initial=0)[:,None]<np.asarray(r.T)
                novelty[k]+=(own&(prior<0)&excl).sum(0);win[k]+=own.sum(0)
                if not own[:,0].any():
                    c['no_tp50']+=1
                    if ov.max(initial=0)>=.50:c['duplicate_no_tp50']+=1
                    elif max((r.iou(z.xyxy,q.xyxy) for z in g if z.category!=q.category),default=0)>=.50:c['wrongclass50']+=1
                    else:c['background_or_badloc50']+=1
                if k=='replacement':
                    on=np.flatnonzero(own[:,0]&(prior[:,0]==b))
                    if len(on):
                        jj=int(on[0]);delta=ov[jj]-r.iou(ref[im][b].xyxy,g[jj].xyxy)
                        c['same_object_higher_iou']+=int(delta>0);c['same_object_lower_iou']+=int(delta<0)
                        for cut in (.90,.95):
                            o0=r.iou(ref[im][b].xyxy,g[jj].xyxy)
                            c[f'same_object_gain_{cut}']+=int(o0<cut<=ov[jj])
                            c[f'same_object_loss_{cut}']+=int(ov[jj]<cut<=o0)
                if len(g):
                    ll=np.flatnonzero((prior[:,0]==b)&(final[:,0]<0))
                    for i0 in ll:
                        c['crowded_old_tp_lost']+=int(any(jj!=i0 and z.category==g[i0].category and r.iou(z.xyxy,g[i0].xyxy)>.10 for jj,z in enumerate(g)))
        d0=ev['ap']-old['ap'];diff[arm]=ev['ap']
        results[arm]=dict(AP=ev['ap'][0],TP=ev['tp'].sum(0),FP=ev['fp'].sum(0),
                          AP_delta_pp=d0[0],ci95=np.quantile(d0[1:601],[.025,.975],axis=0).T,fold_delta=d0[601:606],
                          actions={k:dict(v) for k,v in led.items()},actual_wins=win,no_other_raw_source_rescued=novel,
                          heldout_crowded_pair_audit=dict(crowd))
    for t in stems:assert len({tuple(k for k,_,_ in acts[a][t]) for a in ARMS})==1
    cmp={}
    for a in ('GEOM','PERM'):
        d0=diff['REAL']-diff[a];cmp[a]=dict(delta_pp=d0[0],folds=d0[601:606],ci95=np.quantile(d0[1:601],[.025,.975],axis=0).T)
    r.write(j/'report.json',dict(scope='B700 only',images=700,scenes=290,fields=s.META,exact_reference=True,scores=results,
                REAL_minus=cmp,decision='REVIEW_ONLY' if all(results['REAL']['AP'][0]>results[a]['AP'][0] for a in ('GEOM','PERM','REF')) else 'STOP',
                output='no production'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','extract','score']);p.add_argument('job',type=Path);a=p.parse_args()
    if a.mode!='extract':assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    r=mod('sw_gd_native_inputs',R/'gdt12-native-competition-20261218a/src/replay.py')
    assert cfg(a.job)['authorizer']==APP
    {'prepare':prepare,'extract':extract,'score':score}[a.mode](a.job)
