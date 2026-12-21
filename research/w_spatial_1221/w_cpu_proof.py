"""CPU-only real W audits. Canary checkpoints are explicitly non-production."""
import hashlib,json,math,os,random,resource,signal,sys,time
from pathlib import Path
import numpy as np
from w_driver import A,C,R,ART,RUN,ARMS,INIT,CHANGE,ROOT,fs_gate,init,out,need,rd,sync,native_probe,prepare_bundle,M,MAN,h600_axis
from train_step import update
from spatial import small,axes,transport,warp_batch
START=time.monotonic()
CPU=ART/'cpu-proof'
def result(name,**r):
    return out(CPU/name,{**r,'wall_s':time.monotonic()-START,'cpu_s':time.process_time(),'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'cuda_used':False})
def ck_path(arm):
    need(arm in ('common',*ARMS),'CPU proof checkpoint owner')
    p=CPU/arm;p.mkdir(mode=0o700,exist_ok=True)
    need(p.is_relative_to(CPU) and not p.is_symlink(),'private CPU path')
    return p/f'model-step-{7001 if arm=="common" else 7002}.ckpt'

def cpu_source(arm,step):
    if step==7000:
        need(arm=='common','one shared unaltered original preflight update')
        return R.INIT,INIT,None
    source_arm='common' if step==7001 else arm
    p=ck_path(source_arm); done=rd(p.parent/'commit.json'); read=rd(p.parent/'readback.json')
    need(done['scope']=='W_CPU_NONPRODUCTION' and done['arm']==source_arm and done['to_step']==step
         and read['checkpoint_sha256']==done['sha256'] and read['optimizer_steps']==step
         and read['model_loaded'] and read['optimizer_loaded'] and read['rng_restored_cpu']
         and read['pid']!=done['pid'],'independently verified CPU checkpoint required')
    return p,done['sha256'],read

def caps(torch):
    return lambda ts: int(max(float(q['step']) for q in ts.state.values()))
def rng_cpu_get(torch,cuda_opaque):
    a,b,c,d,e=np.random.get_state()
    return dict(python=random.getstate(),numpy=[a,b.tolist(),int(c),int(d),float(e)],cpu=torch.get_rng_state(),cuda=cuda_opaque)
def rng_cpu_set(torch,z):
    random.setstate(z['python']);a,b,c,d,e=z['numpy']
    np.random.set_state((a,np.array(b,dtype=np.uint32),c,d,e));torch.set_rng_state(z['cpu'])
    q=rng_cpu_get(torch,z['cuda'])
    need(q['python']==z['python'] and q['numpy']==z['numpy'] and torch.equal(q['cpu'],z['cpu']) and not torch.cuda.is_initialized(),'CPU RNG actual restore')
def geometry():
    torch=init('cpu')
    f=C.fit_source(); ds=f.data()
    geometry_meta=dict(anchors={'adamw_plan':A.COSINE_TARGET,'original_steps_per_epoch':700},rows=[],h600_image_name_axis_count=len(h600_axis()))
    for n in (7000,7001,7002,7003,7700,7701):
        pair,flips=A.sampler(ds,n)
        base,tr=f.batch(torch,pair,'cpu',flips)
        original,nf=f.batch(torch,pair,'cpu',[False]*2)
        for i,t in enumerate(tr):
            b0=nf[i]['boxes'].clone()
            if flips[i]:b0[:,0]=1-b0[:,0]
            need(torch.equal(b0,t['boxes']),'true original flip box identity')
        fallback=[]
        for arm in ARMS:
            xv,tx=warp_batch(base.clone(),[{k:y.clone() for k,y in d.items()} for d in tr],'cpu',arm,n)
            need(xv.shape==base.shape and torch.isfinite(xv).all(),'canvas override')
            coord=[]; ntrans=0
            for i,(t,wt) in enumerate(zip(tr,tx)):
                image_id=int(t['image_id'].item())
                for k in ('labels','image_id','orig_size'):
                    need(torch.equal(t[k],wt[k]),'frozen ID/class/order/size')
                a=t['boxes'].numpy().astype('float64');b=wt['boxes'].numpy().astype('float64')
                need(len(a)==len(b) and b.shape[1]==4 and (b[:,2:]>0).all(),'same nondegenerate target counts')
                lo=b[:,:2]-b[:,2:]/2; hi=b[:,:2]+b[:,2:]/2
                need((lo>=-1e-6).all() and (hi<=1+1e-6).all(),'boxes must stay within normalized canvas')
                m=axes(a,arm) if (image_id+n//700)%2==0 else None
                z0=float((xv[i]-base[i]).abs().mean())
                if m is None:
                    need(torch.equal(xv[i],base[i]) and np.array_equal(a,b),'inactive bitwise identity')
                    coord.append(dict(enabled=False,flip=bool(flips[i]),gt=len(a),small=int(small(a).sum())));continue
                ntrans+=1
                _,fw,iv=m
                need(np.all(fw[:,0]==0) and np.all(fw[:,-1]==1) and np.all(np.diff(fw)>0),'non-monotonic or disconnected mapping')
                target=transport(a,m);err=max(abs(transport(b,m,reverse=True)-a).flat)
                need(np.allclose(target,b,atol=6e-8,rtol=0) and err<3.e-6 and z0>0,'actual warp mismatch')
                # Manual color-channel bilinear samples in the actual original image at the recorded inverse map.
                def by_interp(u,v):
                    x,y=np.clip([iv[0,u]*1024-.5,iv[1,v]*1024-.5],0,1023)
                    i0,j0=math.floor(x),math.floor(y);i1,j1=min(1023,i0+1),min(1023,j0+1)
                    a0,b0=x-i0,y-j0;im=base[i].numpy()
                    return (1-a0)*(1-b0)*im[:,j0,i0]+a0*(1-b0)*im[:,j0,i1]+(1-a0)*b0*im[:,j1,i0]+a0*b0*im[:,j1,i1]
                ref=max(float(abs(xv[i,:,v,u].numpy()-by_interp(u,v)).max()) for u,v in [(0,0),(1023,1023),(112,512),(500,600),(1000,12),(512,512)])
                need(ref<3e-3,'inverse mapping disagrees with real pixels')
                ratio=(b[:,2:]*np.reciprocal(a[:,2:])).prod(1)
                coord.append(dict(enabled=True,flip=bool(flips[i]),gt=len(a),small=int(small(a).sum()),roundtrip_px=1024*float(err),pixel_sample_abs_diff=ref,area_ratio_median=float(np.median(ratio)),pixels_changed=z0))
            fallback.append((arm,ntrans))
            geometry_meta['rows'].append(dict(arm=arm,absolute_before=n,objects=coord))
        need(fallback[0][1]==fallback[1][1],'paired exposure mismatch')
    enabled=[r for r in geometry_meta['rows'] if any(x['enabled']for x in r['objects'])]
    need(len(enabled)>0 and any(x['flip'] and x['enabled'] for r in enabled for x in r['objects']),'actual altered flipped input missing')
    result('geometry.json',outcome='W_REAL_TRAIN1400_GEOMETRY_CPU',**geometry_meta)
def train_or_resume(arm,step):
    torch=init('cpu')
    need((arm,step)==('common',7000) or (arm in ARMS and step in (7001,7002)),'CPU canary scope')
    need(os.getenv('MMD_GPU_LOCK_FD') is None and not os.getenv('MMD_QUEUE_RUN_TOKEN'),'CPU path R5 forbidden')
    p=ck_path(arm); src,digest,check=cpu_source(arm,step)
    fs_gate(p.parent,minimum=2*1024**3)
    z,_=C.load_verified(torch,src,digest,step)
    f=C.fit_source();cfg=f.cfg_variant('X','cpu');m=cfg.model;m.load_state_dict(z['model'],strict=True);f.set_modes(m)
    q=torch.optim.AdamW(f.groups(m,'X'));q.load_state_dict(z['optimizer'])
    e=[z['ema']['module'][k].clone() for k,_ in m.named_parameters()]
    need(caps(torch)(q)==step and len(q.state)==543 and z['scheduler']['last_lrs']==[x['lr'] for x in q.param_groups] and z['sampler']==A.sampler(None,step),'actual CPU source step, sampler or groups')
    rng_cpu_set(torch,z['rng']); opaque=z['rng']['cuda'].clone()
    del z
    ds=f.data(); xs, flips=A.sampler(ds,step)
    # Record frozen cursor equality without publishing private image identifiers.
    if check is not None:
        need(check['cursor_actual_ids']==[im['id'] for im,_ in xs] and check['sampler']==A.sampler(None,step),'resume opens different next training pair')
    watch=m.backbone.backbone.stem.convs[0].conv.weight
    idx=next(i for i,x in enumerate(m.parameters()) if x is watch)
    pre=watch.detach().clone();e0=e[idx].clone()
    trace=dict(warp_images=0)
    # Observe real tensor changes from original W call, after sampler/flip and before loss.
    import spatial
    w0=spatial.warp_batch
    def watched(x,tr,dev,arm,n):
        b=[(v['boxes'].clone(),v['labels'].clone(),v['image_id'].clone()) for v in tr]
        x2,r=w0(x,tr,dev,arm,n)
        trace['warp_images']+=sum(not torch.equal(v[0],t['boxes']) for v,t in zip(b,r))
        need(all(torch.equal(v[1],t['labels']) and torch.equal(v[2],t['image_id']) for v,t in zip(b,r)),'actual training warp labels/identity')
        return x2,r
    try:
        spatial.warp_batch=watched
        loss,gr=update(A,f,m,cfg.criterion.train(),q,e,ds,'W-T' if arm=='common' else arm,step,stats=None)
    finally:
        spatial.warp_batch=w0
    nw=caps(torch)(q); lr=[g['lr'] for g in q.param_groups];evidence=dict(
        scope='W_CPU_NONPRODUCTION',pid=os.getpid(),arm=arm,from_step=step,to_step=nw,loss=float(loss),gradient=float(gr),
        parameter_max_abs=float((watch.detach()-pre).abs().max()),
        ema_max_abs=float((e[idx]-e0).abs().max()),optimizer_slots=len(q.state),original_batch=2,
        lrs=lr,warped_images=trace['warp_images'],flipped_images=int(sum(flips)),
        cpu_rng_and_state_verified=True,original_cuda_rng_dormant_carried=True)
    need(nw==step+1 and math.isfinite(loss) and gr>0 and evidence['parameter_max_abs']>0 and evidence['ema_max_abs']>0 and
         lr==[g['base_lr']*A.lr_scale(step) for g in q.param_groups] and not torch.cuda.is_initialized(),'missing actual native update')
    if arm=='common':need(trace['warp_images']==0,'share prefix only when exact common untreated batch')
    if step==7001:need(trace['warp_images']>0,'trained canary did not engage actual warp')
    if step==7002:
        result(f'{arm}-resume.json',**evidence,source_sha=digest)
    else:
        # Preserve the dormant CUDA RNG as bytes; no masquerading as a GPU run.
        old=A.rng_get
        try:
            A.rng_get=lambda tc,nc:rng_cpu_get(tc,opaque)
            obj=C.save_checkpoint(torch,np,f,m,q,e,nw)
        finally:
            A.rng_get=old
        need(obj['optimizer_steps']==nw and obj['ema']['updates']==nw and not os.path.lexists(p),'do not replace canary')
        temp=p.with_name(f'.pending-model-{nw}')
        with temp.open('xb') as u:torch.save(obj,u);u.flush();os.fsync(u.fileno())
        own=R.sha(temp);os.rename(temp,p);sync(p.parent)
        result(f'{arm}/commit.json',**evidence,source_sha=digest,sha256=own)
def read(arm):
    need(arm in ('common',*ARMS) and os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU reader scope')
    p=ck_path(arm);first=rd(p.parent/'commit.json')
    need(first['scope']=='W_CPU_NONPRODUCTION' and first['pid']!=os.getpid(),'must be a fresh reader process')
    with p.open('rb') as b:os.posix_fadvise(b.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    C.actual_read(p,first['sha256'],7001 if arm=='common' else 7002,p.parent/'readback.json',restore_cpu=True)
def native():
    torch=init('cpu'); z,_=C.load_verified(torch,R.INIT,INIT,7000);b=prepare_bundle(z,'cpu');del z
    from PIL import Image
    im=A.sampler(C.fit_source().data(),7001)[0][0][0]
    p=ROOT/'datasets/Train2000/visible'/im['file_name']
    got=native_probe(b,p,'cpu')
    with Image.open(p) as v: old=M.native_rows(b,v.convert('RGB'),'cpu',('id','hflip'))
    need(got==old and all(len(v)>0 for v in got.values()) and not torch.cuda.is_initialized(),'native ordered row parity')
    packet=json.dumps(got,separators=(',',':'),allow_nan=False).encode()
    result('native.json',outcome='FROZEN_NATIVE_ID_HFLIP_BITWISE_ROWS_TRUE_TRAIN1400',
           raw_sha256=hashlib.sha256(packet).hexdigest(),sizes={k:len(v) for k,v in got.items()},test1000=False,h600_images_read=0,
           no_labels_passed_to_forward=True,h600_axis_manifest_sha256=MAN,ema_sha256=INIT,row_order_parity=True)
if __name__=='__main__':
    args=sys.argv[1:]; need(Path.cwd()==ROOT and os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU proof must not see GPU')
    fs_gate(ART)
    CPU.mkdir(mode=0o700,exist_ok=True)
    if args[0]=='geometry':geometry()
    elif args[0]=='update':train_or_resume(args[1],int(args[2]))
    elif args[0]=='readback':read(args[1])
    elif args[0]=='native':native()
    else:raise ValueError(args)
