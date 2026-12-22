"""Exact depth-relational Mask E5 C/S/T shared-forward short screen. No enqueue."""
from pathlib import Path
import gzip,hashlib,json,math,os,random,resource,statistics,subprocess,sys,tempfile,time
R=Path('/home/luqie/projects/mmd');SSD=Path.home()/'.local/share/mmd-q-ssd-20261221'
BASE=SSD/'depth-relational-20261221';SRC=BASE/'source-r1'; FORM=BASE/'formal-r1'; PY=Path.home()/'miniconda3/envs/fusion/bin/python'
Q=R/'runs/ops/training-queue/state.json';LOCK=R/'runs/ops/mmd-next-stage-20261209.gpu.lock'
P0=R/'runs/research/dot-p0-mask-corner-e1-20261221a'; OLD=P0/'formal/export'
PINS={'p0.py':'6cff6785665915dcf81ce4201094474110ad8a94b3b2fac9ebd8ac68fe350e89','corner_head.py':'ab27e432b24e3d593484caa2a199ba1f4ba1279d29f6578b238efb61a5706a82','mechanisms.py':'8e660224c5afd7a8fbee5cb3501e721db0d419c547b275ec0f4d99a5b4663270'}
AUTH='Sentinel_173a3f68f9588191984ccf75861d58aa';ID='dot62-mask-e5-depth-relation-20261222b'
UPC='ef76b7fffddf809368eaf9b55f2d1c1ee0b07f63';GRAPH='96a4b24597e4744f4de59b48c4bf45de44ed2aa801e01d9d8525e40c4da838ab'
F_SHA='4b6293f2a1193b17f13ab316d4bbd5e395ad1119b605f3c1c195254b9d81214c'
G_SHA='f436d5a8d034ae5af604795e86826857fe1dfe9035279cd66d94eec8afac07a3'
P0_TERM='3ce4ec16baa1bf11489e664404f3ef4fd16573c57cae8896c4c12548be298b0d'
ARMS=('C','S','T'); WI=dict(C=0,S=2,T=1); LR=.0002;WD=.01;CEIL=7.6*2**30
COLD={0:1,1:2};GPU={0:32,32:700}
def need(z,msg):
    if not z: raise RuntimeError(msg)
def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as p:
        for b in iter(lambda:p.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def rd(f):return json.loads(f.read_bytes())
def text(o):return json.dumps(o,allow_nan=False,separators=(',',':')).encode()
def fsync(p):
    t=os.open(p,os.O_RDONLY)
    try:os.fsync(t)
    finally:os.close(t)
def write(f,func):
    t=f.with_name('.'+f.name+'.pending-'+str(os.getpid()))
    with t.open('xb') as o:func(o);o.flush();os.fsync(o.fileno())
    try:os.link(t,f);fsync(f.parent)
    finally:t.unlink()
def emit(f,o):write(f,lambda p:p.write(text(o)))
def bank(f,o):write(f,lambda p:p.write(gzip.compress(text(o),compresslevel=1,mtime=0)))
def gz(f):
    with gzip.open(f,'rb') as q:return json.load(q)
def root(dev):return FORM if dev=='cuda' else BASE/'cpu-acceptance-r1'
def init():
    need(Path.cwd()==R and Path(sys.executable)==PY and Path(sys.prefix)==PY.parent.parent and Path(__file__).resolve().parent==SRC,'use exact TX Fusion and NVMe source')
    de=json.loads(subprocess.check_output(['findmnt','-J','-T',str(BASE)]))['filesystems'][0]
    need(de['target']==str(SSD) and de['fstype']=='ntfs3' and de['source'].startswith('/dev/nvme0n1p3[') and 'rw' in de['options'].split(','),'authorized internal NVMe unavailable')
    need(sha(SRC/'depth_graph.py')==GRAPH,'frozen mechanism drift')
def env(cpu=True):
    e={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1'}
    for k in ('PYTHONPATH','PYTHONHOME'):e.pop(k,None)
    if cpu:
        for k in ('MMD_GPU_LOCK_FD','MMD_QUEUE_RUN_TOKEN'):e.pop(k,None)
    return e
def gpu_gate(owner):
    fd=int(os.environ['MMD_GPU_LOCK_FD']);tok=os.environ['MMD_QUEUE_RUN_TOKEN']
    need(os.getenv('CUDA_VISIBLE_DEVICES')=='' and 'mmd-training-queue.service' in Path('/proc/self/cgroup').read_text() and os.path.samefile(f'/proc/self/fd/{fd}',LOCK),'real R5 inherited GPU lock only')
    need('FLOCK' in Path(f'/proc/self/fdinfo/{fd}').read_text(),'kernel-held GPU lock')
    for _ in range(45):
        q=rd(Q);f=q.get('release_fence') or {}; zz=[x for x in q['tasks'] if x['spec']['id']==ID and x['status']=='running']
        if len(zz)==1 and f.get('id')==ID and f.get('gpu') is True and f.get('pgid')==owner==zz[0]['pid'] and f.get('token')==tok==zz[0]['run_token']:
            sp=zz[0]['spec'];need(sp==rd(BASE/'r5-spec-r1.json') and sp['authorized'] is True and sp['authorization']==AUTH and sp['frozen_protocol']==UPC and sp['source_hashes']==pins(),'exact authorized frozen recipe')
            return fd
        time.sleep(.1)
    raise RuntimeError('R5 dispatch custody not proven')
def pins():return {k:sha(SRC/k) for k in ('formal.py','depth_graph.py','score_formal.py')}
def mmod(dev,model=True):
    need(os.getenv('CUDA_VISIBLE_DEVICES')=='','pre-import GPU must be hidden')
    from depth_graph import torch,np,Adapter,graph_tensors,read_raw,rpn_loss,cv
    cv.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if not model:return torch,np,Adapter,None,None,None
    need(all(sha(P0/k)==v for k,v in PINS.items()),'pinned Mask E5 native entry drift')
    sy=sys.argv[:];sys.argv[:]=['p0.py','cold'];sys.path.insert(1,str(P0))
    try:import p0 as p
    finally:sys.argv[:]=sy
    need(os.getenv('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized(),'legacy p0 cold import must stay CUDA-free')
    # gpu_gate has already proven R5 custody for both formal callers.
    # The historical p0 import verifies its *own* cold mode before the device opens.
    print(json.dumps(dict(event='PINNED_P0_IMPORTED_HIDDEN',device=dev,cuda_initialized=False)),flush=True)
    if dev=='cuda':
        os.environ['CUDA_VISIBLE_DEVICES']='0'
        need(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported() and '5050' in torch.cuda.get_device_name(0),'expected actual RTX5050 BF16')
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
    p.DEV=dev
    return torch,np,Adapter,p,p.model(),(graph_tensors,read_raw,rpn_loss)
def init_rng(torch,np,dev):
    random.seed(46);np.random.seed(46);torch.manual_seed(46)
    if dev=='cuda':torch.cuda.manual_seed_all(46)
def rng_dump(torch,np,dev):
    n=np.random.get_state()
    return dict(py=random.getstate(),np=[n[0],n[1].tolist(),int(n[2]),int(n[3]),float(n[4])],cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if dev=='cuda' else None)
def rng_load(torch,np,z,dev):
    random.setstate(z['py']);a,b,c,d,e=z['np'];np.random.set_state((a,np.asarray(b,dtype=np.uint32),c,d,e));torch.set_rng_state(z['cpu'])
    if dev=='cuda':torch.cuda.set_rng_state(z['cuda'])
def addr(cursor):
    epoch,k=divmod(cursor,700)
    order=random.Random(46+epoch).sample(range(1400),1400)
    return order[2*k:2*k+2]
def hcfg(torch,Adapter,dev):
    with torch.random.fork_rng(devices=[0] if dev=='cuda' else []):
        h={};o={}
        for a in ARMS:
            torch.manual_seed(46);h[a]=Adapter().to(dev)
            o[a]=torch.optim.AdamW(h[a].parameters(),lr=LR,weight_decay=WD)
    return h,o
def clock(dev,torch):
    return dict(reserved=torch.cuda.max_memory_reserved() if dev=='cuda' else 0,
                allocated=torch.cuda.max_memory_allocated() if dev=='cuda' else 0,
                host_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
def same(m):
    return all(p.grad is None and not p.requires_grad for p in m.parameters())
def load_ck(torch,np,p,zz,mode,dev,n,models,opts,restore=False):
    z=torch.load(zz,map_location='cpu',weights_only=True)
    expected=(mode,n,p,UPC,GRAPH,pins(),ARMS)
    need((z['mode'],z['updates'],z['parent'],z['protocol'],z['graph_sha'],z['pins'],z['arms'])==expected,'checkpoint scope')
    c=int(z['attempted_batches'])
    need(c>=n and z['skipped_batches']==c-n and z['next_indices']==addr(c) and z['scheduler']=={'name':'constant','lr':LR,'absolute_updates':n},'real checkpoint cursor and LR')
    rg=z['rng'];need(rg['cpu'].dtype==torch.uint8 and rg['cpu'].ndim==1 and rg['np'][0]=='MT19937','random state schema')
    need((mode=='cpu' and rg['cuda'] is None) or (mode=='cuda' and rg['cuda'].dtype==torch.uint8 and rg['cuda'].numel()==16),'correct CUDA RNG schema')
    for a in ARMS:
        m,o=models[a],opts[a]
        m.load_state_dict(z['model'][a],strict=True);o.load_state_dict(z['optim'][a])
        need(len(o.state)==len(list(m.parameters())) and o.param_groups[0]['lr']==LR and o.param_groups[0]['weight_decay']==WD,'actual AdamW state')
        need(all(int(v['step'])==n and all(torch.isfinite(q).all() for q in v.values()) for v in o.state.values()) and all(torch.isfinite(v).all() for v in m.state_dict().values()),'invalid tensors/step')
    if restore:
        rng_load(torch,np,rg,dev); rr=rng_dump(torch,np,dev)
        need(rr['py']==rg['py'] and rr['np']==rg['np'] and torch.equal(rr['cpu'],rg['cpu']) and (dev=='cpu' or torch.equal(rr['cuda'],rg['cuda'])),'actual RNG restore')
    return z
def verify(dir,n,mode,digest):
    torch,np,A,_,_,_=mmod('cpu',False)
    need(sha(dir/'full.pt')==digest and dir.name.startswith('.pending-') and dir.parent==root(mode)/'checkpoints','independent readback directory/integrity')
    m,o=hcfg(torch,A,'cpu')
    z=load_ck(torch,np,Mask_E5(),dir/'full.pt',mode,'cpu',n,m,o,restore=True)
    need(not torch.cuda.is_initialized(),'verify must not access CUDA')
    emit(dir/'verified.json',dict(outcome='DEPTH_CST_INDEPENDENT_FULL_READ',sha256=digest,updates=n,reader_pid=os.getpid(),device=mode,
      attempted_batches=z['attempted_batches'],same_map=True,optimizer_slots={k:len(v.state) for k,v in o.items()},next_indices=z['next_indices']))
def Mask_E5():return '5dbd68eec9dd39a4bf3ec5100545016cac3cf46dda3ab31eb1fef800d915a9d1'
def checkpoint(dev,n):return root(dev)/'checkpoints'/f'update-{n:04d}'
def valid_ck(n,dev):
    d=checkpoint(dev,n); q=rd(d/'verified.json');w=rd(d/'writer.json')
    need(q['updates']==n and q['device']==dev and q['reader_pid']!=w['writer_pid'] and sha(d/'full.pt')==q['sha256']==w['sha256'],'accepted checkpoint identity')
    return d/'full.pt'
def pause():
    t=os.getenv('MMD_PAUSE_FILE');return bool(t and Path(t).exists())
def publish(torch,np,ms,os_,n,c,dev,measured,counts):
    to=checkpoint(dev,n);where=Path(tempfile.mkdtemp(prefix=f'.pending-{n:04d}-',dir=to.parent))
    full=where/'full.pt'
    z=dict(mode=dev,updates=n,parent=Mask_E5(),protocol=UPC,graph_sha=GRAPH,pins=pins(),arms=ARMS,
      attempted_batches=c,skipped_batches=c-n,next_indices=addr(c),model={k:v.state_dict() for k,v in ms.items()},
      optim={k:v.state_dict() for k,v in os_.items()},scheduler={'name':'constant','lr':LR,'absolute_updates':n},
      rng=rng_dump(torch,np,dev),measured=measured,counts=counts)
    write(full,lambda f:torch.save(z,f)); sig=sha(full)
    emit(where/'writer.json',dict(writer_pid=os.getpid(),sha256=sig,updates=n,measured=measured))
    subprocess.run([str(PY),'-Bu',__file__,'verify',str(where),str(n),dev,sig],env=env(),check=True)
    need(rd(where/'verified.json')['reader_pid']!=os.getpid() and not to.exists(),'new independently read boundary only')
    fsync(where);os.rename(where,to);fsync(to.parent)
    print(json.dumps(dict(event='sealed_boundary',updates=n,checkpoint_sha256=sig,attempted=c,**measured)),flush=True)
def geometry_batch(torch,np,gb,rd,p,imgs,names,flips,b):
    dims=(b.tensors.shape[-2]//8,b.tensors.shape[-1]//8)
    raw=[]
    for n in names:
        try:raw.append(rd(R,n))
        except FileNotFoundError:raw.append(None)
    ws=np.stack([gb(x.detach().cpu().permute(1,2,0).numpy(),dd,ff,shape,dims) for x,dd,ff,shape in zip(imgs,raw,flips,b.image_sizes,strict=True)])
    supports=ws>0
    need(np.array_equal(supports[:,0],supports[:,1]) and np.array_equal(supports[:,0],supports[:,2]),'C/S/T common graph support')
    return torch.from_numpy(ws).to(b.tensors.device), supports[:,0].sum((1,2,3)).tolist(),int((ws[:,1]!=ws[:,2]).sum())
def names_of(rows,ix):
    return [next(str(rows[i][k]) for k in ('path','image','image_path','file_name','rgb') if k in rows[i] and isinstance(rows[i][k],(str,Path))) for i in ix]
def use_feature(f,b):
    k=[k for k,v in f.items() if tuple(v.shape[-2:])==(b.tensors.shape[-2]//8,b.tensors.shape[-1]//8)]
    need(len(k)==1 and f[k[0]].shape[1]==256,'the native stride8 P3 feature')
    return k[0]
def advance(torch,np,G,p,m,ms,opts,rows,c,n,dev):
    from torchvision.ops import box_convert,clip_boxes_to_image
    g,raw,rl=G;ix=addr(c);fl=[random.Random(47+i).random()<.5 for i in ix]
    imgs=[];ys=[]
    for i,ff in zip(ix,fl,strict=True):
        z=rows[i];x=p.d.image(z);v=torch.as_tensor(z['gt'],dtype=torch.float32).reshape(-1,5)
        b=clip_boxes_to_image(box_convert(v[:,:4],'xywh','xyxy'),x.shape[-2:])
        need((b[:,2:]>b[:,:2]).all(),'invalid Train1400 target')
        if ff:x=x.flip(-1);b[:,[0,2]]=x.shape[-1]-b[:,[2,0]]
        imgs.append(x);ys.append({'boxes':b.to(dev)})
    with torch.no_grad():
        bt,gt=m.base.transform([x.to(dev) for x in imgs],ys)
        ws,supp,diff=geometry_batch(torch,np,g,raw,p,imgs,names_of(rows,ix),fl,bt)
        if sum(supp)==0:return None
        # A symmetric/constant real depth sample may legally give T == S. Keep
        # that real update; test the existence of the intervention over the dose.
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=dev=='cuda'):f=m.base.backbone(bt.tensors)
    k=use_feature(f,bt)
    outputs={}
    for a in ARMS:
        h,o=ms[a],opts[a]
        with torch.random.fork_rng(devices=[0] if dev=='cuda' else []):
            torch.manual_seed(46000+n-1)
            o.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=dev=='cuda'):
                pp=dict(f);pp[k]=h(f[k],ws[:,WI[a]])
            if n==1: need(torch.equal(pp[k],f[k]),'all zero-init arms must be exact E5 on first feature')
            for j,s in enumerate(supp):
                if not s:need(torch.equal(pp[k][j],f[k][j]),'no-depth graph must be exact identity')
            # Frozen stock RPN loss; FP32 tensors for anchors/matching/stable sampling.
            pp={name:x.float() for name,x in pp.items()}
            u,v,*_=rl(m.base.rpn,bt,pp,gt); loss=u+v
            need(torch.isfinite(loss),'finite RPN loss')
            loss.backward()
            gn=float(h.up.weight.grad.norm())
            need(gn>0 and math.isfinite(gn) and all(x.grad is not None and torch.isfinite(x.grad).all() for x in h.parameters()),'effective gradient in all three arms')
            w=h.up.weight.detach().clone()
            o.step()
            mdelta=float((h.up.weight.detach()-w).abs().max())
            need(mdelta>0 and math.isfinite(mdelta),'actual optimizer update')
            outputs[a]=dict(loss=float(loss.detach()),objectness=float(u.detach()),reg=float(v.detach()),grad=gn,update=mdelta)
    need(same(m),'the Mask E5 detection network must remain frozen')
    return dict(edges=supp,true_vs_misaligned_diff=diff,feature_key=k,feature_shape=list(f[k].shape),
      gt_count=sum(len(z['boxes']) for z in gt),arms=outputs,batch_token=hashlib.sha256(text([ix,fl])).hexdigest())
def train(first,last,dev):
    need((GPU if dev=='cuda' else COLD).get(first)==last,'exact legal stage only')
    if dev=='cuda':gpu_gate(os.getpid())
    d=root(dev);(d/'checkpoints').mkdir(parents=True,exist_ok=True)
    if checkpoint(dev,last).exists():valid_ck(last,dev);return 0
    torch,np,A,p,m,G=mmod(dev)
    init_rng(torch,np,dev);ms,ops=hcfg(torch,A,dev); rows=p.d.trainset()
    need(len(rows)==1400 and same(m),'frozen real E5 and Train1400 identity')
    resume=[]
    for f in (d/'checkpoints').glob('update-*'):
        if f.is_dir() and f.name[7:].isdigit():
            v=int(f.name[7:])
            if first<=v<last:resume.append(v)
    old=max(resume,default=first);n=c=0
    counts={'edge_total':0,'different_total':0,'zero_support_images':0}
    if old:
        z=load_ck(torch,np,Mask_E5(),valid_ck(old,dev),dev,dev,old,ms,ops,restore=True)
        n=old;c=z['attempted_batches'];counts=z['counts']; del z
    t=time.monotonic();durs=[]
    with (d/f'updates-{first}-{time.time_ns()}.jsonl').open('x',buffering=1) as log:
        startn,startc=n,c
        while n<last:
            if pause():return 75
            need(c-startc<2100,'no effective dose possible with genuine valid depth data')
            t0=time.monotonic(); v=advance(torch,np,G,p,m,ms,ops,rows,c,n+1,dev);c+=1
            if v is None:continue
            n+=1
            if dev=='cuda':torch.cuda.synchronize()
            dt=time.monotonic()-t0;durs.append(dt)
            counts['edge_total']+=sum(v['edges']);counts['different_total']+=v['true_vs_misaligned_diff'];counts['zero_support_images']+=sum(x==0 for x in v['edges'])
            val=dict(updates=n,attempted_batches=c,from_step=n-1,wall_s=dt,lr=LR,restored=n==startn+1 and old>0,**v,**clock(dev,torch))
            log.write(json.dumps(val,allow_nan=False)+'\n')
            if n==startn+1 or n in (32,33,700) or n%50==0:print(json.dumps(val,allow_nan=False),flush=True)
            if n==last or n%100==0:
                need(counts['different_total']>0,'no real/wrong graph intervention over cumulative accepted dose')
                log.flush();os.fsync(log.fileno())
                publish(torch,np,ms,ops,n,c,dev,dict(training_wall=time.monotonic()-t,median_s=statistics.median(durs),**clock(dev,torch)),counts)
                if dev=='cuda' and val['reserved']>CEIL:print('observed reserved memory advisory, not an artificial CUDA OOM',flush=True)
    return 0
def baseline():
    need(sha(OLD/'complete.json')==P0_TERM and sha(OLD/'F.json.gz')==F_SHA and sha(OLD/'geometry.json.gz')==G_SHA,'archived F input identity')
    q=rd(Q); t=q['tasks'][313];sub=rd(OLD/'complete.json')
    need(t['spec']['id']=='dot62-p0-mask-corner-e1-20261221a' and t['status']=='done' and t['release_proof']['safe'] is True and
      t['formal_terminal']['sha256']==P0_TERM and sub['baseline_checked'] is True and sub['labels_read'] is False and sub['candidates']['F']==F_SHA,'F formal GPU readout provenance')
    return gz(OLD/'F.json.gz')
def render(torch,np,p,m,G,models,imgs,names):
    g,raw,_=G; b,_=m.base.transform([x.to(p.DEV) for x in imgs])
    w,sup,miss=geometry_batch(torch,np,g,raw,p,imgs,names,[False,False],b)
    f=m.base.backbone(b.tensors);k=use_feature(f,b);bs={};geom={};moved={}
    for arm in ARMS:
        now=dict(f);now[k]=models[arm](f[k],w[:,WI[arm]])
        moved[arm]=(now[k]-f[k]).abs().flatten(1).amax(1).cpu().tolist()
        need(all(v==0. for j,v in enumerate(moved[arm]) if sup[j]==0),'inference no-depth fallback')
        pp,_=m.base.rpn(b,now)
        bs[arm]=p.readout(m,b,f,pp,[i.to(p.DEV) for i in imgs])
        geom[arm]=[(z/z.new_tensor([s[1],s[0],s[1],s[0]])).cpu().tolist() for z,s in zip(pp,b.image_sizes,strict=True)]
    geom['edges']=sup;geom['delta']=moved;geom['true_vs_wrong_edges']=miss
    return bs,geom
def export(dev):
    if dev=='cuda':gpu_gate(os.getpid())
    n=700 if dev=='cuda' else 2
    torch,np,A,p,m,G=mmod(dev);init_rng(torch,np,dev);ms,opts=hcfg(torch,A,dev)
    weights=valid_ck(n,dev);z=load_ck(torch,np,Mask_E5(),weights,dev,dev,n,ms,opts);del z
    for a in ARMS:ms[a].eval()
    with torch.no_grad():
        if dev=='cpu':
            rows=p.d.trainset(); c=0
            while c<16:
                ix=addr(c);imgs=[p.d.image(rows[i]) for i in ix]
                out,ge=render(torch,np,p,m,G,ms,imgs,names_of(rows,ix))
                if sum(ge['edges'])>0:break
                c+=1
            need(c<16,'no genuine depth in CPU cold decode')
            b,f,pp=p.model_feat(m,imgs);old=p.readout(m,b,f,pp,imgs)
            need(old==p.ex.original(m,imgs)['vanilla'] and all(max(ge['delta'][a])>0 and len(out[a])==2 for a in ARMS) and same(m) and not torch.cuda.is_initialized(),'cold current arm/ordinary F path')
            rs=dict(outcome='DEPTH_CST_CPU_FORMAL_READOUT',frozen_E5=Mask_E5(),ckpt=sha(weights),zero_gpu=True,rendered_images=2,edges=ge['edges'],
                    effective_feature_delta=ge['delta'],native_f_rows=list(map(len,old)),native_current_rows={k:list(map(len,v)) for k,v in out.items()},
                    changed_proposal_rows={k:sum((z/z.new_tensor([shape[1],shape[0],shape[1],shape[0]])).cpu().tolist()!=s for z,s,shape in zip(pp,ge[k],b.image_sizes,strict=True)) for k in ARMS},
                    no_H600_labels=True,**clock(dev,torch))
            emit(root(dev)/'readout.json',rs);print(json.dumps(rs,allow_nan=False),flush=True);return 0
        t0=time.monotonic()
        F=baseline()
        need(sha(p.ex.REF/'receipt.json')==p.ex.REF_SHA and sha(p.ex.REF/'candidates.jsonl.gz')==p.ex.read(p.ex.REF/'receipt.json')['candidate_sha256'],'checked RGB bytes reference')
        with gzip.open(p.ex.REF/'candidates.jsonl.gz','rt') as inp: rgb={Path(z['image']).stem:z['image_sha256'] for z in map(json.loads,inp)}
        rows=p.ex.holdout();stems=[Path(z['file_name']).stem for z in rows]
        need(len(rgb)==len(stems)==len(F)==600 and set(rgb)==set(stems)==set(F),'frozen label-blind H600 only')
        e=root(dev)/'export';(e/'chunks').mkdir(parents=True,exist_ok=True)
        final=e/'complete.json'
        if final.exists():
            q=rd(final)
            need(q['reused_F']==F_SHA and q['checkpoint']==sha(weights) and all(sha(e/(a+'.json.gz'))==q['candidates'][a] for a in ARMS) and sha(e/'geometry.json.gz')==q['geometry_sha'],'already valid formal export')
            return 0
        bind=dict(weight=sha(weights),frozen=Mask_E5(),pins=pins(),F=F_SHA)
        ca={a:{} for a in ARMS};ge={};checks=0;chunks=[];gchanged={a:0 for a in ARMS}
        for i in range(0,600,20):
            if pause():return 75
            names=stems[i:i+20];rr=rows[i:i+20];path=e/'chunks'/f'{i:03}.json.gz'
            if path.exists():
                a=gz(path);need(a['bind']==bind and a['names']==names,'valid resumable H600 chunk')
            else:
                v={k:[] for k in ARMS};g=[]
                for j in range(0,20,2):
                    im=[]
                    for z in rr[j:j+2]:
                        f=p.d.VISIBLE/z['file_name']; s=f.stem; y=f.read_bytes()
                        need(f.name==z['file_name'] and not f.is_symlink() and hashlib.sha256(y).hexdigest()==rgb[s],'actual H600 RGB bytes')
                        x=p.d.cv2.imdecode(np.frombuffer(y,np.uint8),p.d.cv2.IMREAD_COLOR)
                        need(x.shape==(z['height'],z['width'],3),'blind H600 dimensions')
                        im.append(torch.from_numpy(p.d.cv2.cvtColor(x,p.d.cv2.COLOR_BGR2RGB)).permute(2,0,1).float().div_(255))
                    o,k=render(torch,np,p,m,G,ms,im,[x['file_name'] for x in rr[j:j+2]])
                    for a in ARMS:v[a].extend(o[a])
                    for z in range(2):
                        g.append({a:k[a][z] for a in ARMS}|dict(edges=k['edges'][z],feature_delta={a:k['delta'][a][z] for a in ARMS},true_vs_wrong_pair_edges=k['true_vs_wrong_edges']))
                a=dict(bind=bind,names=names,rows=v,geom=g)
                bank(path,a)
            chunks.append(sha(path))
            for a0 in ARMS:ca[a0].update(zip(names,a['rows'][a0],strict=True))
            for s,z in zip(names,a['geom'],strict=True):
                ge[s]=z
                if not z['edges']:
                    need(all(ca[k][s]==F[s] for k in ARMS),'true no-depth fallback does not match archived Mask E5 F')
                    checks+=1
                for k in ARMS:gchanged[k]+=int(z['feature_delta'][k]>0)
            print(json.dumps(dict(event='DEPTH_CST_H600',images=len(ge),fallback_images_verified=checks,**clock(dev,torch))),flush=True)
        need(len(ge)==600 and checks>0 and all(vv>0 for vv in gchanged.values()),'complete native H600 mechanism check')
        qq={}
        for a,v in list(ca.items())+[('geometry',ge)]:
            f=e/(a+'.json.gz')
            if not f.exists():bank(f,v)
            need(gz(f)==v and len(v)==600,'complete native bank independent readback')
            qq[a]=sha(f)
        emit(final,dict(outcome='DEPTH_CST_H600_COMPLETE',images=600,labels_read=False,test1000=False,native_nms=.7,
              checkpoint=sha(weights),reused_F=F_SHA,reused_F_geometry=G_SHA,frozen_E5=Mask_E5(),frozen_protocol=UPC,
              candidates={a:qq[a] for a in ARMS},geometry_sha=qq['geometry'],triggered_feature_images=gchanged,
              no_depth_F_exact=checks,export_wall_s=time.monotonic()-t0,chunk_digests=chunks,**clock(dev,torch)))
    return 0
if __name__=='__main__':
    init()
    mode,*a=sys.argv[1:]
    if mode=='train':sys.exit(train(int(a[0]),int(a[1]),a[2]))
    if mode=='verify':verify(Path(a[0]),int(a[1]),a[2],a[3])
    elif mode=='export':sys.exit(export(a[0]))
    elif mode=='precheck':
        f=baseline();print(json.dumps(dict(outcome='DEPTH_CST_F_REUSED',frozen=Mask_E5(),images=len(f),candidate_sha=F_SHA,geometry_sha=G_SHA),allow_nan=False))
    else:raise RuntimeError('bad mode')
