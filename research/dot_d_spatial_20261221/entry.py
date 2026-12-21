"""Spatial D, exact frozen detail.py/train_step.py. No job admission or enqueue here."""
from pathlib import Path
import gzip,hashlib,json,math,os,resource,shutil,statistics,subprocess,sys,tempfile,time
ROOT=Path.home()/'projects/mmd'; H=Path(__file__).resolve().parent
SSD=Path.home()/'.local/share/mmd-q-ssd-20261221'; RUN=SSD/'D-spatial-20261221'
PY=Path.home()/'miniconda3/envs/fusion/bin/python'
Q=ROOT/'runs/ops/training-queue/state.json'; LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
CONT=ROOT/'runs/research/astra-h2x-e10-e25-prepared-20261219a/source'
E10='d1b09466a0a45869d58207b8bed6b16cdfb24825b40d18a2c9e20390d52906fc'
CODE='adb5ecc70e1f27de70f0e39a0dff29bdf3efab6a'
PROD=['D-T','D-S']; DUE={7000:7032,7032:7700,7700:8400}
COLD={7000:7001,7001:7002}
P1=ROOT/'runs/research/dot62-h2x-depth-ordinal-p1-20261221a'
O_JSON=P1/'O/complete.json'
O_SHA='54476bc29c3b0c0f9c0b94115a03212eb41e95d092b3bee97b801ed881db1081'
O_END='ddff9823e2cbf893616398efac5288b5da8cda283948d3929978063ea94ab825'
H600_MAN='eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa'
H600_DIM='28af2194e8ac9171b8c2eac0cbd2aeb5442cb3280ea3662f7a4ea9656bf74188'
TRAIN_MAN='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
DECLARED={'detail.py':'20d74e2a9f48e1e3afb7b488799f7f69fb6d9cb9595ab0652df121b3604aee4c',
 'train_step.py':'016d28c0601105d0b7b5922e39c094d9b71c59212ce8e2d760a9b7e0795c346f',
 'spatial.py':'7699bafe3d90663eee603ab7d35516f7f953302018bb26e018db8cc03c50e96a'}
def need(z,msg):
    if not z:raise RuntimeError(msg)
def sha(x):
    with x.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if sys.version_info>=(3,11) else old_hash(f)
def old_hash(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def rd(p):return json.loads(p.read_bytes())
def sync(p):
    fd=os.open(p,os.O_RDONLY);os.fsync(fd);os.close(fd)
def atomic(p,write):
    need(not p.exists(),'protect previously sealed '+str(p))
    fd,f=tempfile.mkstemp(prefix='.'+p.name+'.pending.',dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as x:write(x);x.flush();os.fsync(x.fileno())
        os.link(f,p);sync(p.parent)
    finally:os.unlink(f)
def blob(p,obj):atomic(p,lambda f:f.write(json.dumps(obj,allow_nan=False,indent=1).encode()))
def pack(p,obj):atomic(p,lambda f:f.write(gzip.compress(json.dumps(obj,allow_nan=False,separators=(',',':')).encode(),3,mtime=0)))
def gz(p):
    with gzip.open(p,'rt') as h:return json.load(h)
def init():
    need(Path.cwd()==ROOT and Path(sys.executable)==PY and Path(sys.prefix)==PY.parent.parent,'use canonical TX Fusion and repo cwd')
    need(H==RUN/'source','only isolated D on authorised NVMe')
    x=json.loads(subprocess.check_output(['findmnt','-J','-T',str(RUN)]))['filesystems'][0]
    need(x['target']==str(SSD) and x['source'].startswith('/dev/nvme0n1p3[') and x['fstype']=='ntfs3' and 'rw' in x['options'].split(','),'internal NVMe bind unavailable')
    need(all(sha(H/k)==v for k,v in DECLARED.items()),'frozen spatial support changed')
def blind_roster():
    # Unlike historical dataset_contract(), this does NOT parse the H600 COCO val annotations.
    roster=ROOT/'.e02-split/multimodal_val_30.txt'
    dims=ROOT/'runs/val/mmd-r9b/joint-v1/dimensions.json'
    train=ROOT/'runs/data/mmd-r11-coco/train.json'
    need((sha(roster),sha(dims),sha(train))==(H600_MAN,H600_DIM,TRAIN_MAN),'image-only roster identity')
    files=[Path(s.strip().replace(chr(92),'/')).name for s in roster.read_text().splitlines() if s.strip()]
    stems=[Path(s).stem for s in files]
    d=rd(dims)
    t={Path(x['file_name']).stem for x in rd(train)['images']}
    need(len(stems)==len(set(stems))==len(d)==600 and set(stems)==set(d) and len(t)==1400 and not(set(stems)&t),'H600/Train1400 disjoint image-only axes')
    out={s:dict(file_name=f,width=d[s][0],height=d[s][1]) for s,f in zip(stems,files,strict=True)}
    return out,stems
def precheck():
    init()
    q=rd(O_JSON)
    need(q['raw_sha256']==O_SHA and q['endpoint_sha256']==O_END and q['steps']==8400 and q['views']==['id','hflip'] and q['images']==600 and
      sha(P1/'O/h600/native.json.gz')==O_SHA,'cannot use prior ordinary O')
    need(sha(ROOT/'runs/research/astra-h2x-step52-e10-20261219a/checkpoints/epoch-10.ckpt')==E10,'wrong E10 source')
    _,s=blind_roster()
    return dict(E10=E10,ordinary_sha=O_SHA,ordinary_E12=O_END,freeze_commit=CODE,source_hashes=DECLARED,blind_images=len(s),h600_annotations_read=False,no_gpu=True)
def env(cpu=True):
    d=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    for k in ('PYTHONPATH','PYTHONHOME'): d.pop(k,None)
    if cpu:
        for k in ('MMD_GPU_LOCK_FD','MMD_QUEUE_RUN_TOKEN'):d.pop(k,None)
    return d
def gpu_gate(arm,owner):
    # Draft specs deliberately unauthorized. A later user approval + registered spec is mandatory.
    fd=int(os.environ['MMD_GPU_LOCK_FD']);tok=os.environ['MMD_QUEUE_RUN_TOKEN']
    need(os.path.samefile('/proc/self/fd/'+str(fd),LOCK) and 'mmd-training-queue.service' in Path('/proc/self/cgroup').read_text(),'must hold real R5 global GPU lease')
    need('FLOCK' in Path(f'/proc/self/fdinfo/{fd}').read_text(),'GPU lock fd not held')
    ident='dot62-h2-d-spatial-20261221a-'+arm.lower()
    for _ in range(40):
        q=rd(Q);r=[t for t in q['tasks'] if t['spec']['id']==ident and t['status']=='running']
        f=q.get('release_fence') or {}
        if len(r)==1 and f.get('id')==ident and f.get('token')==tok==r[0].get('run_token') and f.get('pgid')==r[0].get('pid')==owner:
            v=r[0]['spec']
            need(v['authorized'] is True and str(v.get('authorization','')).startswith('Sentinel_'),'missing actual later GPU authorization')
            pin=v.get('D_source_sha256',{})
            need(v.get('D_frozen_contract')==CODE and set(pin)=={'entry.py','detail.py','train_step.py','spatial.py','score.py'} and all(sha(H/k)==z for k,z in pin.items()),'R5 must hold exact frozen D source')
            return fd
        time.sleep(.1)
    raise RuntimeError('R5 custody not proven')
def modules(dev):
    if dev=='cpu':need(os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU cannot see CUDA')
    import torch,numpy as np
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if dev=='cuda':need(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),'expected RTX5050 BF16 device')
    sys.path.insert(1,str(CONT))
    import continuation as C
    import train_step as T
    return torch,np,C,T
def route(arm,dev):
    need(arm in PROD and dev in ('cpu','cuda'),'wrong arm/device')
    d=RUN/('cpu-acceptance' if dev=='cpu' else 'formal')/arm
    (d/'checkpoints').mkdir(parents=True,exist_ok=True)
    return d
def getpaths(d):
    return d/'main.ckpt',d/'detail.pt'
def paths(arm,n,dev):
    return route(arm,dev)/'checkpoints'/f'step-{n}'
def auxlr(n):
    import math
    u=n-7001
    return 2e-6*(u+1) if u<100 else 2e-5+9e-5*(1+math.cos(math.pi*min(1.,(u-99)/1300)))
def fit_ck(z,stage):
    need(z.get('dot_spatial_d',{}).get('mode')==stage,'CPU acceptance cannot seed GPU')
def native_rng(torch,np,C,dev,z,restore):
    if dev=='cuda':
        if restore:C.A.rng_set(torch,np,z)
        return C.A.rng_get(torch,np)
    import random
    if restore:
        random.setstate(z['python']);a,b,c,d,e=z['numpy'];np.random.set_state((a,np.array(b,np.uint32),c,d,e));torch.set_rng_state(z['cpu'])
    s=np.random.get_state()
    # The opaque E10 CUDA state is retained byte-for-byte only for schema/readback.
    # This is a CPU-only acceptance checkpoint; no GPU restoration may use it.
    return dict(python=random.getstate(),numpy=[s[0],s[1].tolist(),int(s[2]),int(s[3]),float(s[4])],cpu=torch.get_rng_state(),cuda=z['cuda'])
def equal_rng(torch,a,b):
    return a['python']==b['python'] and a['numpy']==b['numpy'] and all(torch.equal(a[k],b[k]) for k in ('cpu','cuda'))
def save_native(torch,np,C,fit,m,o,ema,n,dev,oldrng):
    if dev=='cuda':
        z=C.save_checkpoint(torch,np,fit,m,o,ema,n)
    else:
        mod={k:v.detach().cpu() for k,v in m.state_dict().items()};em=dict(mod)
        for (k,_),e in zip(m.named_parameters(),ema,strict=True):em[k]=e.detach().cpu()
        z=dict(format='h2x-admission-full-v1',variant='X',source_commit=C.PIN,parent_sha256=C.X_SHA,train_manifest_sha256=fit.TRAIN_SHA,
         num_classes=12,image_size=1024,optimizer_steps=n,model=mod,ema=dict(module=em,updates=n),optimizer=C.cpu_tree(torch,o.state_dict()),
         rng=native_rng(torch,np,C,dev,oldrng,False),sampler=C.A.sampler(None,n),
         scheduler=dict(global_step=n,warmup_steps=C.A.WARMUP,planned_cosine_steps=C.A.COSINE_TARGET,floor_multiplier=.2,
                        base_lrs=[g['base_lr'] for g in o.param_groups],last_lrs=[g['lr'] for g in o.param_groups]))
    z['dot_spatial_d']=dict(mode=dev,source=CODE,parent=E10,cuda_rng_live=(dev=='cuda'))
    return z
def exact_pair(torch,C,stage,arm,d,n,r,s):
    a,b=getpaths(d)
    z,_=C.load_verified(torch,a,r,n);fit_ck(z,stage)
    need(sha(b)==s,'bad auxiliary checkpoint digest')
    h=torch.load(b,map_location='cpu',weights_only=True)
    need((h['arm'],h['step'],h['ema_updates'],h['schedule']['absolute_step'],h['schedule']['lr'])==(arm,n,n,n,auxlr(n)) and h['source']==CODE,'bad detail cursor/aux EMA time')
    need(h['optimizer']['param_groups'][0]['lr']==auxlr(n),'bad aux lr')
    need(all(int(v['step'])==n-7000 and torch.isfinite(v['exp_avg']).all() and torch.isfinite(v['exp_avg_sq']).all() for v in h['optimizer']['state'].values()),'bad aux AdamW moments')
    need(len(h['optimizer']['state'])==len(h['head'])==len(h['ema']) and all(torch.isfinite(v).all() for k in ('head','ema') for v in h[k].values()),'invalid independent aux states')
    return z,h
def get_prev(torch,C,arm,n,dev):
    if n==7000:return C.load_verified(torch,C.R.INIT,E10,n)[0],None,None
    d=paths(arm,n,dev);p=rd(d/'verified.json')
    need(p['step']==n and p['mode']==dev and p['arm']==arm,'cross-arm or mode receipt')
    z,h=exact_pair(torch,C,dev,arm,d,n,*p['sha'])
    return z,h,p
def build(torch,C,T,arm,z,h,step,dev):
    fit=C.fit_source();cfg=fit.cfg_variant('X',dev);m=cfg.model
    m.load_state_dict(z['model'],strict=True);m.to(dev);fit.set_modes(m)
    o=torch.optim.AdamW(fit.groups(m,'X'));o.load_state_dict(z['optimizer'])
    ema=[z['ema']['module'][k].to(dev,copy=True) for k,_ in m.named_parameters()]
    detail=T.detail_state(m,arm,step,h)
    need(len(o.state)==543 and [g['lr'] for g in o.param_groups]==z['scheduler']['last_lrs'],'base AdamW and LR')
    return fit,cfg,m,o,ema,detail
def verify(arm,step,stage,d,native,aux):
    need(d.parent==paths(arm,step,stage).parent and d.name.startswith(f'.pending-step-{step}-'),'independent readback scope')
    from detail import Detail
    torch,np,C,T=modules('cpu')
    z,h=exact_pair(torch,C,stage,arm,d,step,native,aux)
    fit=C.fit_source();cfg=fit.cfg_variant('X','cpu');m=cfg.model
    m.load_state_dict(z['ema']['module'],strict=True);m.load_state_dict(z['model'],strict=True)
    o=torch.optim.AdamW(fit.groups(m,'X'));o.load_state_dict(z['optimizer'])
    head=Detail(arm=='D-T');head.load_state_dict(h['head'],strict=True);oo=torch.optim.AdamW(head.parameters(),lr=2e-4,weight_decay=.01);oo.load_state_dict(h['optimizer'])
    e=Detail(arm=='D-T');e.load_state_dict(h['ema'],strict=True)
    rng=native_rng(torch,np,C,'cpu',z['rng'],True)
    need(equal_rng(torch,rng,z['rng']) and not torch.cuda.is_initialized(),'independent CPU RNG restore')
    rs,ff=C.A.sampler(fit.data(),step)
    need(z['sampler']==C.A.sampler(None,step) and len(o.state)==543 and len(oo.state)==len(h['head']),'independent optimizers and cursor')
    out=dict(outcome='D_STRICT_INDEPENDENT_FULL_READBACK',mode=stage,arm=arm,step=step,sha=[native,aux],
             pid=os.getpid(),base_count=len(z['model']),ema_count=len(z['ema']['module']),adamw_slots=len(o.state),aux_ema_count=len(h['ema']),aux_adamw_slots=len(oo.state),
             next_id=[v['id'] for v,_ in rs],next_flip=ff,sampler=z['sampler'],main_next_lr=[j*C.A.lr_scale(step) for j in z['scheduler']['base_lrs']],
             aux_next_lr=auxlr(step+1),cuda_initialized=False)
    blob(d/'verified.json',out)
def instrument(model,head):
    x={'stem':[],'in':[],'out':[],'calls':0,'max_delta':0.}
    def sh(_,args,o):x['stem']=list(o.shape)
    def fh(_,args,res):
        x.update(calls=x['calls']+1,**{'in':list(args[0].shape),'out':list(res.shape)})
        x['max_delta']=max(x['max_delta'],float(res.detach().abs().max()))
    return x,(model.backbone.backbone.stem.convs[1].register_forward_hook(sh),head.read.register_forward_hook(fh))
def child_train(arm,first,last,dev,pending,owner):
    need((DUE if dev=='cuda' else COLD).get(first)==last and pending.parent==paths(arm,last,dev).parent and pending.name.startswith(f'.pending-step-{last}-'),'exact pending stage scope')
    if dev=='cuda':
        gpu_gate(arm,int(owner))
        need(os.getenv('CUDA_VISIBLE_DEVICES')=='','must pass hidden from R5');os.environ['CUDA_VISIBLE_DEVICES']='0'
    torch,np,C,T=modules(dev)
    z,h,prev=get_prev(torch,C,arm,first,dev)
    old=z['rng'];last_lr=z['scheduler']['last_lrs']
    fit,cfg,m,o,ema,detail=build(torch,C,T,arm,z,h,first,dev)
    head,ho,hema=detail
    need(equal_rng(torch,native_rng(torch,np,C,dev,old,True),old),'restoring original RNG')
    data=fit.data(); crit=cfg.criterion.to(dev).train()
    rows,ff=C.A.sampler(data,first); rr=[v['id'] for v,_ in rows]
    if prev:need(prev['next_id']==rr and prev['next_flip']==ff,'next real batch does not match receipt')
    del z,h
    watch=dict(m.named_parameters())[C.MATERIAL[0]]
    ewatch=next(e for (k,_),e in zip(m.named_parameters(),ema,strict=True) if k==C.MATERIAL[0])
    root=route(arm,dev);durs=[]
    f=root/f'updates-{first}-{time.time_ns()}.jsonl'
    with f.open('x',buffering=1) as log:
      for n in range(first,last):
        t=time.monotonic();probe=n==first
        if probe:
            track,sinks=instrument(m,head)
            w0=watch.detach().clone();em0=ewatch.detach().clone()
            p0=head.read[-1].weight.detach().clone();h0=hema.read[-1].weight.detach().clone()
        loss,norm=T.update(C.A,fit,m,crit,o,ema,data,arm,n,detail)
        if dev=='cuda':torch.cuda.synchronize()
        durs.append(time.monotonic()-t)
        q=dict(step=n+1,loss=loss,main_gradient=norm,time_s=durs[-1],lr=[g['lr'] for g in o.param_groups],aux_lr=ho.param_groups[0]['lr'],
               allocated=torch.cuda.max_memory_allocated() if dev=='cuda' else 0,reserved=torch.cuda.max_memory_reserved() if dev=='cuda' else 0)
        if probe:
            for hnd in sinks:hnd.remove()
            delta=[float((a.detach()-b).abs().max()) for a,b in [(watch,w0),(ewatch,em0),(head.read[-1].weight,p0),(hema.read[-1].weight,h0)]]
            need(all(v>0 and math.isfinite(v) for v in delta) and track['calls']==1 and track['stem'][0]==2 and track['stem'][-2:]==[256,256] and track['in'][-1]==32 and track['out'][-1]==256,'actual native+aux update path')
            q['actual_first']=dict(main_aux_and_ema_changes=delta,restored_rng=True,restored_next_batch_matches=(prev is not None),shape=track,from_step=first,
                                   prior_lrs=last_lr,batch_fingerprint=hashlib.sha256(json.dumps([rr,ff],sort_keys=True).encode()).hexdigest(),gt_counts=[len(d) for _,d in rows])
            print(json.dumps(q,allow_nan=False),flush=True)
        log.write(json.dumps(q,allow_nan=False)+'\n')
      log.flush();os.fsync(log.fileno())
    main,aux=getpaths(pending)
    atomic(main,lambda d:torch.save(save_native(torch,np,C,fit,m,o,ema,last,dev,old),d))
    dp=T.detail_checkpoint(arm,last,detail)
    dp.update(ema_updates=last,source=CODE,schedule=dict(absolute_step=last,lr=auxlr(last),peak=.0002,floor=.00002,warmup=100))
    atomic(aux,lambda d:torch.save(C.cpu_tree(torch,dp),d))
    blob(pending/'written.json',dict(sha=[sha(main),sha(aux)],pid=os.getpid(),stage=dev,arm=arm,step=last,
        training_median_s=statistics.median(durs),training_wall_s=sum(durs),log=f.name,
        peak_process_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,allocated=q['allocated'],reserved=q['reserved']))
def pause():
    s=os.getenv('MMD_PAUSE_FILE');return bool(s) and Path(s).exists()
def stage(arm,first,last,dev):
    need((DUE if dev=='cuda' else COLD).get(first)==last,'dose changed')
    if dev=='cuda' and pause():return 75
    fd=gpu_gate(arm,os.getpid()) if dev=='cuda' else None
    where=paths(arm,last,dev)
    if where.exists():
        p=rd(where/'verified.json')
        a,b=getpaths(where)
        need(p['step']==last and p['arm']==arm and p['mode']==dev and [sha(a),sha(b)]==p['sha'],'published warm start does not verify')
        print('Already sealed exact stage; no repeated updates.',flush=True);return 0
    need(shutil.disk_usage(where.parent).free>3*1024**3,'physical NVMe free space inadequate')
    temporary=Path(tempfile.mkdtemp(prefix=f'.pending-step-{last}-',dir=where.parent))
    own=[str(PY),'-Bu',__file__]
    subprocess.run(own+['train-child',arm,str(first),str(last),dev,str(temporary),str(os.getpid())],env=env(cpu=dev=='cpu'),pass_fds=(fd,) if fd is not None else (),check=True)
    w=rd(temporary/'written.json')
    subprocess.run(own+['readback',arm,str(last),dev,str(temporary),*w['sha']],env=env(),check=True)
    vr=rd(temporary/'verified.json')
    need(vr['pid']!=w['pid'] and vr['sha']==w['sha'] and vr['step']==last and vr['arm']==arm,'independent readback differs')
    sync(temporary);need(not where.exists(),'do not replace accepted epoch')
    os.rename(temporary,where);sync(where.parent)
    print(json.dumps(dict(mode=dev,stage=last,arm=arm,published=True,allocated=w['allocated'],reserved=w['reserved']),allow_nan=False),flush=True)
    if dev=='cuda' and (pause() or w['reserved']>int(7.6*1024**3)):
        blob(where.parent/f'safe-hold-{last}-{time.time_ns()}.json',dict(step=last,observed_reserved=w['reserved'],operator_pause=pause()))
        return 75
    return 0
def read_for_inference(dev,arm,step):
    torch,np,C,T=modules(dev)
    from detail import Detail
    z,h,vr=get_prev(torch,C,arm,step,dev)
    want=vr['sha']
    fit=C.fit_source();cfg=fit.cfg_variant('X',dev);m=cfg.model
    m.load_state_dict(z['ema']['module'],strict=True);m.eval().to(dev)
    head=Detail(arm=='D-T');head.load_state_dict(h['ema'],strict=True);head.to(dev).eval()
    handles=head.attach(m)
    need(len(handles)==2,'detail must attach exactly once')
    # Keep strong references to handles and head throughout native infer.
    hookscope=(head,handles);stats,obs=instrument(m,head)
    from torchvision import transforms
    tf=transforms.Compose([transforms.Resize((1024,1024),interpolation=transforms.InterpolationMode.BILINEAR),transforms.ToTensor(),
                           transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    del z,h
    if dev=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    from export_h600 import M
    return torch,np,C,fit,(m,cfg.postprocessor.eval().to(dev),tf),M,stats,hookscope,obs,want
def checked_out(views):
    need(set(views)=={'id','hflip'} and all(len(x)<=300 and all(len(q)==6 and all(math.isfinite(v) for v in q) and int(q[0])==q[0] and 0<=q[0]<12 and min(q[3:5])>0 and 0<=q[5]<=1 for q in x) for x in views.values()),'native output contract')
def export(arm,dev):
    if dev=='cuda':
        gpu_gate(arm,os.getpid());need(os.getenv('CUDA_VISIBLE_DEVICES')=='','GPU device hidden initially');os.environ['CUDA_VISIBLE_DEVICES']='0'
    n=7002 if dev=='cpu' else 8400
    torch,np,C,fit,bundle,M,track,keep,obs,ids=read_for_inference(dev,arm,n)
    from PIL import Image
    d=route(arm,dev)
    if dev=='cpu':
        # Read real training RGB only; no H600 or Test1000 used to test loader/inference.
        row,_=fit.data()[850]
        with Image.open(ROOT/'datasets/Train2000/visible'/row['file_name']) as im:pred=M.native_rows(bundle,im.convert('RGB'),'cpu',('id','hflip'))
        checked_out(pred)
        need(not torch.cuda.is_initialized() and track['calls']==2 and track['stem'][-2:]==[256,256] and track['in'][-2:]==[300,32] and track['out'][-2:]==[300,256] and track['max_delta']>0,'detail EMA not used in actual CPU normal query decode')
        result=dict(outcome='D_CPU_ACTUAL_AUX_EMA_BLIND_READ',frozen_base_parent_sha256=E10,main_checkpoint_sha256=ids[0],detail_checkpoint_sha256=ids[1],arm=arm,step=n,detail=track,
                    views={k:len(j) for k,j in pred.items()},blind=True,h600=False,test1000=False,no_gpu=True)
        blob(d/'cpu-export.json',result);print(json.dumps(result),flush=True)
        return 0
    ims,stems=blind_roster();need(M.MAN_SHA==H600_MAN,'native exporter manifest mismatch')
    e=d/'h600';e.mkdir(exist_ok=True);c=e/'chunks';c.mkdir(exist_ok=True)
    t=time.monotonic();out={}
    if (d/'complete.json').exists():
        y=rd(d/'complete.json');need(y['main_sha']==ids[0] and y['detail_sha']==ids[1] and y['raw_sha256']==sha(e/'native.json.gz'),'prior H600 changed')
        return 0
    for i in range(0,600,32):
        if pause():return 75
        p=c/f'{i:03d}.json.gz';names=stems[i:i+32]
        if p.exists():
            r=gz(p);need(r['identity']==ids and list(r['rows'])==names,'stale saved chunk')
        else:
            pp={}
            for s in names:
                row=ims[s]
                with Image.open(ROOT/'datasets/Train2000/visible'/row['file_name']) as im:
                    need(im.size==(row['width'],row['height']),'original H600 image shape')
                    z=M.native_rows(bundle,im.convert('RGB'),'cuda',('id','hflip'))
                checked_out(z);pp[s]=z
            r=dict(identity=ids,rows=pp)
            pack(p,r)
        out.update(r['rows'])
        if track['calls']:
            need(track['max_delta']>0 and track['in'][-2:]==[300,32] and track['out'][-2:]==[300,256],'loaded detail EMA not used in real decoder')
        print(f'{arm} export {len(out)}/600',flush=True)
    need(list(out)==stems and len(out)==600,'wrong full H600 roster')
    p=e/'native.json.gz'
    if not p.exists():pack(p,out)
    need(gz(p)==out,'sealed raw candidate readback')
    blob(d/'complete.json',dict(outcome='D_SPATIAL_NATIVE_H600_COMPLETE',arm=arm,step=n,main_sha=ids[0],detail_sha=ids[1],frozen_base_parent_sha256=E10,
      raw_sha256=sha(p),manifest_sha256=M.MAN_SHA,images=600,views=['id','hflip'],labels_read=False,test1000=False,
      eval_aux_ema_proof=track,export_wall_s=time.monotonic()-t,reserved=torch.cuda.max_memory_reserved()))
    return 0
if __name__=='__main__':
    init()
    c,*a=sys.argv[1:]
    if c=='stage':sys.exit(stage(a[0],int(a[1]),int(a[2]),a[3]))
    if c=='train-child':child_train(a[0],int(a[1]),int(a[2]),a[3],Path(a[4]),a[5])
    elif c=='readback':verify(a[0],int(a[1]),a[2],Path(a[3]),*a[4:])
    elif c=='export':sys.exit(export(a[0],a[1]))
    elif c=='precheck':print(json.dumps(precheck(),allow_nan=False),flush=True)
    else:raise SystemExit('unknown command')
