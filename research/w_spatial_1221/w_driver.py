"""Frozen adb5ecc7 W continuation, one native R5 process per verified epoch."""
import gzip,json,math,os,resource,shutil,statistics,subprocess,sys,tempfile,time
from pathlib import Path
import numpy as np
from train_step import update

ROOT=Path.home()/'projects/mmd'
RUN=Path(__file__).resolve().parent
R0=ROOT/'runs/research/astra-h2x-e10-e25-prepared-20261219a'
SHARE=Path.home()/'.local/share/mmd-q-ssd-20261221'
ART=SHARE/'W-spatial-20261221'
QUEUE=ROOT/'runs/ops/training-queue/state.json'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
PY=Path.home()/'miniconda3/envs/fusion/bin/python'
INIT='d1b09466a0a45869d58207b8bed6b16cdfb24825b40d18a2c9e20390d52906fc'
COMMIT='adb5ecc7'
ARMS=('W-T','W-S')
GIB=1024**3
CAP=7.6*GIB
CHANGE={'W-T':'true_spatial_density','W-S':'half_period_density_shift'}
NAME={a:'dot62-h2-w-spatial-20261221a-'+a.lower() for a in ARMS}
ANCHORSET={'continuation.py':'d363731b7fe580402ee18f716841c69d94babad713662d863286efcf242ec059','h2_h600.py':'88995a93d20bcee3e7dfdcd5f446950ec6de9cd12f27f720b4ecec4f1b513c14','fit.py':'5bc7027cd4a4a94da2fb06828029d708f00a111633421c53036ab4f6aa6d6657'}
sys.path.insert(1,str(R0/'source'))
import continuation as C
from export_h600 import M
R=C.R; A=C.A

def need(q,msg):
    if not q: raise RuntimeError(msg)
def rd(p):return json.loads(p.read_text())
def sync(p):
    fd=os.open(p,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def out(p,obj):
    fd,f=tempfile.mkstemp(dir=p.parent,prefix='.'+p.name+'.')
    try:
        with os.fdopen(fd,'w') as h:json.dump(obj,h,allow_nan=False,sort_keys=True,indent=1);h.flush();os.fsync(h.fileno())
        need(not os.path.lexists(p),'refuse to replace published receipt');os.rename(f,p);sync(p.parent)
    finally:Path(f).unlink(missing_ok=True)
def verify_source():
    paths=[R0/'source'/'continuation.py', ROOT/'runs/research/astra-h2detr-h600-prep-20261218a/h2_h600.py',
           ROOT/'runs/research/astra-h2detr-prep-20261217a/v2-ema/fit.py']
    for p in paths:need(R.sha(p)==ANCHORSET[p.name],'frozen source bytes changed: '+p.name)

def formal_gate(arm):
    # A preparation draft is deliberately unauthorized. Only a future owner
    # grant + actual live R5 stage + real kernel lock can reach CUDA.
    p=RUN/f'approved-{arm}.json'
    need(p.is_file(),'GPU authority still pending; this is a preparation-only deployment')
    d=rd(p)
    need(d['authorized'] is True and d['id']==NAME[arm] and d['authorization'].startswith('Sentinel_')
         and d['authorization']!='Sentinel_7513a572007081919b15e9c8849e8dfb','no owner GPU execution authority')
    expect=rd(RUN/f'spec-{arm}.draft.json')
    expect.update(authorized=True,authorization=d['authorization'])
    need(d==expect and Path(d['directory']).is_relative_to(ART) and d['gpu'] is True,'armed recipe changed')
    fd=int(os.environ['MMD_GPU_LOCK_FD']);token=os.environ['MMD_QUEUE_RUN_TOKEN'];os.fstat(fd)
    need(os.path.samefile('/proc/self/fd/'+str(fd),LOCK) and
         any('FLOCK' in x and 'WRITE' in x for x in Path(f'/proc/self/fdinfo/{fd}').read_text().splitlines()),
         'R5 exclusive kernel GPU lock')
    need('mmd-training-queue.service' in Path('/proc/self/cgroup').read_text(),'not in live R5 unit')
    for _ in range(40):
        q=rd(QUEUE); fence=q.get('release_fence') or {}
        rows=[v for v in q['tasks'] if v['spec']['id']==NAME[arm] and v['status']=='running']
        if (len(rows)==1 and rows[0]['spec']==d and fence.get('id')==NAME[arm] and fence.get('gpu') is True
            and fence.get('token')==rows[0].get('run_token')==token
            and fence.get('pgid')==rows[0].get('pid')==os.getpid()):
            return
        time.sleep(.1)
    raise RuntimeError('actual R5 per-process fence not proven')

def init(device,arm=None):

    need(Path(sys.executable)==PY and Path(sys.prefix)==PY.parent.parent and Path.cwd()==ROOT,'noncanonical Fusion or checkout')
    verify_source()
    if device=='cuda':formal_gate(arm)
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if device=='cuda':
        fd=int(os.environ['MMD_GPU_LOCK_FD']);os.fstat(fd)
        need(bool(os.environ.get('MMD_QUEUE_RUN_TOKEN')),'R5 authority missing')
        need(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported() and '5050' in torch.cuda.get_device_properties(0).name,'Expected one RTX5050 BF16')
    else:need(os.getenv('CUDA_VISIBLE_DEVICES')=='','independent reader must not see GPU')
    return torch
def ep(arm,n):return ART/arm/'checkpoints'/f'step-{n}'
def paused():
    p=os.getenv('MMD_PAUSE_FILE')
    return bool(p) and Path(p).exists()
def fs_gate(p,minimum=2*GIB):
    shared=subprocess.check_output(['findmnt','-J','-T',str(SHARE),'-o','SOURCE,TARGET,FSTYPE,OPTIONS'],text=True)
    m=json.loads(shared)['filesystems'][0]
    need(m['source'].split('[')[0]=='/dev/nvme0n1p3' and m['target']==str(SHARE) and m['fstype']=='ntfs3' and 'rw' in m['options'].split(',') and 'force' not in m['options'].split(','),'expected dedicated Windows SSD bind, writable without force')
    need(p.is_dir() and p.stat().st_dev==ART.stat().st_dev and os.access(p,os.W_OK),'private SSD arm directory unavailable')
    need(not ART.stat().st_mode&0o077 and shutil.disk_usage(p).free>minimum ,'private mode or physical capacity inadequate')
    return m
def valid_rd(arm,n):
    d=ep(arm,n);p=d/'model.ckpt';ri=rd(d/'readback.json');rc=rd(d/'scope.json')
    require={'arm':arm,'step':n,'contract':COMMIT,'treatment':CHANGE[arm],'source_e10':INIT,'safe_stop_epoch':n//700}
    need(rc==require and ri['status']=='PASS' and ri['optimizer_steps']==n and ri['optimizer_slots']==543 and ri['model_loaded'] and ri['optimizer_loaded'] and ri['rng_restored_cpu'] and not ri['cuda_initialized'],'complete verified W checkpoint scope')
    return p,ri['checkpoint_sha256']
def readback(p,digest,step):
    init_gate=('MMD_GPU_LOCK_FD' not in os.environ and 'MMD_QUEUE_RUN_TOKEN' not in os.environ and os.getenv('CUDA_VISIBLE_DEVICES')=='')
    need(init_gate and ART in p.parents and p.parent.name.startswith('.pending-'),'independent reader scope')
    with p.open('rb') as h:os.posix_fadvise(h.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    C.actual_read(p,digest,step,p.parent/'readback.json',restore_cpu=True)
def save_epoch(torch,fit,m,o,ema,arm,n):
    f=ep(arm,n);fs_gate(f.parent);need(not os.path.lexists(f),'checkpoint collision')
    d=Path(tempfile.mkdtemp(prefix=f'.pending-{n}-',dir=f.parent))
    p=d/'model.ckpt'
    with p.open('xb') as h:
        torch.save(C.save_checkpoint(torch,np,fit,m,o,ema,n),h);h.flush();os.fsync(h.fileno())
    digest=R.sha(p)
    e={**os.environ,'CUDA_VISIBLE_DEVICES':''}
    for k in ('MMD_GPU_LOCK_FD','MMD_QUEUE_RUN_TOKEN'):e.pop(k,None)
    subprocess.run([str(PY),'-Bu',__file__,'readback',str(p),digest,str(n)],env=e,check=True)
    rec=rd(d/'readback.json')
    need(rec['checkpoint_sha256']==digest and rec['optimizer_steps']==n and rec['pid']!=os.getpid() and rec['model_loaded'] and rec['optimizer_loaded'] and rec['rng_restored_cpu'] and rec['optimizer_slots']==543,'independent reader proof mismatch')
    out(d/'scope.json',dict(arm=arm,step=n,contract=COMMIT,treatment=CHANGE[arm],source_e10=INIT,safe_stop_epoch=n//700))
    sync(d);os.rename(d,f);sync(f.parent)
    return rec
def train(arm,first,last):
    need(arm in ARMS and (first,last) in ((7000,7700),(7700,8400)),'frozen scope/dose override')
    if paused():return 75
    fs_gate(ep(arm,last).parent)
    torch=init('cuda',arm); start=time.monotonic()
    if ep(arm,last).exists():
        p,h=valid_rd(arm,last);C.load_verified(torch,p,h,last)
        print(json.dumps(dict(arm=arm,already_verified_terminal_step=last,repeated_updates=0)),flush=True)
        return 0
    p,h=(R.INIT,INIT) if first==7000 else valid_rd(arm,first)
    z,_=C.load_verified(torch,p,h,first)
    fit=C.fit_source();cfg=fit.cfg_variant('X','cuda');m=cfg.model
    m.load_state_dict(z['model'],strict=True);m.cuda();fit.set_modes(m)
    crit=cfg.criterion.cuda().train();o=torch.optim.AdamW(fit.groups(m,'X'));o.load_state_dict(z['optimizer'])
    ema=[z['ema']['module'][k].to('cuda',copy=True) for k,_ in m.named_parameters()]
    ds=fit.data()
    need(len(ds)==1400 and len(o.state)==543,'wrong Train1400 or AdamW restore')
    A.rng_set(torch,np,z['rng']);g=A.rng_get(torch,np)
    need(g['python']==z['rng']['python'] and g['numpy']==z['rng']['numpy'] and torch.equal(g['cpu'],z['rng']['cpu']) and torch.equal(g['cuda'],z['rng']['cuda']),'RNG restore')
    need([g['lr'] for g in o.param_groups]==z['scheduler']['last_lrs'] and z['sampler']==A.sampler(None,first),'scheduler and sampler restore')
    del z
    torch.cuda.synchronize()
    watch=m.backbone.backbone.stem.convs[0].conv.weight
    e_idx=next(i for i,q in enumerate(m.parameters()) if q is watch)
    series=[];exposure=0;armroot=ART/arm
    log=armroot/f'updates-{first}.jsonl'
    if log.exists():log=log.with_name(log.name+f'.retry-{time.time_ns()}')
    with log.open('x',buffering=1) as f:
        for n in range(first,last):
            st=time.monotonic(); rows,flips=A.sampler(ds,n)
            from spatial import small
            batch_stats=[dict(gt=len(ys),eligible=bool((im['id']+n//700)%2==0 and
                         small(np.asarray(ys,dtype=np.float64).reshape(-1,5)[:,1:]).any())) for im,ys in rows]
            exposure+=sum(q['eligible'] for q in batch_stats)
            if n==first:old=watch.detach().clone(); eold=ema[e_idx].clone()
            loss,grad=update(A,fit,m,crit,o,ema,ds,arm,n,stats=None)
            torch.cuda.synchronize()
            seconds=time.monotonic()-st;series.append(seconds)
            res=torch.cuda.max_memory_reserved()
            need(math.isfinite(float(loss)) and math.isfinite(grad) and grad>0,'nonfinite or zero original update')
            row=dict(arm=arm,step=n+1,step_s=seconds,loss=float(loss),grad=grad,rows=[q['id'] for q,_ in rows],flips=flips,warp=batch_stats,
                     reserved_bytes=res,allocated_bytes=torch.cuda.max_memory_allocated(),lr=[q['lr'] for q in o.param_groups])
            f.write(json.dumps(row,allow_nan=False)+'\n')
            if n==first:
                need(not torch.equal(old,watch.detach()) and not torch.equal(eold,ema[e_idx]),'actual backbone or EMA update missing')
                print(json.dumps({k:v for k,v in {**row,'actual_first_update':True,'from_step':first,'optimizer_slots':len(o.state),'from_sha':h}.items() if k not in ('rows','flips')},allow_nan=False),flush=True)
                del old,eold
            if len(series)==32:
                need(exposure>0,'no real warp exposure in first 32 steps')
                print(json.dumps({k:v for k,v in {**row,'first32':True,'median_s_per_step':statistics.median(series[1:])}.items() if k not in ('rows','flips')},allow_nan=False),flush=True)
            need(res<=CAP,'allocated training exceeded 7.6 GiB reserved target; previous checkpoint retained')
        f.flush();os.fsync(f.fileno())
    rec=save_epoch(torch,fit,m,o,ema,arm,last)
    rec2=dict(arm=arm,step=last,first=first,readback=rec,wall_s=time.monotonic()-start,
              median_s=statistics.median(series[-128:]),reserved_bytes=torch.cuda.max_memory_reserved(),
              allocated_bytes=torch.cuda.max_memory_allocated(),warp_images=exposure)
    try:out(armroot/f'epoch-{last}.json',rec2)
    except Exception as e:print('optional report failed, verified checkpoint retained',repr(e),flush=True)
    print(json.dumps(rec2,allow_nan=False),flush=True)
    return 75 if paused() else 0
MAN='eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa'
TRAIN_MAN='096e357be43225c1edbc58f7c416571bcbf6f1308baa623392261af446b602e9'
def h600_axis():
    def names(q,dg,n):
        p=ROOT/'.e02-split'/q;need(R.sha(p)==dg,'image-only axis identity changed')
        a=[v.strip().replace(chr(92),'/') for v in p.read_text(encoding='utf-8-sig').splitlines() if v.strip()]
        b=[Path(v).name for v in a]
        need(len(b)==len({Path(v).stem for v in b})==n and all('/datasets/Train2000/visible/' in v for v in a),'bad image-only manifest')
        return b
    t=names('multimodal_train_70.txt',TRAIN_MAN,1400);h=names('multimodal_val_30.txt',MAN,600)
    need(not ({Path(v).stem for v in t}&{Path(v).stem for v in h}),'train/H600 overlap')
    return h

def prepare_bundle(z,device):
    from torchvision import transforms
    cfg=C.fit_source().cfg_variant('X',device)
    m=cfg.model;m.load_state_dict(z['ema']['module'],strict=True);m.eval().to(device)
    post=cfg.postprocessor.eval().to(device)
    need(post.use_focal_loss and post.num_top_queries==300 and post.num_classes==12 and not post.remap_mscoco_category,'frozen native export')
    xfm=transforms.Compose([transforms.Resize((1024,1024),interpolation=transforms.InterpolationMode.BILINEAR),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    return m,post,xfm

def native_probe(bundle,file,device):
    from PIL import Image
    with Image.open(file) as im:
        need(im.width*9==im.height*16,'unexpected image aspect')
        x=M.native_rows(bundle,im.convert('RGB'),device,('id','hflip'))
    need(set(x)=={'id','hflip'} and all(len(v)<=300 for v in x.values()) and all(all(len(b)==6 and all(math.isfinite(q) for q in b) and int(b[0])==b[0] and 0<=b[0]<12 and min(b[3:5])>0 and 0<=b[5]<=1 for b in v) for v in x.values()),'illegal native row')
    return x

def export(arm):
    need(arm in ARMS,'only authorized arms')
    if paused():return 75
    torch=init('cuda',arm)
    from PIL import Image
    from torchvision import transforms
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    manifest=h600_axis(); stems=[Path(n).stem for n in manifest]
    names=dict(zip(stems,manifest))
    ck,digest=valid_rd(arm,8400)
    z,_=C.load_verified(torch,ck,digest,8400)
    bundle=prepare_bundle(z,'cuda')
    del z
    fs_gate(ART/arm);e=ART/arm/'h600';e.mkdir(exist_ok=True);d=e/'chunks';d.mkdir(exist_ok=True);t=time.monotonic()
    def packet(p,obj):
        payload=json.dumps(obj,separators=(',',':'),allow_nan=False).encode()
        fd,tmp=tempfile.mkstemp(dir=p.parent,prefix='.'+p.name+'.')
        try:
            with os.fdopen(fd,'wb') as h:h.write(gzip.compress(payload,compresslevel=3,mtime=0));h.flush();os.fsync(h.fileno())
            need(not os.path.lexists(p),'refuse to replace published gzip packet');os.rename(tmp,p);sync(p.parent)
        finally:Path(tmp).unlink(missing_ok=True)
    rows={}
    for offset in range(0,600,32):
        if paused():return 75
        chunk=stems[offset:offset+32];f=d/f'{offset:03d}.json.gz'
        if f.exists():
            with gzip.open(f,'rt') as h:a=json.load(h)
            need(a['endpoint']==digest and list(a['rows'])==chunk,'stale partial export')
            rows.update(a['rows']);continue
        part={}
        for s in chunk:
            x=native_probe(bundle,ROOT/'datasets/Train2000/visible'/names[s],'cuda')
            part[s]=x
        packet(f,dict(endpoint=digest,rows=part));rows.update(part)
        print(f'{arm} exported {len(rows)}/600',flush=True)
    need(list(rows)==stems,'frozen H600 scope incomplete')
    p=e/'native.json.gz'
    if not p.exists():packet(p,rows)
    with gzip.open(p,'rt') as h:need(json.load(h)==rows,'independent gzip load mismatch')
    rec=dict(outcome='W_SPATIAL_H600_COMPLETE',arm=arm,endpoint_sha256=digest,steps=8400,images=600,train_overlap=0,views=['id','hflip'],manifest_sha256=MAN,labels_read=False,trained_gt_transform_in_export=False,raw_sha256=R.sha(p),contract=COMMIT,wall_s=time.monotonic()-t,allocated_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved())
    if not (e/'native.receipt.json').exists():out(e/'native.receipt.json',rec)
    end=ART/arm/'complete.json'
    if end.exists():
        old=rd(end);need(all(old[k]==rec[k] for k in ('outcome','arm','endpoint_sha256','steps','images','manifest_sha256','raw_sha256','contract')),'export prior endpoint identity')
    else:out(end,rec)
    return 0
if __name__=='__main__':
    command,*args=sys.argv[1:]
    if command=='train':sys.exit(train(args[0],int(args[1]),int(args[2])))
    if command=='export':sys.exit(export(args[0]))
    if command=='readback':readback(Path(args[0]),args[1],int(args[2]))
    if command=='preflight':
        torch=init('cpu')
        z,_=C.load_verified(torch,R.INIT,INIT,7000)
        f=C.fit_source();d=f.data();rows,flips=A.sampler(d,7000)
        need(z['sampler']==A.sampler(None,7000) and len(d)==1400 and len(z['optimizer']['state'])==543,'real E10 native import drift')
        need(all(len(y)>0 for _,y in d),'training roster includes empty labels; handle stock no-target path before CUDA')
        q=R.sha(R0/'source'/'continuation.py')
        print(json.dumps(dict(outcome='REAL_E10_AND_ORIGINAL_FIRST_PAIR_LOADED_CPU',slots=len(z['optimizer']['state']),steps=7000,first_targets=[len(t) for _,t in rows],native_library_sha=q),allow_nan=False),flush=True)
