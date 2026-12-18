"""Frozen native-compete scene OOF execution or non-fitting CPU dry delivery."""
from collections import Counter
from pathlib import Path
import fcntl,json,os,random,sys,time
import numpy as np
import torch
import bind_inputs as B
from native_compete import PreserveSet, objective, select, assist
from setfusion import feature_arm

ARMS=('REAL','GEOM','PERM')
DOSE=(2,4);SEED=20261218
GPU=1080.;CPU=1800.;WALL=1680.;MAX_RESERVED=4<<30

def approved(out,cuda):
    a=B.read(out/'owner-approved.json')
    assert a['owner_approval_message'].startswith('Sentinel_') and a['scope']=='DER-native-compete:B700-only'
    assert a['manifest_sha256']==B.sha(Path(__file__).resolve().parent/'SHA256SUMS')
    assert a['controls']==list(ARMS) and a['dose']==list(DOSE)
    assert a['limits']==dict(gpu_s=GPU,cpu_s=CPU,wall_s=WALL,ram=6<<30,reserved=MAX_RESERVED,swap=0)
    if cuda:
        assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
        fd=int(os.environ['MMD_GPU_LOCK_FD'])
        assert os.path.samestat(os.fstat(fd),(B.ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock').stat())
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=float(os.environ['DER_DEADLINE']); assert 0<deadline-time.monotonic()<=GPU
        assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name(0)
        torch.cuda.set_per_process_memory_fraction(MAX_RESERVED/torch.cuda.get_device_properties(0).total_memory)
        return deadline

def bind_truth(names):
    p=B.ROOT/next(iter(B.PINS));B.check(next(iter(B.PINS.values())),p)
    doc=B.read(p)
    meta={im['id']:im for im in doc['images']}
    by={Path(x['file_name']).stem:[] for x in meta.values()}
    for a in doc['annotations']:
        m=meta[a['image_id']]
        x,y,w,h=a['bbox'];W,H=m['width'],m['height']
        by[Path(m['file_name']).stem].append([a['category_id'],(x+w/2)/W,(y+h/2)/H,w/W,h/H])
    assert set(names)<=by.keys()
    return tuple(np.asarray(by[k],dtype=np.float64).reshape(-1,5) for k in names)

def args(d,idx,arm,device):
    a=d['rows'][idx]; feature=d['features'][idx];v=d['valid'][idx];seen=d['seen'][idx]
    if arm=='PERM':
        feature=np.take_along_axis(feature,d['perm'][idx][...,None],axis=1)
    elif arm=='GEOM':feature=np.zeros_like(feature)
    if arm not in ARMS: raise ValueError(arm)
    sb=np.broadcast_to(np.repeat(np.arange(3),100),a.shape[:2]).copy()
    def to(v,t=None):return torch.as_tensor(v,dtype=t,device=device)
    return [to(a[...,1:5],torch.float64),to(a[...,5],torch.float32),to(a[...,0],torch.long),to(sb,torch.long),
            to(feature,torch.float32),to(v,torch.bool),to(seen,torch.bool)]

def targets(truth,idx,dev):
    return [(torch.as_tensor(truth[i][:,1:],dtype=torch.float32,device=dev),
             torch.as_tensor(truth[i][:,0],dtype=torch.long,device=dev)) for i in idx]

def read_bank(out,n):
    check=B.read(out/'bind.json')
    assert check['images']==n and check['support_images']>0
    assert check['learned_D_seed_contract']=='NRF-native-row-query'
    B.check(check['bank_sha'],out/'fit_bank.npz')
    B.check(check['reference_sha'],out/'reference.json')
    assert check['fold_images']==[139,137,136,136,152]
    with np.load(out/'fit_bank.npz',allow_pickle=False) as z:
        d={k:z[k] for k in z.files}
    shapes={'rows':(n,300,6),'features':(n,300,256),'valid':(n,300),'seen':(n,300),'lineage':(n,300,2),'perm':(n,300),'fold':(n,)}
    assert {k:d[k].shape for k in shapes}==shapes and d['rows'].dtype==np.float64
    assert not np.any(d['seen']&~d['valid'])
    assert ((d['lineage'][...,0]>=0)==d['valid']).all()
    ref=B.read(out/'reference.json')
    assert list(ref)==d['stems'].tolist() and all(len(v)<=100 for v in ref.values())
    return d,ref

def to_detection(net,d,i,arm,ref,device):
    with torch.inference_mode():
        name=str(d['stems'][i])
        raw=torch.as_tensor(ref[name],dtype=torch.float64,device=device).reshape(-1,6)
        if not d['seen'][i].reshape(3,100).any(1).all():
            return raw.cpu().tolist(),raw.cpu().tolist(),dict(no_common_support=True,kind=[],seed=[],guarded_added=[0,0],
                guarded_displaced=0,guarded_duplicates=0,passthrough=True)
        params=args(d,[i],arm,device)
        with torch.autocast('cuda',enabled=device=='cuda',dtype=torch.bfloat16):
            pred=net(*params)
        proposal=select(pred,0)
        safe=assist(raw,proposal,enabled=True,protect=92)
        identity=assist(raw,proposal,enabled=False,protect=92)
        assert torch.equal(identity['rows'],raw)
        assert torch.equal(safe['rows'][:min(92,len(raw))],raw[:min(92,len(raw))])
        rows,kind,seed=proposal['rows'],proposal['kind'],proposal['seed']
        for z in (rows,safe['rows']):
            assert len(z)<=100 and z.dtype==torch.float64 and torch.isfinite(z).all()
        assert torch.equal(rows[kind==0,1:5],params[0][0,seed[kind==0]])
        if bool((kind==1).any()):
            z=rows[kind==1,1:5]
            # Official normalized center/size contract. Geometry comes unchanged
            # from the frozen refined() which clamps the corners before conversion.
            assert bool(((z>=0)&(z<=1)).all()) and bool((z[:,2:]>0).all())
        audit=dict(no_common_support=False,kind=kind.cpu().tolist(),seed=seed.cpu().tolist(),
                   gate=proposal['audit'],guarded_added=safe['added'],guarded_displaced=safe['displaced'],
                   guarded_duplicates=safe['duplicates'],passthrough=safe['passthrough'])
        return rows.cpu().tolist(),safe['rows'].cpu().tolist(),audit

def dry(out):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    d,ref=read_bank(out,243); before=time.monotonic()
    ix=[0,1,2,3]
    labels=bind_truth(d['stems'])
    t_args=args(d,ix,'REAL','cpu')
    for arm in ('GEOM','PERM'):
        f=args(d,ix,arm,'cpu')[4]
        assert torch.equal(f,feature_arm(t_args[4],t_args[1],t_args[2],t_args[3],t_args[5],t_args[6],arm))
    # Real domains, no optimizer step and no AP; this is only one constrained
    # interface check (one batch and one protected inference).
    torch.manual_seed(SEED)
    net=PreserveSet().eval()
    with torch.no_grad():
        o=net(*t_args);y=objective(o,targets(labels,ix,'cpu'))
        assert torch.isfinite(y['loss'])
        _,_,audit=to_detection(net,d,ix[0],'REAL',ref,'cpu')
    B.freeze_write(out/'cpu_dry_receipt.json',dict(images=243,checked_forward_images=4,optimizer_updates=0,
         ap_scoring_calls=0,raw_Float64_preserved=True,details=dict(gt_matched=y['matches'],known_links=y['known_links']),
         selector=audit,seconds=time.monotonic()-before,gpu=0))

def held(n,fold):
    tr=np.flatnonzero(n['fold']!=fold)
    ev=np.flatnonzero(n['fold']==fold)
    return tr,ev

def train(out):
    allowed=approved(out,True)
    d,ref=read_bank(out,700);witness=B.read(out/'bind.json')
    pre=B.read(out/'ref-before-gpu.json')
    assert pre['reference_sha']==witness['reference_sha'] and abs(100*pre['metrics']['mAP50-95']-44.15393304671048)<1e-8
    if witness['support_images']!=700: raise ValueError('incomplete common image support; no substitute/cohort shortening')
    labels=bind_truth(d['stems'])
    declared=0;expected={};size=0
    for fold in range(5):
        tr,ev=held(d,fold)
        assert len(set(tr)&set(ev))==0
        expected[fold]=DOSE[0]*((len(tr)+DOSE[1]-1)//DOSE[1])
        size+=2*len(tr)
    assert sum(expected.values())*len(ARMS)==4206 and size*len(ARMS)==16800
    t=time.monotonic();folds=[]
    for arm in ARMS:
        output={}
        for fold in range(5):
            torch.manual_seed(SEED+fold)
            model=PreserveSet().cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
            tr,ev=held(d,fold);ni=0
            gradients=None
            for ep in range(DOSE[0]):
                order=tr.tolist();random.Random(SEED+ep+10*fold).shuffle(order)
                for start in range(0,len(order),DOSE[1]):
                    ix=order[start:start+4]
                    opt.zero_grad(set_to_none=True)
                    xx=args(d,ix,arm,'cuda')
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        pred=model(*xx)
                    l=objective(pred,targets(labels,ix,'cuda'))
                    if not bool(torch.isfinite(l['loss'])):raise FloatingPointError('nonfinite exact objective')
                    l['loss'].backward()
                    if declared==0:
                        active=[model.projections[i].weight for i in range(3)]+[model.klass.weight,model.delta.weight,model.link[-1].weight,model.raw_quality.weight,model.generated_quality.weight]
                        gradients=[float(p.grad.norm()) for p in active]
                        if not all(np.isfinite(g) and g>0 for g in gradients): raise ValueError('true first REAL step has dead path')
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step();declared+=1;ni+=1
                    now=time.monotonic()
                    if declared==8:s8=now
                    if declared==24:s24=now
                    if declared==40:
                        # Admit on the slower of two consecutive measured
                        # REAL intervals. PERM rot is already cached on CPU.
                        pace=max((s24-s8)/16.,(now-s24)/16.)
                        need=1.2*(pace*(4206-declared)+.035*2100+12.)
                        B.freeze_write(out/'gpu-admission.json',dict(step=40,paid=True,step_seconds=pace,forecast_remaining_s=need,
                          remaining_s=allowed-now,reserved=int(torch.cuda.max_memory_reserved()),passed=need<allowed-now))
                        if need>=allowed-now:raise TimeoutError('first40 whole-run estimate exceeds hard GPU limit')
                    if now>=allowed-2 or torch.cuda.max_memory_reserved()>MAX_RESERVED:
                        raise TimeoutError('gpu/memory hard limit')
            assert ni==expected[fold]
            model.eval()
            for i in ev:
                if time.monotonic()>=allowed-2:raise TimeoutError('GPU limit during OOF delivery')
                assert str(d['stems'][i]) not in output
                z,y,w=to_detection(model,d,i,arm,ref,'cuda')
                output[str(d['stems'][i])]=dict(active=z,guarded=y,audit=w)
            assert all(d['fold'][i]==fold for i in ev)
            torch.save(model.cpu().state_dict(),out/f'{arm}-fold{fold}.pt')
            folds.append(dict(arm=arm,fold=fold,trained_frames=len(tr),held_frames=len(ev),updates=ni,real_first_gradients=gradients))
        assert set(output)==set(ref)
        B.freeze_write(out/(arm+'-oof.json'),{k:output[k] for k in ref})
        if sum(p.stat().st_size for p in out.iterdir() if p.is_file())>=1<<30:
            raise OSError('sealed disk budget exceeded')
    assert declared==4206
    B.freeze_write(out/'trained.json',dict(steps=declared,passes=size*len(ARMS),folds=folds,
           reserved=int(torch.cuda.max_memory_reserved()),gpu_stage_s=time.monotonic()-t))

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    p=Path(sys.argv[2]); assert p.is_dir()
    {'cpu-dry':dry,'train':train}[sys.argv[1]](p)
