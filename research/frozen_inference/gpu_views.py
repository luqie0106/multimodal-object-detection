"""Bounded H600 frozen C3 integer shift or RGB Final60 sparse crop inference. Never Test1000."""
import argparse,fcntl,gzip,hashlib,json,os,signal,sys,time
from pathlib import Path
import numpy as np
import frozen_export as X

ROOT=Path('/home/luqie/projects/mmd')
RUN=ROOT/'runs/ops/rpsb-train-20261208/rgb-60'
RGB_SHA='20c9039fcb23301f96a09cf732021dc6320163c7b8f7eaf26fae11874b4077e1'

def write(p,v):p.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
def bankwrite(p,v):p.write_bytes(gzip.compress(json.dumps(v,allow_nan=False).encode(),mtime=0))

def model(kind,torch):
    X.unused_import_shims()
    source=ROOT/X.DEFAULTS['C3']['source'];config=ROOT/X.DEFAULTS['C3']['config']
    sys.path.insert(0,str(source))
    from engine.core import YAMLConfig
    cfg=YAMLConfig(str(config),DINOv3STAs={'weights_path':None});cfg.tuning=cfg.resume=None
    ops=cfg.yaml_cfg['val_dataloader']['dataset']['transforms']['ops']
    assert [o['type'] for o in ops]==['Resize','ConvertPILImage','Normalize'] and ops[0]['size']==[1024,1024]
    checkpoint=ROOT/X.DEFAULTS['C3']['checkpoint'] if kind=='B' else RUN/'final-ema.pth'
    expected=X.K.CHECKPOINT_SHA256['C3'] if kind=='B' else RGB_SHA
    if X.sha(checkpoint)!=expected:raise ValueError('checkpoint differs')
    if kind=='B':
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert ck['last_epoch']==99 and ck['ema']['updates']==8790
        m=cfg.model.cpu().eval();m.load_state_dict(ck['ema']['module'],strict=True);m=m.cuda()
    else:
        import research.rpsb_train as T
        complete=json.loads((RUN/'complete.json').read_text())
        assert complete['exit_code']==0 and complete['epochs']==60 and complete['arm']=='rgb' and complete['final_ema_sha256']==RGB_SHA
        m,ck=T.load_ema_model(torch,ROOT,cfg,'rgb',torch.device('cuda'),checkpoint)
        assert ck['ema']['updates']==42000
    post=cfg.postprocessor.cuda()
    assert post.num_classes==12 and post.num_top_queries==300 and not post.deploy_mode and post.use_focal_loss
    return m,post,ops[2]['mean'],ops[2]['std'],dict(checkpoint=str(checkpoint),checkpoint_sha256=expected,config=str(config),config_sha256=X.sha(config),source=str(source))

def shift_tensor(x,dx,dy,torch):
    # Normalized zero is exactly the per-channel mean. Copy integer pixels; no resampling/wrap.
    y=torch.zeros_like(x)
    y[:,:,dy:,dx:]=x[:,:,:x.shape[-2]-dy,:x.shape[-1]-dx]
    return y

def mapped(post,w,h,dx=0,dy=0,crop=None,boundary=False):
    # post boxes are intentionally UNCLIPPED. Invert before clipping and map x/y separately.
    rows=[];rejected=0
    for box,c,score in zip(post['boxes'],post['labels'],post['scores']):
        z=np.array(box,dtype=float)
        if boundary:
            zz=z/np.array([w,h,w,h])*1024
            if zz[0]<=dx+1 or zz[1]<=dy+1 or zz[2]>=1023 or zz[3]>=1023:
                rejected+=1;continue
        z-=np.array([dx*w/1024,dy*h/1024,dx*w/1024,dy*h/1024])
        if crop is not None:
            left,top,right,bottom,ow,oh=crop
            z+=np.array([left,top,left,top]);z/=np.array([ow,oh,ow,oh])
        else:z/=np.array([w,h,w,h])
        z=np.clip(z,0,1);x1,y1,x2,y2=map(float,z)
        if x2>x1 and y2>y1:rows.append([int(c),(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1,float(score)])
    return rows,rejected

def main(a):
    os.chdir(ROOT);sys.path.insert(0,str(ROOT))
    fd=os.open(ROOT/X.LOCK,os.O_CREAT|os.O_RDWR,0o600);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    a.out.mkdir(parents=True,exist_ok=False)
    budget=600 if a.task=='B' else 300
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError(f'{a.task} GPU wall budget {budget}s')));signal.alarm(budget)
    start=time.monotonic();cpu=time.process_time()
    import torch
    from PIL import Image
    from torchvision.transforms import functional as F
    import r15_score as P
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    items=X.images(ROOT,'h600',None);m,post,mean,std,identity=model(a.task,torch)
    torch.cuda.reset_peak_memory_stats();forward=0;forward_s=0.;reject=0
    def infer(im,dx=0,dy=0):
        nonlocal forward,forward_s
        x=F.to_tensor(F.resize(im.convert('RGB'),[1024,1024]))[None].cuda()
        if a.task=='B':x=shift_tensor(F.normalize(x,mean,std),dx,dy,torch)
        torch.cuda.synchronize();t=time.monotonic()
        raw=m(x) if a.task=='B' else m(x,None,None)
        X.raw_ok(raw,torch);res=post(raw,torch.tensor([im.size],device='cuda'))[0]
        torch.cuda.synchronize();forward_s+=time.monotonic()-t;forward+=1
        return {k:v.cpu().tolist() for k,v in res.items()}
    # B: exactly eight real zero-shift admissions; C: four Final60 full-image parity admissions.
    n=8 if a.task=='B' else 4;zero={}
    with torch.inference_mode():
        for s,p,w,h in items[:n]:
            with Image.open(p) as im:zero[s]=mapped(infer(im),w,h)[0]
        refpath=ROOT/'runs/ops/r38-c3/endpoint/candidates.json.gz' if a.task=='B' else ROOT/'runs/ops/rpsb-train-20261208/post-rgb/current/export/real/candidates.json.gz'
        parity=X.parity('C3',zero,P.read(refpath));write(a.out/'admission.json',dict(parity=parity,real_images=n,peak_mib=torch.cuda.max_memory_allocated()/2**20))
        if not parity['passed']:raise ValueError('zero/full-image parity failed')
        if torch.cuda.max_memory_reserved()>7*2**30:raise RuntimeError('insufficient VRAM headroom')
        values={}
        if a.task=='B':
            # An anisotropic original-image mapping verifies inverse-before-clip numerically.
            test=dict(boxes=[[104.,204.,304.,404.]],labels=[0],scores=[.9])
            row=mapped(test,2048,1024,4,4)[0][0]
            assert np.allclose(row[1:5],[196/2048,300/1024,200/2048,200/1024])
            x=torch.arange(16,device='cuda').reshape(1,1,4,4).float()
            assert torch.equal(shift_tensor(x,0,0,torch),x)
            assert torch.equal(shift_tensor(x,1,1,torch)[:,:,1:,1:],x[:,:,:-1,:-1])
            for i,(s,p,w,h) in enumerate(items):
                with Image.open(p) as im:values[s],nrej=mapped(infer(im,4,4),w,h,4,4,boundary=True)
                reject+=nrej
                if (i+1)%100==0:write(a.out/'progress.json',dict(images=i+1,seconds=time.monotonic()-start))
        else:
            route=json.loads(a.route.read_text());lookup={s:(p,w,h) for s,p,w,h in items}
            assert len(route)<=116
            for r in route:
                p,w,h=lookup[r['stem']];left,top,right,bottom=r['crop']
                with Image.open(p) as im:im=im.crop((left,top,right,bottom));res=infer(im)
                vals,nrej=mapped(res,right-left,bottom-top,crop=(left,top,right,bottom,w,h),boundary=True)
                values[r['id']]=vals;reject+=nrej
    bankwrite(a.out/'candidates.json.gz',values)
    report=dict(task=a.task,split='H600',identity=identity,images=len(values),forwards=forward,local_forwards=len(values) if a.task=='C' else 0,parity_forwards=n,gpu_forward_s=forward_s,wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_cuda_reserved_mib=torch.cuda.max_memory_reserved()/2**20,boundary_rows_rejected=reject,labels_read=False,test_reads=0,exit_code=0,candidate_sha256=X.sha(a.out/'candidates.json.gz'))
    write(a.out/'report.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['B','C'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--route',type=Path);main(p.parse_args())
