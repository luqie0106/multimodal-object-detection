"""CMGA-R (9423ebc §4) on F_A, A700 training and B700 terminal export."""
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

ROOT=Path.cwd().resolve()
JOB=Path(__file__).resolve().parents[1]
HIST=ROOT/'runs/research/r26-a-cfmrc-20261216'
BASE=ROOT/'runs/research/c3r-20261214a'
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(HIST))
import cf
from ecdet_adapter import native_to_rows

sys.path.insert(0,str(SRC))
from cmga import FrozenECDet
from contract import donors
CAP=5.5*2**30
BASE_SHA='4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'

ASHA='69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665'
BSHA='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
SEED=20261216
ARM=sys.argv[1]
assert ARM in ('I','R','C')
D=JOB/ARM

def atomic(name,obj):
    tmp=D/(name+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2,allow_nan=False)+'\n')
    tmp.replace(D/name)

def asset_integrity():
    idents={BASE/'A.json':ASHA,BASE/'split.json':'d17a87e550f0bef689b9fba5b6e3b46882f6c820addfdc6b75f66f314036f2d3',
            BASE/'fa/final.pth':BASE_SHA,
            HIST/'cf.py':'40b1becce587339d5afe39143e3f5595e017363835ac60a9c8c7bf8b5e6b6939',
            HIST/'prepare.py':'d1af1d190cf0e5f89db110b195818b97297411bd0c416f88c906ab806b945371'}
    for p,h in idents.items(): assert cf.sha(p)==h,p
    meta=cf.read(BASE/'split.json')
    gs_path=ROOT/'runs/val/mmd-r4a-scene-reviewed.json'
    assert cf.sha(gs_path)==meta['source'] and meta['ann_hash']['B']==BSHA
    assert meta['ann_hash']['A']==ASHA
    g=cf.read(gs_path)['scene_groups']
    a=cf.read(BASE/'A.json')
    a_ids={t['id'] for t in a['images']}
    a_stems={Path(i['file_name']).stem for i in a['images']}
    assert len({g[x] for x in a_stems})==318 and len(a_ids)==len(a_stems)==700
    assert cf.verify_raw_loss_guard(cf.EC,cf.EC.parent/'prepare_source_receipt.json')['criterion_sha256']==cf.read(BASE/'fa/run_receipt.json')['identity']['raw_loss_guard_criterion_sha256']
    atomic('identity.json',dict(checkpoints=[BASE_SHA],A_sha=ASHA,B_expected_sha=BSHA,A_scenes=318,
                               import_paths={str(p):h for p,h in idents.items()}))
    return a_ids,a_stems,g

def paired_identity(net):
    # Only the new residual requires a check; native paired loader already verified.
    loader=cf.cfg('A',False)
    with torch.no_grad():
        s=next(iter(loader))[0].to('cuda')
        for amp in (False,True):
            with torch.autocast('cuda',enabled=amp,dtype=torch.bfloat16):
                ref=net.base(s[:,:3].contiguous())
                mod=net(s)
            for k in ('pred_logits','pred_boxes'):
                assert torch.equal(ref[k],mod[k]),(amp,k)
    atomic('identity-entry.json',dict(A_images=len(s),FP32=True,BF16=True))

def contrast_bins(folder,ann):
    # Shared RGB↔IR manifest. No scene IDs or annotations used in image statistic.
    from PIL import Image,ImageStat
    def metric(im):
        with Image.open(folder/im['file_name']) as ir:
            lum=ir.convert('L').resize((64,64),Image.Resampling.BOX)
            return ImageStat.Stat(lum).stddev[0]
    return {Path(i['file_name']).stem:metric(i) for i in ann['images']}

def donor_map(val,scenes,b,idx):
    # StackIR has no pixel validity mask: all decoded inputs are in one observed
    # availability stratum. Do not substitute radiometric zeros for missingness.
    from statistics import median
    folder=Path(val.dataset.ir_folder)
    cut=median(contrast_bins(folder,cf.read(BASE/'A.json')).values())
    cs=contrast_bins(folder,b)
    bins={k:(scenes[k], (w,h), 'present', int(cs[k]>=cut)) for k,w,h in idx.values()}
    m=donors(bins)
    assert len(m)==700 and all(scenes[k]!=scenes[v] for k,v in m.items())
    atomic('donors.json',dict(contrast_cut_A=cut,bins=bins,matches=m))
    return m

def lr(n):
    if n<=100:return 2e-4*n/100
    return 2e-6+0.5*(2e-4-2e-6)*(1+math.cos(math.pi*(n-100)/600))

def prep_run():
    D.mkdir(exist_ok=False)
    start=time.monotonic()
    a_ids,a_stems,scenes=asset_integrity()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    # Reuse CF-MRC's measured host-sync mode before first CUDA context.
    lib=cf.ctypes.CDLL('libcuda.so.1')
    assert lib.cuInit(0)==0
    lib.cuDevicePrimaryCtxSetFlags_v2(0,4)
    assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name(0)
    assert torch.cuda.is_bf16_supported()
    torch.cuda.set_per_process_memory_fraction(CAP/torch.cuda.get_device_properties(0).total_memory)
    cfg=cf.YAMLConfig(str(BASE/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml'),device='cuda',resume=None,tuning=None)
    p=cfg.model
    ck=torch.load(BASE/'fa/final.pth',map_location='cpu',weights_only=False,mmap=True)
    assert ck['ema']['updates']==17500 and ck['last_epoch']==49
    p.load_state_dict(ck['ema']['module'],strict=True);del ck
    cf.seed(SEED)
    black=-torch.tensor(cf.IMAGENET_MEAN)/torch.tensor(cf.IMAGENET_STD)
    net=FrozenECDet(p,ARM,black).to('cuda').eval()
    adapter=net.adapter
    assert {id(v) for v in net.parameters() if v.requires_grad}=={id(v) for v in adapter.parameters()}
    dev=torch.device('cuda')
    def frozen_hash():
        return dict(base=cf.state(net.base.state_dict().items()),stem=cf.state(net.stem.state_dict().items()))
    old=frozen_hash()
    initial=cf.state(adapter.state_dict().items())
    atomic('init.json',dict(initial_sha=initial))
    if ARM=='I': paired_identity(net)
    else: assert initial==cf.read(JOB/'I/init.json')['initial_sha']
    criterion=cfg.criterion.to(dev).train()
    loader=cf.cfg('A',True)
    assert loader.num_workers==0 and len(loader)==350 and loader.batch_size==2 and loader.drop_last
    assert set(loader.dataset.ids)==a_ids
    cf.seed(SEED)
    net.train()
    # Keep native DN/aux criterion path, while frozen BN/dropout stay on their validated CF-MRC modes.
    assert net.base.decoder.training and net.base.decoder.num_denoising>0
    opt=torch.optim.AdamW(adapter.parameters(),lr=lr(1),weight_decay=1e-4)
    ema=cf.ModelEMA(adapter,decay=.999,warmups=200)
    stream=hashlib.sha256(); n=0
    cpu0=cf.cpu(); t0=time.monotonic();times=[]
    for e in range(2):
        loader.set_epoch(e)
        for i,(s,ts) in enumerate(loader):
            tstep=time.monotonic()
            assert s.shape==(2,6,1024,1024) and len(ts)==2
            stream.update(s.reshape(-1)[::2048].contiguous().numpy().tobytes())
            for t in ts:
                for k,v in sorted(t.items()):
                    if isinstance(v,torch.Tensor):
                        stream.update(k.encode());stream.update(str(v.shape).encode())
                        stream.update(v.detach().cpu().contiguous().numpy().tobytes())
            x=s.to(dev); ts=[{k:v.to(dev) for k,v in y.items()} for y in ts]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=net(x,targets=ts)
            assert out['pred_boxes'].isfinite().all()
            with torch.autocast('cuda',enabled=False):
                losses=criterion(out,ts,epoch=e,step=i,global_step=n,epoch_step=350)
                loss=sum(losses.values())
            assert loss.dtype==torch.float32 and loss.isfinite().item()
            loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(adapter.parameters(),.1,error_if_nonfinite=True)
            g=None
            if n in (0,1,4,19):
                assert all(p.grad is None for sub in (net.base,net.stem) for p in sub.parameters())
                g={k:float(v.grad.norm()) for k,v in adapter.named_parameters()}
                if n==0:
                    assert g['out.weight']>0 and all(v==0 for k,v in g.items() if k!='out.weight')
                if n==4:
                    assert g['v.weight']>0 and g['out.weight']>0 and math.isfinite(g['k.weight']+g['q.weight'])
            opt.step();ema.update(adapter)
            n+=1
            used_lr=opt.param_groups[0]['lr']
            opt.param_groups[0]['lr']=lr(min(n+1,700))
            assert ema.updates==n and torch.cuda.max_memory_reserved()<=CAP
            t1=time.monotonic();times.append(t1-tstep)
            with (D/'updates.jsonl').open('a') as h:
                h.write(json.dumps(dict(n=n,epoch=e,loss=float(loss),grad=float(gn),lr=used_lr,
                    reserved=torch.cuda.max_memory_reserved(),layer_grad=g),allow_nan=False)+'\n')
            if n==20:
                early=(t1-t0)/20
                cost=cf.cpu()-cpu0
                gpu_elapsed=t1-float(os.environ['CMGA_GPU_BEGIN'])
                steps_left=(3-'IRC'.index(ARM))*700-20
                export_left={'I':3500,'R':1400,'C':700}[ARM]
                gpu_est=gpu_elapsed+1.2*(steps_left*early+export_left*.104+25)
                cpu_est=cf.cpu()+1.2*(steps_left*cost/20+export_left*.06+225)
                atomic('admission20.json',dict(step20=n,step_seconds=early,step_cpu=cost/20,
                    proj_gpu_seconds=gpu_est,proj_cpu_seconds=cpu_est,reserved=torch.cuda.max_memory_reserved(),
                    passed=gpu_est<=2520 and cpu_est<=3900))
                assert gpu_est<=2520 and cpu_est<=3900,'budget extrapolation'
        print(ARM,'EPOCH',e+1,'UPDATES',n,flush=True)
    assert n==700 and ema.updates==n
    parental=frozen_hash()
    assert old==parental
    ah=stream.hexdigest()
    if ARM!='I': assert ah==cf.read(JOB/'I/train.json')['input_label_digest'],'arms received different examples/aug'
    ck=D/'final-ema.pth'
    tmp=ck.with_suffix('.tmp')
    torch.save(dict(source=os.environ['CMGA_SOURCE'],protocol='9423ebcf20ff2d55f6b2872e93fca25d6a9c9001',
                    arm=ARM,base=BASE_SHA,ema=ema.state_dict()),tmp)
    tmp.replace(ck)
    adapter.load_state_dict(ema.module.state_dict(),strict=True)
    atomic('train.json',dict(arm=ARM,updates=n,ema=ema.updates,frozen_hash=parental,sha=cf.sha(ck),
        input_label_digest=ah,wall_sec=time.monotonic()-start,cpu_sec=cf.cpu(),reserved=torch.cuda.max_memory_reserved(),
        seed=SEED,step_average=sum(times)/len(times)))
    assert cf.sha(BASE/'B.json')==BSHA
    b=cf.read(BASE/'B.json')
    idx={k['id']:(Path(k['file_name']).stem,k['width'],k['height']) for k in b['images']}
    bn={x[0] for x in idx.values()}
    assert len(bn)==700 and not a_stems&bn and not {scenes[x] for x in bn}&{scenes[x] for x in a_stems}
    post=cfg.postprocessor.eval().to(dev)
    net.eval();adapter.eval()
    val=cf.cfg('B',False)
    streams=[ARM]
    if ARM=='I':
        match=donor_map(val,scenes,b,idx)
        pos={idx[i][0]:p for p,i in enumerate(val.dataset.ids)}
        assert set(pos)==bn
        streams+=['shiftQ','donor']
    for si,label in enumerate(streams):
        stream={};es=time.monotonic();ec=cf.cpu()
        with torch.no_grad():
            for j,(s,y) in enumerate(val):
                k,w,h=idx[int(y[0]['image_id'].item())]
                assert k not in stream and s.shape==(1,6,1024,1024)
                sz=torch.tensor([[w,h]],device=dev,dtype=torch.float32);s=s.to(dev)
                donor=None
                if label=='donor':
                    row,st=val.dataset[pos[match[k]]]
                    assert idx[int(st['image_id'].item())][0]==match[k]
                    donor=row[None,3:].contiguous().to(dev)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    ret=net(s,donor_ir=donor,shift_query=(label=='shiftQ'))
                out={a:ret[a].float() for a in ('pred_logits','pred_boxes')}
                assert all(x.isfinite().all() for x in out.values())
                stream[k]=[v for v in native_to_rows(post(out,sz)[0],w,h) if v[5]>=.001]
                if j==31:
                    sec=(time.monotonic()-es)/32;co=(cf.cpu()-ec)/32
                    later=2-'IRC'.index(ARM)
                    nleft=(len(streams)-si+later)*700-32
                    gpu_est=time.monotonic()-float(os.environ['CMGA_GPU_BEGIN'])+1.2*(nleft*sec+later*700*sum(times)/len(times)+10)
                    cpu_est=cf.cpu()+1.2*(nleft*co+later*700*cost/20+190)
                    atomic(label+'-export32.json',dict(images=32,sec_per_image=sec,cpu_per_image=co,gpu_est=gpu_est,
                                                 cpu_est=cpu_est,passed=gpu_est<=2520 and cpu_est<=3900))
                    assert gpu_est<=2520 and cpu_est<=3900,'export projection'
                assert torch.cuda.max_memory_reserved()<=CAP
        assert set(stream)==bn
        name=label+'-native.json.gz'
        with gzip.open(D/'native.tmp','wt',compresslevel=1) as f:json.dump(stream,f,allow_nan=False,separators=(',',':'))
        (D/'native.tmp').replace(D/name)
        atomic(label+'-complete.json',dict(sha=cf.sha(D/name),images=len(stream),rows=sum(map(len,stream.values())),
                                    checkpoint_sha=cf.sha(ck),reserved=torch.cuda.max_memory_reserved(),exit_code=0))
        print(label,'EXPORT COMPLETE',len(stream),flush=True)

if __name__=='__main__': prep_run()
