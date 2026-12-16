"""Unexecuted J B700 export. No labels inside inference process."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys
import time
import numpy as np
import torch
from j_guide import ARMS, ImageGuides, read_guides

ROOT=Path.cwd().resolve()
JOB=Path(os.environ['J_JOB']).resolve()
QDIR=ROOT/'runs/research/native-q-20261216a/src'
QEXPORT='912bd985f7cbca28e575c3bb2b9782a99d76af9f6f50e97245b056dd6c507f5a'
PEAK=6<<30
T=time.monotonic


def inherited_export():
    p=QDIR/'export.py'
    if hashlib.sha256(p.read_bytes()).hexdigest()!=QEXPORT:
        raise ValueError('Q native exporter source differs from pinned archive')
    spec=importlib.util.spec_from_file_location('q_export_verified',p)
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    # Reuse the weight, source, precision, and native postprocess contract; not Q intervention.
    return old


class Frames(torch.utils.data.Dataset):
    def __init__(self,ds,frames,root):
        self.ds,self.frames,self.root=ds,frames,root
        ix={k:i for i,k in enumerate(ds.ids)}
        assert len(ix)==len(frames)==700 and set(ix)=={f['id'] for f in frames}
        self.indices=[ix[f['id']] for f in frames]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self,i):
        f=self.frames[i]
        rgb,t=self.ds.load_item(self.indices[i])
        guide=read_guides(self.root,f,rgb)
        self.ds._transforms.set_epoch(self.ds.epoch)
        x,t=self.ds._transforms(rgb,t)
        return x,t,guide


def passthrough(record):
    return record


class DecoderArms:
    def __init__(self,model,ops):
        self.model=model
        outer=model.decoder
        self.dec=outer.decoder
        self.ctx={}
        self.mode=None
        self.guide=None
        self.stats=None
        assert self.dec.eval_idx==3 and len(self.dec.layers)>=4
        assert not self.dec.training and outer.query_select_method=='default' and not outer.learn_query_content
        sel=outer._select_topk

        def index(mem,lgs,anchors,n):
            native=sel(mem,lgs,anchors,n)
            ids=lgs.max(-1).values.topk(n,dim=-1).indices
            assert n==300 and len(ids)==1
            if self.cert:
                assert torch.equal(mem[:,ids[0]],native[0]) and ids.unique().numel()==300
            self.ctx['grid']=ids
            return native
        outer._select_topk=index

        def capture(module,args,kwargs):
            if self.mode is None:
                assert len(args)==12 and args[1].shape==(1,300,256)
                assert all(kwargs.get(k) is None for k in ('attn_mask','dn_meta','memory_mask'))
                self.ctx['pre_decoder']=(args,kwargs)
        self.dec.register_forward_pre_hook(capture,with_kwargs=True)

        def wrap(core):
            def call(value,shapes,locations,weights,ns):
                if self.mode is None:
                    return core(value,shapes,locations,weights,ns)
                return self.guide.core(value,shapes,locations,weights,ns,self.mode,self.stats)
            return call

        for layer in self.dec.layers[:4]:
            attention=layer.cross_attn
            assert attention.method=='default' and tuple(attention.num_points_list)==(3,6,3)
            native=attention.ms_deformable_attn_core
            assert native.func is ops.deformable_attention_core_func_v2
            assert native.args==() and native.keywords=={'method':'default'}
            attention.ms_deformable_attn_core=wrap(native)

    def replay(self,mode):
        self.mode=mode
        args,kwargs=self.ctx['pre_decoder']
        bb,lg,_,_,mask,*tail=self.dec(*args,**kwargs)
        assert mask is None
        return {'pred_boxes':bb[-1],'pred_logits':lg[-1]}

    def frame(self,x,packed,i):
        self.ctx.clear()
        self.cert=i<=8
        self.mode=None
        orig=self.model(x)
        assert orig.get('pred_masks') is None
        self.guide=ImageGuides(packed,x.device)
        if self.cert:
            self.stats=None
            null=self.replay('F0')
            if not all(torch.equal(null[k],orig[k]) for k in null):
                raise RuntimeError('k=1 changed native decoder output')
        outputs=[orig]
        counters=[]
        for arm in ARMS[1:]:
            self.stats=[]
            outputs.append(self.replay(arm))
            assert len(self.stats)==4
            counters.append(torch.stack(self.stats))
        grid=self.ctx['grid'][0].cpu().numpy()
        self.stats=self.guide=self.mode=None
        self.ctx.clear()
        stats=torch.stack(counters).cpu().numpy()
        return outputs,grid,stats


def cpu_usage_s():
    row=next(x for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    path=Path('/sys/fs/cgroup')/row[3:].lstrip('/')/'cpu.stat'
    return int(dict(z.split() for z in path.read_text().splitlines())['usage_usec'])/1e6


def main():
    dln=float(os.environ['J_GPU_DEADLINE'])
    cpu_end=float(os.environ['J_CPU_END'])
    wall_end=float(os.environ['J_SERVICE_DEADLINE'])
    start=T()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    xq=inherited_export()
    for p,d in ((xq.UP/'engine/edgecrafter/decoder.py',xq.DEC),(xq.UP/'engine/edgecrafter/utils.py',xq.UTIL),
                (xq.FA/'src/quality.py',xq.READER),(xq.FA/'split.json',xq.SPLIT),
                (xq.FA/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml',xq.CFG)):
        assert xq.sha(p)==d,p.name
    proof=xq.read(JOB/'inputs.json')
    ck=xq.FA/'fa/final.pth'
    s=ck.stat()
    assert proof['weights_sha256']==xq.W
    assert [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]==proof['weights_stat']
    assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(PEAK/torch.cuda.get_device_properties(0).total_memory)
    import quality as native_builder
    from engine.edgecrafter import decoder as ops
    assert Path(ops.__file__).resolve()==(xq.UP/'engine/edgecrafter/decoder.py').resolve()
    cfg=native_builder.cfg()
    model=cfg.model
    post=cfg.postprocessor.eval().cuda()
    assert post.num_classes==12 and post.num_top_queries==300 and post.use_focal_loss and not post.remap_mscoco_category
    ch=torch.load(ck,map_location='cpu',weights_only=False)
    assert ch['last_epoch']==49 and ch['ema']['updates']==17500
    model.load_state_dict(ch['ema']['module'],strict=True)
    del ch
    guide=DecoderArms(model.requires_grad_(False).eval().cuda(),ops)
    meta=JOB/'B-images.json'
    assert xq.sha(meta)==proof['metadata_sha256']
    m=xq.read(meta)
    assert not m['annotations']
    f=m['images']
    dat=cfg.yaml_cfg['val_dataloader']['dataset']
    assert [t['type'] for t in dat['transforms']['ops']]==['Resize','ConvertPILImage','Normalize']
    assert tuple(dat['transforms']['ops'][0]['size'])==(1024,1024)
    visible=ROOT/'datasets/Train2000/visible'
    assert Path(dat['img_folder']).resolve()==visible.resolve()
    dat['ann_file']=str(meta)
    data=Frames(cfg.val_dataloader.dataset,f,visible.parent)
    loader=torch.utils.data.DataLoader(data,batch_size=None,num_workers=2,prefetch_factor=1,collate_fn=passthrough)
    raw=xq.read(xq.R19/'inputs/B.json')['rows']
    names=[];fmts=[]
    rows=np.zeros((700,6,300,6),dtype=np.float64)
    flat=np.full((700,6,300),-1,dtype=np.int16)
    lens=np.zeros((700,6),dtype=np.int16)
    query=np.zeros((700,6,300,16),dtype=np.float32)
    grids=np.zeros((700,300),dtype=np.int32)
    counts=np.zeros((700,5,4,7),dtype=np.float32)
    observed_native_max=0.
    t8=cpu8=None
    peak=0
    try:
        with torch.inference_mode():
            for i,(x,tt,packed) in enumerate(loader,1):
                y=f[i-1];st=Path(y['file_name']).stem
                w,h=y['width'],y['height']
                assert int(tt['image_id'].item())==y['id'] and tuple(tt['orig_size'].tolist())==(w,h)
                assert tuple(x.shape)==(3,1024,1024)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out,grid,stats=guide.frame(x[None].cuda(),packed,i)
                b=[xq.post_rows(o,post,w,h,native_builder.native_to_rows,i<=32) for o in out]
                orig=np.asarray(raw[st],dtype=np.float64).reshape(-1,6)
                assert orig.shape==b[0][0].shape and np.array_equal(orig[:,0],b[0][0][:,0])
                err=float(np.abs(orig-b[0][0]).max(initial=0))
                assert err<=2*np.finfo(np.float32).eps,('F0 native drift',i,err)
                assert np.isfinite(stats).all()
                observed_native_max=max(err,observed_native_max)
                for k,(r,ix,q) in enumerate(b):
                    n=len(r)
                    rows[i-1,k,:n],flat[i-1,k,:n],lens[i-1,k],query[i-1,k]=r,ix,n,q
                grids[i-1],counts[i-1]=grid,stats
                names.append(st)
                fmts.append(packed[3])
                del out,b,packed,x
                peak=torch.cuda.max_memory_reserved()
                assert peak<=PEAK and T()+2<dln
                if i==8:
                    t8,cpu8=T(),cpu_usage_s()
                if i==32:
                    # Includes original image decoding, all 5 arms, local gathers and postprocess.
                    now=T()
                    left=(now-t8)/24*(700-i)*1.2+20.
                    used_cpu=cpu_usage_s()
                    cpu_left=(used_cpu-cpu8)/24*(700-i)*1.2+300.
                    first=counts[:i]
                    p=dict(images=i,first8_exact_k1=True,predicted_remaining_seconds=left,
                           remaining_gpu_seconds=dln-now,memory_reserved_bytes=peak,
                           predicted_remaining_CPU_with_score=cpu_left,remaining_CPU_seconds=cpu_end-used_cpu,
                           sums=first.sum(axis=(0,2)).tolist(),max_F0_raw_abs=observed_native_max)
                    p['passed']=bool(left<dln-now and cpu_left<cpu_end-used_cpu and left+300<wall_end-now)
                    # First 32 may have no valid depth; the full-set validity gate is separate.
                    xq.write(JOB/'admission.json',p)
                    print('ADMISSION',p,flush=True)
                    if not p['passed']:
                        raise RuntimeError('Projected GPU, CPU, or service duration exceeds frozen budget')
                if i%100==0:
                    print(f'FORWARD {i}/700 reserved={peak} seconds={T()-start:.2f}',flush=True)
    finally:
        if names:
            # A partial artifact remains unmistakably partial and is never passed to grading.
            n=len(names)
            np.savez(JOB/('native.npz' if n==700 else 'partial_native.npz'),
                     stems=np.asarray(names),arms=np.asarray(ARMS),rows=rows[:n],lens=lens[:n],
                     flat=flat[:n],query=query[:n],grid=grids[:n],counts=counts[:n],fmt=np.asarray(fmts))
    assert len(set(names))==len(names)==700
    depth_any=bool(counts[:,1,:,3].sum()>0)
    affected=bool(counts[:,1,:,6].sum()>0)
    xq.write(JOB/'native.json',dict(images=700,checkpoint_sha=xq.W,decoder_sha=xq.DEC,utils_sha=xq.UTIL,
             artifact_sha=xq.sha(JOB/'native.npz'),reserved_bytes=peak,seconds=T()-start,
             depth_any=depth_any,actual_j_value_effect=affected,max_F0_raw_abs=observed_native_max))
    if not depth_any or not affected:
        raise RuntimeError('J scope unavailable: no complete valid depth samples or actual J value change')


if __name__=='__main__':
    main()
