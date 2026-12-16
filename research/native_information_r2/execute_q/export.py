"""Frozen A700 ECDet EMA, original B700 only. One shared prefix per image."""
from pathlib import Path
import gzip
import hashlib
import json
import os
import sys
import time
from collections import Counter
import numpy as np
import torch

ROOT=Path.cwd().resolve()
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
FA=ROOT/'runs/research/c3r-20261214a'
R19=ROOT/'runs/research/r19-lf-e0-20261215a'
EC=ROOT/'runs/research/ecdet_x_migration_20261209'
UP=EC/'source-guarded-04/ecdetseg'
W='4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'
F0SHA='75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc'
DEC='78e196166407f6cd5086913291d8c7533c420a6eae1252bf038ef6fa1b170eef'
UTIL='aaffe0ef73e9f335b77b6d5ccf3d5f06975b657551563de39dc9cfb797168929'
READER='e0fe08342f8d003f829467f6de753d593bf4025f4209834af81711a621822f68'
SPLIT='d17a87e550f0bef689b9fba5b6e3b46882f6c820addfdc6b75f66f314036f2d3'
CFG='463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0'
ARMS=('F0','Q','Q-')
PEAK=int(5.5*(1<<30))
now=time.monotonic
sys.path[:0]=[str(FA/'src'),str(ROOT)]


def sha(path):
    with path.open('rb') as h:
        d=hashlib.sha256()
        for b in iter(lambda:h.read(1<<20),b''):d.update(b)
    return d.hexdigest()


def read(p): return json.loads(p.read_text())


def write(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,allow_nan=False,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(p)


class SharedPrefix:
    """Instrument the real layer-1 core; never replace layer self-attention or core."""
    def __init__(self,model,ops):
        self.model=model
        self.outer=model.decoder
        self.dec=self.outer.decoder
        self.layer=self.dec.layers[1]
        self.att=self.layer.cross_attn
        self.ops=ops
        self.ctx={}
        self.mode='F0'
        self.cert=False
        assert self.outer.query_select_method=='default' and not self.outer.learn_query_content
        assert self.dec.eval_idx==3 and len(self.dec.layers)>=4
        assert self.att.method=='default'
        assert not self.dec.training
        select=self.outer._select_topk
        def get_grid(mem, logits, anc, n):
            result=select(mem,logits,anc,n)
            ids=logits.max(-1).values.topk(n,dim=-1).indices
            assert n==300 and len(ids)==1
            if self.cert:
                assert torch.equal(mem[:,ids[0]],result[0]) and ids.unique().numel()==300
            self.ctx['grid']=ids
            return result
        self.outer._select_topk=get_grid
        def dec_input(_,args,kw):
            assert len(args)==12 and kw.get('attn_mask') is None and kw.get('dn_meta') is None and args[1].shape[:2]==(1,300)
            self.ctx['dec_args']=args
        self.dec.register_forward_pre_hook(dec_input,with_kwargs=True)
        assert model.decoder.dec_bbox_head[0] is not model.decoder.dec_bbox_head[1]
        model.decoder.pre_bbox_head.register_forward_hook(lambda _,a,out:self.remember('pre',out))
        model.decoder.dec_bbox_head[0].register_forward_hook(lambda _,a,out:self.remember('fdr0',out))
        def prefix(_,a):
            if self.mode=='F0': self.ctx['layer1']=a
        self.layer.register_forward_pre_hook(prefix)
        self.layer.norm1.register_forward_hook(lambda _,a,out:self.remember('norm1',out))
        def verify_self(_,args):
            if self.cert:
                if self.mode=='F0': self.ctx['sa_native']=args[0]
                else: assert torch.equal(args[0],self.ctx['sa_native']) and torch.equal(args[0],args[1]), 'self-attention changed'
        self.layer.self_attn.register_forward_pre_hook(verify_self)
        def replace_cross(_,a):
            if self.cert:
                assert torch.equal(a[0],self.ctx['norm1']+self.ctx['layer1'][5])
                assert a[1] is self.ctx['layer1'][1] and a[2] is self.ctx['layer1'][2]
            if self.mode in ('F0','native-replay'):
                return None
            return (self.ctx['norm1']+self.ctx['selected_position'],*a[1:])
        self.att.register_forward_pre_hook(replace_cross)
        self.att.sampling_offsets.register_forward_hook(lambda _,a,out:self.remember('offset',out))
        core=self.att.ms_deformable_attn_core
        def observe(value,shapes,locations,weights,ns):
            if self.mode!='native-replay':
                self.ctx[self.mode+'_sampler']=(self.ctx['offset'], locations,weights)
            return core(value,shapes,locations,weights,ns)
        self.att.ms_deformable_attn_core=observe

    def remember(self,key,t):
        self.ctx[key]=t
        return None

    def prepare(self):
        args=self.ctx['dec_args']
        layer=self.ctx['layer1']
        assert layer[0].shape==(1,300,256) and layer[1].shape==(1,300,1,4)
        pre=(self.ctx['pre']+self.ops.inverse_sigmoid(args[2].sigmoid())).sigmoid().detach()
        project=getattr(self.dec,'project',None)
        if project is None:
            project=self.ops.weighting_function(self.dec.reg_max,args[10],args[11])
        if self.cert:
            r1=self.ops.distance2bbox(pre,args[9](self.ctx['fdr0'],project),args[11])
            assert torch.equal(r1.detach().unsqueeze(2),layer[1]),'not layer-0 propagated FDR reference'
            assert torch.equal(args[7](args[2].sigmoid()).clamp(-10,10),layer[5]), 'not native initial position'
        return pre,project,args[7](layer[1].squeeze(2)).clamp(-10,10)

    def tail(self,mode,pre,project,p1):
        self.mode=mode
        args=self.ctx['dec_args']
        out,ref,value,shapes,mask,p0=self.ctx['layer1']
        assert mask is None
        self.ctx['selected_position']=p1 if mode=='Q' else (p0.float()-(p1.float()-p0.float())).to(p0.dtype)
        corn=self.ctx['fdr0']
        for i in range(1,4):
            skip=out.detach()
            out=self.dec.layers[i](out,ref,value,shapes,mask,p0)
            corn=args[5][i](out+skip)+corn
            bb=self.ops.distance2bbox(pre,args[9](corn,project),args[11])
            if i==3:
                logits=self.dec.lqe_layers[3](args[6][3](out),corn)
                return {'pred_logits':logits,'pred_boxes':bb}
            ref=bb.detach().unsqueeze(2)
        raise AssertionError('fixed exit layer missing')

    def native_and_arms(self,x,n,details):
        self.ctx.clear()
        self.cert=n<=32
        self.mode='F0'
        orig=self.model(x)
        assert orig.get('pred_masks') is None
        pre,proj,p1=self.prepare()
        if n<=8:
            replay=self.tail('native-replay',pre,proj,p1)
            assert all(torch.equal(orig[k],r) for k,r in replay.items()), 'native replay parity'
        p0=self.ctx['layer1'][5]
        res=[orig,self.tail('Q',pre,proj,p1),self.tail('Q-',pre,proj,p1)]
        posm=self.ctx['selected_position']
        d0,dm=p1.float()-p0.float(),posm.float()-p0.float()
        pos=torch.stack([d0.norm(dim=-1),dm.norm(dim=-1),(d0+dm).norm(dim=-1)],dim=-1)
        a,b,c=self.ctx['F0_sampler']
        assert len(b.shape)==5 and b.shape[1]==300 and b.shape[-1]==2
        changes=[]
        for key in ARMS[1:]:
            aa,bb,cc=self.ctx[key+'_sampler']
            point=bb.float()-b.float()
            avg=(point.norm(dim=-1)*c.float()).sum(-1).mean(-1)*1024
            offsets=(aa.float()-a.float()).abs().amax(-1)
            wt=(cc.float()-c.float()).abs().mean(dim=(-1,-2))
            changes.append(torch.stack([avg,offsets,wt],-1)[0])
        if self.cert:
            details.append(torch.stack([torch.cat((t[1],t[2][...,None].to(t[1].dtype)),dim=-1)
                                         for t in (self.ctx[k+'_sampler'] for k in ARMS)]).float().cpu().numpy())
        grid=self.ctx['grid'][0]
        return grid,res,pos[0],torch.stack(changes)


def post_rows(pred,post,w,h,native_rows,check):
    box,log=pred['pred_boxes'].float(),pred['pred_logits'].float()
    assert tuple(box.shape)==(1,300,4) and tuple(log.shape)==(1,300,12)
    assert bool(torch.isfinite(box).all()) and bool(torch.isfinite(log).all())
    scores,flat=log.sigmoid().flatten(1).topk(300,dim=-1)
    results=post({'pred_boxes':box,'pred_logits':log},log.new_tensor([[w,h]]))[0]
    kept=results['boxes'].clamp(min=0).minimum(log.new_tensor([w,h,w,h]))
    ix=torch.where((kept[:,2:]>kept[:,:2]).all(1))[0]
    if check:
        assert torch.equal(flat[0]%12,results['labels']) and torch.equal(scores[0],results['scores'])
    r=np.asarray(native_rows(results,w,h),dtype=np.float64).reshape(-1,6)
    ids=flat[0,ix].cpu().numpy()
    assert len(r)==len(ids) and np.array_equal(r[:,0],ids%12)
    query=np.concatenate((box[0].cpu().numpy(),log[0].cpu().numpy()),axis=1)
    return r,ids,query


def run():
    t0=now()
    deadline=float(os.environ['NATIVEQ_GPU_DEADLINE'])
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    for path,d in ((UP/'engine/edgecrafter/decoder.py',DEC),(UP/'engine/edgecrafter/utils.py',UTIL),(FA/'src/quality.py',READER),
                   (FA/'split.json',SPLIT),(FA/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml',CFG)):
        assert sha(path)==d,path.name
    proof=read(JOB/'inputs.json')
    ck=FA/'fa/final.pth'
    st=ck.stat()
    assert proof['weights_sha256']==W and [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]==proof['weights_stat']
    import quality as q
    from engine.edgecrafter import decoder as ops
    assert Path(ops.__file__).resolve()==(UP/'engine/edgecrafter/decoder.py').resolve()
    assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(PEAK/torch.cuda.get_device_properties(0).total_memory)
    cfg=q.cfg(); native=cfg.model
    post=cfg.postprocessor.eval().cuda()
    assert post.num_classes==12 and post.num_top_queries==300 and post.use_focal_loss and not post.remap_mscoco_category
    ch=torch.load(ck,map_location='cpu',weights_only=False)
    assert ch['last_epoch']==49 and ch['ema']['updates']==17500
    native.load_state_dict(ch['ema']['module'],strict=True)
    del ch
    model=native.requires_grad_(False).eval().cuda()
    prefix=SharedPrefix(model,ops)
    assert sha(JOB/'B-images.json')==proof['metadata_sha256']
    metadata=read(JOB/'B-images.json')
    assert not metadata['annotations']
    frames=metadata['images']; byid={a['id']:a for a in frames}
    datacfg=cfg.yaml_cfg['val_dataloader']['dataset']
    assert [t['type'] for t in datacfg['transforms']['ops']]==['Resize','ConvertPILImage','Normalize']
    assert tuple(datacfg['transforms']['ops'][0]['size'])==(1024,1024)
    datacfg['ann_file']=str(JOB/'B-images.json')
    d=cfg.val_dataloader
    ix={k:i for i,k in enumerate(d.dataset.ids)}
    assert set(ix)==set(byid) and len(ix)==700
    subset=torch.utils.data.Subset(d.dataset,[ix[a['id']] for a in frames])
    d=torch.utils.data.DataLoader(subset,batch_size=1,shuffle=False,num_workers=2,collate_fn=d.collate_fn)
    arch=read(R19/'inputs/B.json')['rows']
    names=[]; raw=[]; flats=[]; queries=[]; grids=[]; pos=[]; shifts=[]; details=[]
    totals=Counter()
    t8=now()
    try:
        with torch.inference_mode():
            for n,(x,tt) in enumerate(d,start=1):
                ident=int(tt[0]['image_id'].item())
                frame=frames[n-1]
                assert ident==frame['id'] and tuple(tt[0]['orig_size'].tolist())==(frame['width'],frame['height'])
                assert tuple(x.shape)==(1,3,1024,1024)
                name=Path(frame['file_name']).stem
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    grid,v,p,s=prefix.native_and_arms(x.cuda(),n,details)
                w,h=frame['width'],frame['height']
                a=[post_rows(z,post,w,h,q.native_to_rows,n<=32) for z in v]
                o=np.asarray(arch[name])
                t=a[0][0]
                # Same native ordering and semantic identity, no alignment of treatment by output rank.
                assert o.shape==t.shape and np.array_equal(o[:,0],t[:,0]), ('F0 identity',n)
                err=float(np.abs(o-t).max(initial=0))
                assert err<=2*np.finfo(np.float32).eps, ('F0 native parity',n,err)
                totals['native_largest_abs']=max(totals['native_largest_abs'],err)
                sh=s.float().cpu().numpy()
                pv=p.float().cpu().numpy()
                assert np.isfinite(sh).all() and np.isfinite(pv).all()
                totals['Q_moves']+=int((sh[0,:,0]>0).sum())
                totals['reverse_moves']+=int((sh[1,:,0]>0).sum())
                names.append(name);raw.append([k[0].tolist() for k in a]);flats.append([k[1].tolist() for k in a])
                queries.append(np.stack([k[2] for k in a]));grids.append(grid.cpu().numpy());pos.append(pv);shifts.append(sh)
                peak=torch.cuda.max_memory_reserved()
                assert peak<=PEAK and now()+2<deadline
                if n==8: t8=now()
                if n==32:
                    t=now()
                    left=(t-t8)/24*(700-n)*1.2+12
                    proof=dict(images=n,first8_native_and_replay=True,elapsed_gpu_process_s=t-t0,predicted_remaining_seconds=left,
                            remaining_gpu_seconds=deadline-t,memory_reserved_bytes=peak,**totals)
                    proof['passed']=bool(totals['Q_moves'] and totals['reverse_moves'] and left<deadline-t)
                    write(JOB/'admission.json',proof)
                    print('ADMISSION',proof,flush=True)
                    if not proof['passed']: raise RuntimeError('no sampler effect or estimated GPU over hard cap')
                if n%100==0: print('FORWARD',n,'seconds',now()-t0,'reserved',peak,flush=True)
        assert len(set(names))==len(names)==700
    finally:
        if names:
            with gzip.open(JOB/'native.json.gz','wt',compresslevel=1) as fp:
                json.dump(dict(stems=names,arms=ARMS,raw=raw,flat=flats),fp,separators=(',',':'),allow_nan=False)
            np.savez(JOB/'queries.npz',grid=np.stack(grids),pred=np.stack(queries),pos=np.stack(pos),moves=np.stack(shifts),
                     first32_actual_core=np.stack(details) if details else np.empty(0,dtype=np.float16))
    write(JOB/'native.json',dict(images=len(names),model_source=str(Path(ops.__file__).resolve()),decoder_sha=DEC,utils_sha=UTIL,
                           checkpoint_sha=W,expression='layer1.cross uses P(r1) or P0-(P1-P0), no self changes',
                           exported_sha=sha(JOB/'native.json.gz'), query_sha=sha(JOB/'queries.npz'),reserved_bytes=torch.cuda.max_memory_reserved(),
                           seconds=now()-t0,**totals))


if __name__=='__main__':
    run()
