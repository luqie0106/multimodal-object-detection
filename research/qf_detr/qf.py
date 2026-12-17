from pathlib import Path
import hashlib,json,math,os,sys,time,types

ROOT=Path.cwd().resolve()
J=Path(__file__).resolve().parents[1]
DENSE=ROOT/'runs/research/astra-dense1400-20261217a'
EC=ROOT/'runs/research/ecdet_x_migration_20261209'
SRC=EC/'source-guarded-04/ecdetseg'
CFG=EC/'config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml'
ANN=ROOT/'runs/data/mmd-r11-coco/val.json'
TR=ANN.with_name('train.json')
CK=DENSE/'train/final.pth'
CORE=ROOT/'runs/research/mature-replay-20261217a/joint/core.py'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
N=300; RESERVE=4<<30
PINS={CFG:'463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0',
      ANN:'0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d',
      TR:'c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694',
      CK:'3bf95f4ecb9bbb246d15d86327c722045d16b6c7e49a269c677162f46303669c',
      SRC/'engine/edgecrafter/decoder.py':'78e196166407f6cd5086913291d8c7533c420a6eae1252bf038ef6fa1b170eef',
      DENSE/'ecdet_adapter.py':'3f9b4b2bdaecb624041c4bdaae47bd84720e56397d80d6cc49cf31f17c9fa3a7',
      CORE:'59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea'}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2<<20),b''):h.update(b)
    return h.hexdigest()

def read(p):
    import gzip
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f: return json.load(f)

def write(p,value):
    import gzip
    tmp=p.with_name(p.name+'.part')
    with (gzip.open(tmp,'xt',compresslevel=1) if p.suffix=='.gz' else tmp.open('x')) as f:
        json.dump(value,f,allow_nan=False,separators=(',',':'))
    tmp.rename(p)

def stamp(p):
    s=p.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]

def checked(p):
    assert sha(p)==PINS[p],str(p)

def annotation():
    for p in (ANN,TR):checked(p)
    v=read(ANN);tr=read(TR)
    base=ROOT/'datasets/Train2000/visible'
    files={}
    for r in v['images']:
        path=base/r['file_name'];k=path.stem
        assert path.resolve().parent==base.resolve() and k not in files
        files[k]=r
    assert len(files)==600 and len(tr['images'])==1400 and not files.keys() & {Path(s['file_name']).stem for s in tr['images']}
    return v,files


def produce_queries(limit=0, reuse_wbf=None):
    import importlib.util
    checked(CORE);_,vf=annotation()
    m=importlib.util.module_from_spec(s:=importlib.util.spec_from_file_location("fixed_pool_v38",CORE))
    s.loader.exec_module(m)
    assert set(m.stems)==set(vf) and len(m.streams)==25 and sum(m.ww)==42.5
    rows={}
    for k in sorted(vf)[:limit or None]:
        banks=[[b for b in bmap[k] if b.confidence>=.001] for _,bmap,_ in m.streams]
        fused=unique(m.fuse(banks,.75,m.ww.tolist())) if reuse_wbf is None else reuse_wbf[k][0]
        banks=[sorted(b,key=lambda row:-row.confidence) for b in banks]
        # Match geometry deduplication in both arms. Raw arm never averages or NMSes across sources.
        # Stable per-source native confidence ranking then round-robin fixed order; no score calibration.
        raw=[b for rank in range(max(map(len,banks))) for bank in banks if rank<len(bank) for b in bank[rank:rank+1]]
        rows[k]=[fused,unique(raw)]
    return dict(rows=rows,sources=m.labels,weights=m.ww.tolist(),core=PINS[CORE],annotation=PINS[ANN])

def unique(boxes):
    seen=set(); rows=[]
    for b in boxes:
        q=tuple(map(float,b.xywh)); x,y,w,h=q
        if not all(map(math.isfinite,q)) or not (0<x<1 and 0<y<1 and 0<w<=1 and 0<h<=1):continue
        tag=tuple(round(z,6) for z in q)
        if tag in seen:continue
        rows.append(q);seen.add(tag)
        if len(rows)==N:break
    return rows

def load(device,freeze=None):
    import torch
    sys.path[:0]=[str(SRC),str(DENSE),str(ROOT)]
    for p in (CFG,SRC/'engine/edgecrafter/decoder.py',DENSE/'ecdet_adapter.py'):checked(p)
    if freeze is None:checked(CK)
    else:assert stamp(CK)==freeze
    from engine.core import YAMLConfig
    cfg=YAMLConfig(str(CFG),device=device,output_dir=str(J),resume=None,tuning=None)
    dataset=cfg.yaml_cfg['val_dataloader']['dataset']
    assert cfg.yaml_cfg['num_classes']==12 and cfg.yaml_cfg['eval_spatial_size']==[1024,1024]
    t=dataset['transforms']['ops']
    assert [o['type'] for o in t]==['Resize','ConvertPILImage','Normalize']
    assert tuple(t[0]['size'])==(1024,1024) and t[1].get('scale',True)
    assert tuple(t[2]['mean'])==(.485,.456,.406) and tuple(t[2]['std'])==(.229,.224,.225)
    state=torch.load(CK,map_location='cpu',weights_only=False,mmap=True)
    assert state['last_epoch']==49 and state['ema']['updates']==35000
    model=cfg.model
    model.load_state_dict({k:v for k,v in state['ema']['module'].items() if not k.startswith('dense_aux.')},strict=True)
    del state
    model=model.requires_grad_(False).eval().to(device)
    post=cfg.postprocessor.eval().to(device)
    assert post.use_focal_loss and post.num_top_queries==300 and post.num_classes==12 and not post.remap_mscoco_category
    assert not model.decoder.learn_query_content and model.decoder.num_queries==N
    from torchvision.transforms import v2
    from engine.data.transforms._transforms import ConvertPILImage
    tf=v2.Compose([v2.Resize((1024,1024)),ConvertPILImage(dtype='float32',scale=True),v2.Normalize(t[2]['mean'],t[2]['std'])])
    return model,post,tf

def tensor(frame,tf,device):
    from PIL import Image
    p=ROOT/'datasets/Train2000/visible'/frame['file_name']; assert p.resolve().parent==(ROOT/'datasets/Train2000/visible').resolve()
    with Image.open(p) as im:
        assert im.size==(frame['width'],frame['height'])
        return tf(im.convert('RGB')).unsqueeze(0).to(device)

def sample_content(memory,shapes,mask,refs,corners):
    import torch
    import torch.nn.functional as F
    # Native contents are memory tokens on a feature pyramid. Use bbox geometric scale to pick one level;
    # same nearest eligible native-anchor scale (native widths .05, .10, .20), no fit.
    n,c=memory.shape[1:]; assert sum(h*w for h,w in shapes)==n and mask.shape==(1,n,1)
    scale=(refs[:,2]*refs[:,3]).sqrt()
    lev=((scale[:,None].log2()-torch.tensor([.05*2**i for i in range(len(shapes))],device=memory.device).log2()).abs()).argmin(1)
    out=memory.new_empty((1,len(refs),c));j=0
    for i,(h,w) in enumerate(shapes):
        sel=lev==i
        xy=refs[sel,:2]
        lo,hi=corners[i]
        # For very edge-local proposals use the nearest valid anchor cell;
        # never change the proposal's actual reference coordinate.
        grid=(torch.maximum(torch.minimum(xy,hi),lo)*2-1).reshape(1,-1,1,2)
        feat=memory[:,j:j+h*w,:].float().transpose(1,2).reshape(1,c,h,w)
        valid=mask[:,j:j+h*w,:].reshape(1,1,h,w).float()
        # Border extend actual valid cells; never blend padding or divide empty support.
        mask_sample=F.grid_sample(valid,grid,mode='bilinear',padding_mode='border',align_corners=False)
        if bool((mask_sample<=0).any()):raise ValueError('sample outside native valid cells')
        y=F.grid_sample(feat*valid,grid,mode='bilinear',padding_mode='border',align_corners=False)/mask_sample
        out[:,sel,:]=y[:,:,:,0].transpose(1,2).to(memory.dtype)
        j+=h*w
    return out

def result(model,x,prior,parity=False):
    import torch
    d=model.decoder; args=[]
    def capture(_module,a,kw):
        assert not args
        args.extend([a,kw])
    direct=model(x) if parity else None
    h=d.decoder.register_forward_pre_hook(capture,with_kwargs=True)
    try: orig=model(x)
    finally:h.remove()
    a,kw=args
    spatial,content,refs,mem,shapes=a[:5]
    assert not d.training and spatial is None and content.shape[:2]==(1,N) and kw['dn_meta'] is None
    assert kw['attn_mask'] is None and d.valid_mask.shape==(1,mem.shape[1],1)
    if not hasattr(d,'_qf_mask_corners'):
        ret=[]; j=0
        for h,w in shapes:
            rc=d.valid_mask[0,j:j+h*w,0].reshape(h,w).nonzero()
            lo=rc.amin(dim=0).flip(0);hi=rc.amax(dim=0).flip(0)
            assert int(rc.shape[0])==int(((hi-lo+1).prod()).item())
            nxy=mem.new_tensor([w,h],dtype=torch.float32)
            ret.append(((lo+.5)/nxy,(hi+.5)/nxy));j+=h*w
        d._qf_mask_corners=ret
    if parity:
        assert all((v is direct[k]) or torch.equal(v,direct[k]) for k,v in orig.items())
    armed=[orig];counts=[];changes=[]
    native=refs.detach().float().sigmoid()[0].tolist() if any(len(q)<N for q in prior) else []
    for q in prior:
        nr=len(q); qkeys={tuple(round(v,6) for v in e) for e in q}
        assert len(qkeys)==len(q)<=N
        add=[]
        if nr<N:
            for i,z in enumerate(native):
                key=tuple(round(v,6) for v in z)
                if key not in qkeys:add.append(i);qkeys.add(key)
                if len(add)==N-nr:break
            assert len(add)==N-nr
        ref=torch.as_tensor(q,dtype=torch.float32,device=mem.device).reshape(nr,4)
        # Keep coordinates FP32 entering inverse sigmoid as in native output; zero/out-of-range fail prep.
        ref_logits=torch.logit(ref,eps=1e-6).unsqueeze(0)
        new_content=sample_content(mem,shapes,d.valid_mask,ref,d._qf_mask_corners) if nr else content[:,:0]
        rr=torch.cat((ref_logits,refs[:,add].float()),1)
        cc=torch.cat((new_content,content[:,add]),1)
        assert rr.shape==refs.shape and cc.shape==content.shape and torch.isfinite(rr).all() and torch.isfinite(cc).all()
        changes.append(dict(ref_max=float((rr-refs).abs().max()),content_max=float((cc-content).abs().max())))
        out=d.decoder(spatial,cc,rr,*a[3:],**kw)
        armed.append(dict(pred_boxes=out[0][-1],pred_logits=out[1][-1],pred_masks=None))
        counts.append(nr)
    return armed,counts,changes

def post_rows(out,post,frame,torch):
    from ecdet_adapter import native_to_rows,nms_top100
    sz=[frame['width'],frame['height']]
    data={k:out[k].float() for k in ('pred_logits','pred_boxes')}
    assert all(torch.isfinite(v).all() for v in data.values())
    p=post(data,torch.tensor([sz],dtype=torch.float32,device=data['pred_boxes'].device))[0]
    return nms_top100([r for r in native_to_rows(p,*sz) if r[5]>=.001],torch)

def main(mode):
    if mode.startswith('prep'):
        t=time.monotonic();c=time.process_time()
        old=J/'prep-classgroup.json.gz'
        out=produce_queries(limit=1 if mode=='prep-one' else 0,
                            reuse_wbf=read(old)['rows'] if old.exists() else None)
        write(J/(mode+'.json.gz'),out)
        print('Query rows',len(out['rows']),time.monotonic()-t,time.process_time()-c,flush=True);return
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    t=time.monotonic();c=time.process_time()
    vd,frames=annotation()
    sm=mode=='smoke'
    if sm:
        assert os.environ['CUDA_VISIBLE_DEVICES']==''
        device='cpu'; path=J/'prep-one.json.gz'
    else:
        import fcntl
        assert mode=='formal' and os.environ['CUDA_VISIBLE_DEVICES']=='0'
        fd=int(os.environ['MMD_GPU_LOCK_FD']); assert os.path.samestat(os.fstat(fd),LOCK.stat())
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        device='cuda';path=J/'prep.json.gz'; end=float(os.environ['MMD_QF_DEADLINE'])
        assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name(0)
        torch.cuda.set_per_process_memory_fraction(RESERVE/torch.cuda.get_device_properties(0).total_memory)
    q=read(path); assert q['core']==PINS[CORE] and q['annotation']==PINS[ANN]
    if not sm:assert set(q['rows'])==set(frames) and sha(path)==read(J/'sealed.json')['formal_prep_sha']
    st=stamp(CK); model,post,tf=load(device,None if sm else read(J/'smoke.json')['checkpoint_stat'])
    assert stamp(CK)==st
    results={}
    for i,k in enumerate(q['rows'],1):
        f=frames[k]
        with torch.inference_mode():
            x=tensor(f,tf,device)
            with torch.autocast(device,dtype=torch.bfloat16,enabled=not sm):
                ys,counts,change=result(model,x,q['rows'][k],parity=sm or i==1)
            rr=[post_rows(o,post,f,torch) for o in ys]
        results[k]=rr
        if sm:
            assert min(counts)>0 and min(min(w.values()) for w in change)>0
            write(J/'smoke.json',dict(mode='FP32 real H600 one image',parity=True,counts=counts,changes=change,rows=list(map(len,rr)),
                  checkpoint_stat=st,checkpoint_sha=PINS[CK],cpu_s=time.process_time()-c,wall_s=time.monotonic()-t,source_sha=sha(Path(__file__))))
        else:
            if i==1:begin=time.monotonic()
            now=time.monotonic()
            assert now+1<end and torch.cuda.max_memory_reserved()<=RESERVE, "inference budget"
            if i==32:
                estimate=(now-begin)*568/31*1.15+8
                write(J/'admission.json',dict(images=32,projection_s=estimate,passed=now+estimate<end,
                       remaining_s=end-now,reserved=torch.cuda.max_memory_reserved()))
                assert now+estimate<end,'estimated GPU hard cap'
            if i%100==0:print(i,'scored-ready image rows',flush=True)
    if not sm:
        write(J/'predictions.json.gz',results)
        write(J/'native-receipt.json',dict(images=len(results),candidate_sha256=sha(J/'predictions.json.gz'),
                  wall_s=time.monotonic()-t,cpu_s=time.process_time()-c,peak_reserved=torch.cuda.max_memory_reserved()))
if __name__=='__main__':main(sys.argv[1])
