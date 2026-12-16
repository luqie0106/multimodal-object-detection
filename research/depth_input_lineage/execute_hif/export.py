"""Score an immutable paired endpoint on B700 once using native Top300 identities."""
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
import depth as hd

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
RR_Q=ROOT/'runs/research/native-q-20261216a'
PEAK=5<<30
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


def run(arm):
    t0=now()
    deadline=float(os.environ['NG_STAGE_DEADLINE'])
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    for path,d in ((UP/'engine/edgecrafter/decoder.py',DEC),(UP/'engine/edgecrafter/utils.py',UTIL),(FA/'src/quality.py',READER),
                   (FA/'split.json',SPLIT),(FA/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml',CFG)):
        assert sha(path)==d,path.name
    proof=read(JOB/'inputs.json')
    ck=FA/'fa/final.pth';st=ck.stat()
    assert proof['weights_sha256']==W and [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]==proof['weights_stat']
    train=read(JOB/arm/'train.json')
    assert train['updates']==train['ema_updates']==700 and sha(JOB/arm/'final.pth')==train['final_checkpoint_sha']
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
    adapter=hd.Adapter().cuda().eval().requires_grad_(False)
    outer=model.decoder
    assert outer.decoder.eval_idx==3 and outer.query_select_method=='default' and not outer.learn_query_content
    ctx={}
    select=outer._select_topk
    def track(M,p,anc,n):
        ret=select(M,p,anc,n)
        ids=p.max(-1).values.topk(n,dim=-1).indices
        assert ids.shape==(1,300) and len(ids[0].unique())==300
        if ctx['cert']: assert torch.equal(M[:,ids[0]],ret[0])
        ctx['grid']=ids[0].cpu().numpy()
        return ret
    outer._select_topk=track
    assert sha(JOB/'B-images.json')==proof['metadata_sha256']
    metadata=read(JOB/'B-images.json')
    assert not metadata['annotations']
    frames=metadata['images']; byid={a['id']:a for a in frames}
    datacfg=cfg.yaml_cfg['val_dataloader']['dataset']
    assert [t['type'] for t in datacfg['transforms']['ops']]==['Resize','ConvertPILImage','Normalize']
    assert tuple(datacfg['transforms']['ops'][0]['size'])==(1024,1024)
    datacfg['ann_file']=str(JOB/'B-images.json')
    native_val=cfg.val_dataloader
    ix={k:i for i,k in enumerate(native_val.dataset.ids)}
    assert set(ix)==set(byid) and len(ix)==700
    subset=torch.utils.data.Subset(native_val.dataset,[ix[a['id']] for a in frames])
    d=torch.utils.data.DataLoader(subset,batch_size=1,shuffle=False,num_workers=2,collate_fn=hd.Collate(native_val.collate_fn,native_val.dataset,False))
    arch=read(R19/'inputs/B.json')['rows']
    out=JOB/arm
    old=RR_Q/'queries.npz'
    assert sha(old)==proof['F0_grid_archive_sha']
    frozen=np.load(old,allow_pickle=False)
    fgr=frozen['grid'];fbox=frozen['pred'][:,0]
    assert fgr.shape==(700,300) and fbox.shape==(700,300,16)
    names=[]; rows=[]; flat=[]; boxes=[]; grid=[]; prefix=[]; par=[]
    fmts={}; fmtcounts=Counter(); depthvotes={}
    def native_forward(x,n,dd=None):
        ctx['cert']=n<=32
        with torch.autocast('cuda',dtype=torch.bfloat16): v=model(x) if dd is None else hd.predict(model,adapter,x,dd)
        return post_rows(v,post,w,h,q.native_to_rows,n<=32),ctx['grid'].copy()
    with torch.inference_mode():
        for n,(x,tt,payload) in enumerate(d,start=1):
            frame=frames[n-1]
            assert int(tt[0]['image_id'])==frame['id'] and tuple(tt[0]['orig_size'].tolist())==(frame['width'],frame['height'])
            assert tuple(x.shape)==(1,3,1024,1024)
            name=Path(frame['file_name']).stem
            w,h=frame['width'],frame['height'];x=x.cuda()
            if n<=8:
                ((r,i,b),g)=native_forward(x,n)
                a=np.asarray(arch[name])
                assert a.shape==r.shape and np.array_equal(a[:,0],r[:,0])
                err=float(np.abs(a-r).max(initial=0))
                assert err<=2*np.finfo(np.float32).eps and np.array_equal(g,fgr[n-1])
                assert np.array_equal(b,fbox[n-1]),('same F0 raw query fp32 no drift',n)
                prefix.append((x,frame,payload));par.append(err)
                if n<8: continue
                end=torch.load(out/'final.pth',map_location='cpu',weights_only=False)
                assert end['parent']==W and end['last_epoch']==49 and end['updates']==end['ema']['updates']==700
                adapter.load_state_dict(end['ema']['module'],strict=True);del end
                to_run=prefix
            else: to_run=[(x,frame,payload)]
            for xx,fr,pp in to_run:
                w,h=fr['width'],fr['height']
                dz,dm,ii=hd.batch_planes(pp,'cuda',arm)
                (r,i,b),g=native_forward(xx,n,(dz,dm))
                sn=Path(fr['file_name']).stem
                _,_,fmt,_,frac,_=ii[0]
                if frac==0. and 'fallback_checked' not in fmtcounts:
                    ((rr,ri,rb),rg)=native_forward(xx,n)
                    assert np.array_equal(r,rr) and np.array_equal(i,ri) and np.array_equal(b,rb) and np.array_equal(g,rg)
                    fmtcounts['fallback_checked']=1
                fmtcounts[fmt]+=1; fmts[sn]=fmt; depthvotes[sn]=frac
                names.append(Path(fr['file_name']).stem);rows.append(r.tolist())
                flat.append(i.tolist());boxes.append(b);grid.append(g)
            if n==8:
                prefix.clear(); t8=now()
            peak=torch.cuda.max_memory_reserved()
            assert peak<=PEAK and now()+1.5<deadline
            if n==32:
                left=(now()-t8)/24*(700-32+(700 if arm=='T' else 0))*1.2+14*(2 if arm=='T' else 1)
                p=dict(arm=arm,first8_native_parity=True,native_max_abs=max(par),images=32,reserved=peak,
                       projected_remaining=left,remaining=deadline-now(),passed=left<(deadline-now()))
                write(out/'export-admission.json',p)
                if not p['passed']:raise TimeoutError('projected call over possible export usage')
            if n%100==0: print('FORWARD',arm,n,'secs',now()-t0,'reserved',peak,flush=True)
    assert len(set(names))==len(names)==700 and len(par)==8
    with gzip.open(out/'native.json.gz','wt',compresslevel=1) as fp:
        json.dump(dict(stems=names,raw=rows,flat=flat),fp,separators=(',',':'),allow_nan=False)
    np.savez(out/'queries.npz',grid=np.stack(grid),pred=np.stack(boxes))
    write(out/'native.json',dict(arm=arm,images=700,clamp_native=True,layer=3,checkpoint_sha=train['final_checkpoint_sha'],
                      parity_first_8=True,parity_largest=max(par),exported_sha=sha(out/'native.json.gz'),
                      query_sha=sha(out/'queries.npz'),reserved_bytes=peak,seconds=now()-t0,formats=fmtcounts,by_image_format=fmts,by_image_depth_validity=depthvotes))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('T','M')
    run(sys.argv[1])
