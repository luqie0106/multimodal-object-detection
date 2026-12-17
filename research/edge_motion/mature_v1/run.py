"""Mature ECDet RGB edge-memory, fixed T/L. No Test1000 access."""
import os,sys,json,time,math,hashlib,random,copy
from pathlib import Path
ROOT=Path('/home/luqie/projects/mmd')
EC=ROOT/'runs/research/ecdet_x_migration_20261209'
SRC=EC/'source-guarded-04/ecdetseg'
PARENT=EC/'formal-final-20261209a'
CONFIG=EC/'config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml'
DENSE=ROOT/'runs/research/astra-dense1400-20261217a'
PARENT_SHA='3359122db844dfe45df396a72304b51831f56e6c7722b888bd6e5a176f0ece4b'
CONFIG_SHA='463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0'
CRITERION_SHA='561e20b547f88937a875cd4553e517b20fbd558a826b7c0bf0edaa42af0d3e26'
DECODER_SHA='78e196166407f6cd5086913291d8c7533c420a6eae1252bf038ef6fa1b170eef'
ANN=ROOT/'runs/data/mmd-r11-coco'
TRAIN_SHA='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
VAL_SHA='0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d'
PRAW_SHA='ce201580dae3ba6c176811f4306c4f6ba2fb4e6d74d5b40ba21dcc9121e19dc0'
PNMS_SHA='fd60a16a259f719c91013a49b116eff1ce892f63eb3c2ee09a20e18ecd49e215'
RGB=ROOT/'datasets/Train2000/visible'
STEPS=700
SEED=46

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else _sha(s)
def _sha(s):
    h=hashlib.sha256()
    for b in iter(lambda:s.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def save(p,x):
    p=Path(p)
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(x,allow_nan=False,separators=(',',':'))+'\n')
    tmp.replace(p)
def verify_parent():
    static=[
      (PARENT/'final.pth',PARENT_SHA),(CONFIG,CONFIG_SHA),
      (SRC/'engine/edgecrafter/criterion.py',CRITERION_SHA),
      (SRC/'engine/edgecrafter/decoder.py',DECODER_SHA),(ANN/'train.json',TRAIN_SHA)]
    assert all(sha(p)==s for p,s in static),'frozen parent, source or train SHA mismatch'
    j=read(PARENT/'run_receipt.json'); a=j['attempts'][-1]
    assert j['status']==a['status']=='passed' and a['final_checkpoint_sha256']==PARENT_SHA
    assert a['training_loop_policy']=='mmd-fixed-final-ema-no-best-reload-v1'
    return a

def setup(dev):
    sys.path[:0]=[str(ROOT),str(SRC),str(DENSE)]
    from engine.core import YAMLConfig
    cfg=YAMLConfig(str(CONFIG),device=dev,resume=None,tuning=None)
    import torch
    p=cfg.model
    d=torch.load(PARENT/'final.pth',weights_only=True,mmap=True,map_location='cpu')
    assert d['last_epoch']==49 and d['ema']['updates']==35000
    p.load_state_dict(d['ema']['module'],strict=True)
    del d
    from ecdet_adapter import native_to_rows,nms_top100
    from model import Session
    post=cfg.postprocessor.to(dev)
    def native(z,ims):
        sizes=torch.tensor([im.size for im in ims],dtype=torch.float32,device=dev)
        zz={k:z[k].float() for k in ('pred_boxes','pred_logits')}
        return [native_to_rows(y,*im.size) for y,im in zip(post(zz,sizes),ims)]
    def guides(z,ims):
        return [nms_top100([r for r in y if r[5]>=.001],torch) for y in native(z,ims)]
    return cfg,Session(p.to(dev),post,guides,dev),native

def ids_ann(path):
    a=read(path)
    t={int(r['id']):r for r in a['images']}
    gt={i:[] for i in t}
    for r in a['annotations']:gt[int(r['image_id'])].append(r)
    assert len({Path(x['file_name']).stem for x in t.values()})==len(t)
    return t,gt

def image(row):
    from PIL import Image
    with Image.open(RGB/row['file_name']) as x:
        im=x.convert('RGB')
    assert im.size==(row['width'],row['height'])
    return im

def targets(torch,r,gt,dev):
    w,h=r['width'],r['height']
    bs=[]; labels=[]
    for g in gt:
        if g.get('iscrowd',0):continue
        x,y,bw,bh=g['bbox']
        x0,x1=max(0.,x),min(w,x+bw); y0,y1=max(0.,y),min(h,y+bh)
        if x1<=x0 or y1<=y0:continue
        bs.append([(x1+x0)*.5/w,(y1+y0)*.5/h,(x1-x0)/w,(y1-y0)/h])
        labels.append(g['category_id'])
    assert bs and all(0<=q<12 for q in labels),('empty/illegal GT',r['id'])
    return dict(boxes=torch.tensor(bs,dtype=torch.float32,device=dev),
                labels=torch.tensor(labels,dtype=torch.int64,device=dev),
                image_id=torch.tensor([r['id']],dtype=torch.int64,device=dev),
                orig_size=torch.tensor([w,h],dtype=torch.int64,device=dev))

def train_export(out,receipt_cap):
    import resource
    import cv2
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    assert torch.cuda.is_bf16_supported() and torch.cuda.device_count()==1
    t0=time.monotonic()
    verify_parent()
    train,gt=ids_ann(ANN/'train.json')
    assert len(train)==2*STEPS
    tr=list(sorted(train));random.Random(SEED).shuffle(tr)
    from transport import Transport
    cfg,m,native=setup('cuda')
    criterion=cfg.criterion.cuda().train()
    torch.manual_seed(SEED)
    init=Transport().state_dict()
    def dose(f):
        if torch.cuda.max_memory_reserved()>int(6.5*(1<<30)):
            raise RuntimeError('CUDA reserved > 6.5 GiB')
        if f>receipt_cap-8:
            raise RuntimeError(f'projected GPU budget breach {f:.1f} s')
    guides={}
    for mode in ('T','L'):
        torch.manual_seed(SEED)
        p=Transport().cuda().train()
        p.load_state_dict(init,strict=True)
        ema=copy.deepcopy(p).requires_grad_(False).eval()
        opt=torch.optim.AdamW(p.parameters(),lr=.001,betas=(.9,.999),weight_decay=0.)
        lost=0
        start=time.monotonic()
        # Same data/step RNG both arms. Only source detail entering same grid differs.
        f=out/f'{mode}-updates.jsonl'
        with f.open('x',buffering=1) as log:
            for s in range(STEPS):
                rows=[train[i] for i in tr[2*s:2*s+2]]
                ims=[image(r) for r in rows]
                tv=[targets(torch,r,gt[r['id']],'cuda') for r in rows]
                opt.zero_grad(set_to_none=True)
                batch_ids=[r['id'] for r in rows]
                capture=[] if mode=='T' else None
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z, skipped=m.run(ims,p,mode,tv,rows=None if mode=='T' else [guides[i] for i in batch_ids],
                                     capture=capture)
                if mode=='T':
                    assert len(capture)==2
                    guides.update(zip(batch_ids,capture))
                assert 'dn_meta' in z
                with torch.autocast('cuda',enabled=False):
                    losses=criterion(z,tv,epoch=0,step=s,global_step=s,epoch_step=STEPS)
                    loss=sum(losses.values())
                lost+=skipped
                grad=None
                if skipped<2:
                    if not loss.requires_grad:raise RuntimeError('active view has no native gradient')
                    loss.backward()
                    gn=torch.nn.utils.clip_grad_norm_(p.parameters(),.1,error_if_nonfinite=True)
                    grad=float(gn)
                    opt.step()
                # Globally empty guides remain a forward/criterion with no weights changed.
                with torch.no_grad():
                    for e,v in zip(ema.parameters(),p.parameters()):e.lerp_(v,.01)
                log.write(json.dumps(dict(step=s+1,ids=[r['id'] for r in rows],no_view=skipped,loss=float(loss),grad=grad))+'\n')
                if s==19:
                    assert any(x.get('grad',0) is not None and x['grad']>0 for x in map(json.loads,f.read_text().splitlines()))
                    assert any(not torch.equal(v.detach().cpu(),init[n]) for n,v in p.named_parameters())
                    est=max(.02,(time.monotonic()-start)/20)
                    left=(STEPS-20)+(STEPS if mode=='T' else 0)
                    dose(time.monotonic()-t0+1.2*(left*est+1200*.10))
                if (s+1)%50==0:dose(time.monotonic()-t0)
        del p,opt
        if mode=='T':
            assert set(guides)==set(train)
            save(out/'train_teacher_guides.json',guides)
        torch.save(dict(parent_sha256=PARENT_SHA,mode=mode,ema=ema.cpu().state_dict(),steps=STEPS,
                        no_view_samples=lost,train_ids=tr),out/f'{mode}-adapter.pth')
        del ema
    # No validation images, labels or teacher candidates are available to training.
    assert sha(ANN/'val.json')==VAL_SHA
    assert sha(PARENT/'final_export/final_ema_h600_nms70_top100.json')==PNMS_SHA
    val,_=ids_ann(ANN/'val.json')
    va={Path(r['file_name']).stem for r in val.values()}
    assert len(val)==600 and set(train).isdisjoint(val) and va.isdisjoint({Path(r['file_name']).stem for r in train.values()})
    clean=read(PARENT/'final_export/final_ema_h600_nms70_top100.json')['rows']
    assert set(clean)==va
    for mode in ('T','L'):
        p=Transport().cuda().eval()
        payload=torch.load(out/f'{mode}-adapter.pth',weights_only=True,map_location='cpu')
        assert payload['parent_sha256']==PARENT_SHA and payload['mode']==mode
        p.load_state_dict(payload['ema'],strict=True)
        raw={}
        start=time.monotonic()
        with torch.inference_mode():
            for i,row in enumerate(val.values(),1):
                im=image(row)
                stem=Path(row['file_name']).stem
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z,_=m.run([im],p,mode,rows=[clean[stem]])
                assert all(torch.isfinite(z[k]).all() for k in ('pred_logits','pred_boxes'))
                rs=native(z,[im])[0]
                assert len(rs)<=300
                raw[stem]=rs
                if i==32:
                    todo=600-32+(600 if mode=='T' else 0)
                    dose(time.monotonic()-t0+1.2*todo*(time.monotonic()-start)/32)
        dest=out/mode/'final_export';dest.mkdir(parents=True)
        save(dest/'final_ema_h600_raw_top300.json',dict(rows=raw))
        del p
    save(out/'gpu_complete.json',dict(outcome='ASSETS_READY',gpu_wall_s=time.monotonic()-t0,
         allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),test1000_read=False,
         adapters={k:sha(out/f'{k}-adapter.pth') for k in ('T','L')},
         raw={k:sha(out/k/'final_export/final_ema_h600_raw_top300.json') for k in ('T','L')}))

def score(out):
    # CPU process after the producer and its CUDA context exited.
    import torch
    torch.set_num_threads(1)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    sys.path[:0]=[str(ROOT),str(DENSE)]
    from ecdet_adapter import nms_top100
    from e05_competition_eval import Box,score_competition
    a=read(out/'gpu_complete.json')
    assert sha(ANN/'val.json')==VAL_SHA
    v,vg=ids_ann(ANN/'val.json')
    truth={}
    for i,r in v.items():
        s=Path(r['file_name']).stem; w,h=r['width'],r['height']
        truth[s]=[Box(int(g['category_id']),((x+w0/2)/w,(y+h0/2)/h,w0/w,h0/h))
                  for g in vg[i] for x,y,w0,h0 in [g['bbox']]]
    result={}
    for mode in ('T','L'):
        root=out/mode/'final_export'
        raw=root/'final_ema_h600_raw_top300.json'
        assert sha(raw)==a['raw'][mode]
        rr=read(raw)['rows']
        assert set(rr)==set(truth)
        nms={s:[Box(r[0],tuple(r[1:5]),r[5]) for r in nms_top100([r for r in rs if r[5]>=.001],torch)]
             for s,rs in rr.items()}
        metric=score_competition(truth,nms)
        result[mode]=metric['mAP50-95']*100
        save(root/'final_ema_h600_score.json',dict(status='scored',full_h600=True,images=len(rr),
            raw_sha256=a['raw'][mode],primary_metrics_nms70_top100=metric,annotation_sha256=VAL_SHA))
    f=PARENT/'final_export/final_ema_h600_score.json'
    base=read(f)
    assert base['annotation_sha256']==VAL_SHA and base['raw_sha256']==PRAW_SHA
    result['parent']=base['primary_metrics_nms70_top100']['mAP50-95']*100
    save(out/'native_scores.json',result)

if __name__=='__main__':
    mode,out,*args=sys.argv[1:]
    if mode=='score':score(Path(out))
    elif mode=='gpu' and os.environ.get('MMD_EDGE_RELEASE')=='Sentinel_60f6b27a7f848191b86f170896e36389':
        import fcntl
        fd=int(args[0])
        assert os.path.samefile('/proc/self/fd/'+str(fd),ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.path.insert(0,str(DENSE))
        from train_admission import gpu_snapshot
        gpu_snapshot()
        train_export(Path(out),2100)
    else:raise SystemExit('Invalid invocation')
