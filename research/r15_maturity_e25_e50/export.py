"""Small native R15 lineage adapter (paths only), latest checkpoints are never written."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import resource
import sys
from time import monotonic

D=Path(__file__).resolve().parent
ROOT=Path.home()/'projects/mmd'
PLAN=json.loads((D/'plan.json').read_text())
BASE=ROOT/PLAN['r15']
CLASSES=['person','boat','animal','seat','sign','bicycle','car','ball','light','garbage can','uav','tricycle']
def dig(p):
    h=sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(2**20),b''): h.update(x)
    return h.hexdigest()
def read(p): return json.loads(p.read_text())
def atom(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('x') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
        f.flush();os.fsync(f.fileno())
    os.link(tmp,path);tmp.unlink()
def valid_path(p):
    if not p.is_file(): raise FileNotFoundError(p)
    return p
def family(f):
    s=PLAN[f]; job=BASE/s['folder']; report=read(job/'final/report.json')
    assert report['images']==600 and report['classes']==CLASSES and report['checkpoint_epoch']==100
    assert not report['h600_training_overlap'] and report['training_images']==1400
    assert report['checkpoint_selection_bias'] is False and report['candidate_sha256']==s['refsha']
    assert report['loaded_ema_sha256']==s['ema100'] and report['checkpoint_sha256']==s['endpoints']['100'][2]
    assert dig(BASE/'source'/('r15_'+('rf' if f=='rf' else 'deimv2')+'.py'))==s['source']
    manifest=ROOT/s['manifest']; assert dig(manifest)==s['manifest_sha256']==report['identity']['data_manifest_sha256']
    m=read(manifest); assert m['classes']==CLASSES and len(m['stems']['val'])==600 and len(m['stems']['train'])==1400
    assert len(set(m['stems']['val']+m['stems']['train']))==2000
    name='valid/_annotations.coco.json' if f=='rf' else 'val.json'
    images=ROOT/s['annotation']
    signed_annotation={k.replace(chr(92),'/'):v for k,v in m.get('annotations',m.get('annotation_sha256')).items()}
    assert dig(images)==signed_annotation[name]
    d=read(images); idmap={r['id']:r for r in d['images']}
    assert len(idmap)==600 and {Path(r['file_name']).stem for r in idmap.values()}==set(m['stems']['val'])
    assert all(Path(r['file_name']).name==r['file_name'] and r['width']>0 and r['height']>0 and
               report['dimensions'][Path(r['file_name']).stem]==[r['width'],r['height']] for r in idmap.values())
    for epoch,(name,n,_) in s['endpoints'].items(): assert valid_path(job/'checkpoints'/name).stat().st_size==n
    assert set(report['image_stems'])==set(m['stems']['val'])
    return s,job,report,m,idmap
def ckpath(f,e,j):
    n,sz,hh=PLAN[f]['endpoints'][str(e)]; p=j/'checkpoints'/n
    if p.stat().st_size!=sz or dig(p)!=hh: raise ValueError('checkpoint content differs from sealed R15 archive')
    return p,hh
def prep_torch():
    import torch
    torch.set_num_threads(1)
    assert torch.__version__=='2.7.1+cu128' and torch.version.cuda=='12.8'
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and torch.cuda.device_count()==1
    p=torch.cuda.get_device_properties(0)
    assert torch.cuda.get_device_capability(0)==(12,0)
    torch.cuda.set_per_process_memory_fraction(PLAN['limits']['reserved_bytes']/p.total_memory,0)
    return torch
def rows_rf(post,w,h):
    out=[]; ranks=[]
    for rank,(box,c,score) in enumerate(zip(post['boxes'].float().tolist(),post['labels'].tolist(),post['scores'].float().tolist())):
        x1,y1,x2,y2=box
        assert all(math.isfinite(v) for v in (*box,score)) and 0<=c<=12 and 0<=score<=1 and x1<=x2 and y1<=y2
        if c==12: continue
        x1,x2=max(0.,min(w,x1)),max(0.,min(w,x2)); y1,y2=max(0.,min(h,y1)),max(0.,min(h,y2))
        if x1==x2 or y1==y2: continue
        out.append([c,(x1+x2)/(2*w),(y1+y2)/(2*h),(x2-x1)/w,(y2-y1)/h,score]);ranks.append(rank)
    return out,ranks
def rows_deim(post,w,h):
    out=[]; ranks=[]
    for rank,(box,c,score) in enumerate(zip(post['boxes'].tolist(),post['labels'].tolist(),post['scores'].tolist())):
        x1,y1,x2,y2=(box[0]/w,box[1]/h,box[2]/w,box[3]/h)
        assert all(math.isfinite(v) for v in (x1,y1,x2,y2,score)) and 0<=c<12 and 0<=score<=1
        x1,y1,x2,y2=(min(1.0,max(0.0,x)) for x in (x1,y1,x2,y2))
        if x2>x1 and y2>y1: out.append([c,(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1,score]);ranks.append(rank)
    return out,ranks
def fp(loaded,ref,t):
    assert list(loaded)==list(ref) or set(loaded)==set(ref)
    a=sha256()
    for k,x in loaded.items():
        assert x.device.type=='cpu' and t.equal(x,ref[k].cpu())
        a.update(k.encode()); a.update(x.contiguous().numpy().tobytes())
    return a.hexdigest()
def rf_model(t,path,job,epoch,out):
    assert version('rfdetr')=='1.12.1'
    from rfdetr import RFDETR
    from rfdetr.config import TrainConfig
    from rfdetr.training import RFDETRDataModule
    ck=t.load(path,map_location='cpu',weights_only=False,mmap=True) # signed above, local trusted checkpoint
    assert int(ck['epoch'])+1==epoch and ck['r12_identity']==read(job/'final/report.json')['identity']
    cb,=[v for v in ck['callbacks'].values() if 'average_model_state_dict' in v]
    assert int(cb['latest_update_step'])==epoch*88
    state={k.removeprefix('module.model.'):v for k,v in cb['average_model_state_dict'].items() if k.startswith('module.model.')}
    model=RFDETR.from_checkpoint(path, trust_checkpoint=True, device='cpu')
    impl=model.model.model
    impl.load_state_dict(state,strict=True); loaded=fp(impl.state_dict(),state,t)
    assert model.class_names==CLASSES or list(model.class_names)==CLASSES
    assert model.model_config.resolution==1024
    conf=read(job/'config.json')
    # Loader's only changed fields are Windows path rebasing. B1, native aspect policy and num_workers=0 as historical collect.
    tc=TrainConfig(**{**conf['train'],'num_workers':0,'eval_batch_size':1,
                      'dataset_dir':str(ROOT/'runs/data/mmd-r12-rf'),'output_dir':str(out)})
    data=RFDETRDataModule(model.model_config,tc)
    data.setup('validate')
    loader=data.val_dataloader(); del ck,cb,state
    impl.to('cuda').eval()
    def run(samples,sz):
        assert hasattr(samples,'mask') and samples.mask is not None
        with t.autocast('cuda',dtype=t.float16):
            return model.model.postprocess(impl(samples.to('cuda')),sz)[0]
    return loader,run,rows_rf,loaded
def d_model(t,path,job,epoch,out,report):
    # Build from signed official ZIP and original effective YAML; rebase only val/data/output and loader worker logistics.
    sys.path.insert(0,str(BASE/'source'))
    import r15_deimv2 as src
    # Copied Windows source lives in the immutable R15 snapshot, not the Linux project root.
    src.ROOT=ROOT
    p=report['identity']['recipe']
    assert dig(BASE/'source/mmd_r15_deimv2.json')==report['identity']['recipe_sha256']
    src.runtime(p) # archive source/content/torch/vision/transformers checks
    from engine.core import YAMLConfig
    c=read(job/'effective_config.yml'); assert c['num_classes']==12 and c['eval_spatial_size']==[1024,1024]
    assert not c['DINOv3STAs']['weights_path'] and not c['HGNetv2']['pretrained']
    z=c['val_dataloader']; assert z['total_batch_size']==1 and not z['shuffle']
    z['num_workers']=0
    z['dataset']['img_folder']=str(ROOT/'datasets/Train2000/visible')
    z['dataset']['ann_file']=str(ROOT/PLAN['deim']['annotation'])
    c['output_dir']=str(out)
    local=out/'effective-config.yml';atom(local,c)
    cfg=YAMLConfig(str(local)); ck=t.load(path,map_location='cpu',weights_only=False,mmap=True)
    assert ck['last_epoch']+1==epoch and ck['r15_identity']==report['identity']
    assert ck['ema']['updates']==epoch*88
    state=ck['ema']['module']; src.verify_qkv_masks(state)
    m=cfg.model; m.load_state_dict(state,strict=True); src.verify_qkv_masks(m.state_dict(),state)
    loaded=fp(m.state_dict(),state,t); del state,ck
    m.cuda().eval(); loader=cfg.val_dataloader
    def run(samples,sz):
        assert samples.dtype==t.float32 and tuple(samples.shape[1:])==(3,1024,1024)
        raw=m(samples.cuda())
        assert raw['pred_logits'].shape==(1,300,12) and raw['pred_boxes'].shape==(1,300,4)
        return cfg.postprocessor(raw,sz)[0]
    return loader,run,rows_deim,loaded
def compare(old,new):
    z=Counter()
    for stem,a in new.items():
        b=old[stem];z['images']+=1
        z['row_count_mismatch']+=len(a)!=len(b)
        for x,y in zip(a,b):
            z['common_rows']+=1
            z['ordered_class_mismatch']+=x[0]!=y[0]
            z['ordered_coordinate_mismatch']+=x[1:5]!=y[1:5]
            z['ordered_score_mismatch']+=x[5]!=y[5]
            z['v_different']+=x!=y
            z['max_abs_coord']=max(z['max_abs_coord'], *(abs(u-v) for u,v in zip(x[1:5],y[1:5])))
            z['max_abs_score']=max(z['max_abs_score'],abs(x[5]-y[5]))
    return dict(z)
def run(a):
    s,job,report,m,idmap=family(a.family)
    path,hh=ckpath(a.family,a.epoch,job)
    a.out.mkdir(mode=0o700,exist_ok=False)
    if a.epoch!=100:
        w=read(a.out.parent/(a.family+'-e100-witness')/'terminal.json')
        assert w['status']=='PASS_E100_EXACT_WITNESS' and w['mature_candidate_sha256']==s['refsha']
    t=prep_torch()
    t0=monotonic()
    if a.family=='rf':
        loader,forward,conv,ema=rf_model(t,path,job,a.epoch,a.out)
    else:
        loader,forward,conv,ema=d_model(t,path,job,a.epoch,a.out,report)
    assert a.epoch!=100 or ema==s['ema100']
    stems=[str(x) for x in report['image_stems']]
    wanted={stems[i] for i in PLAN['witness_rows']} if a.epoch==100 else set(stems)
    if a.epoch==100:
        # Use the original dataset, transforms, ordering and collator; avoid decoding 500
        # non-witness images. Selection uses fixed roster positions and IDs, never labels.
        ids=loader.dataset.ids
        ii=[i for i,k in enumerate(ids) if Path(idmap[k]['file_name']).stem in wanted]
        assert len(ii)==len(wanted)
        loader=t.utils.data.DataLoader(loader.dataset,batch_size=1,sampler=ii,
                     collate_fn=loader.collate_fn,num_workers=0,pin_memory=loader.pin_memory)
    boxes={}; origins={}; elapsed=[]
    from admission import RuntimeGuard
    def write_pressure(d):
        with (a.out/'pressure.jsonl').open('a') as f: f.write(json.dumps(d)+'\n')
    g=RuntimeGuard(write_pressure)
    with t.inference_mode():
        for samples,targets in loader:
            i=int(targets[0]['image_id'].item()); row=idmap[i]; stem=Path(row['file_name']).stem
            if stem not in wanted: continue
            assert stem not in boxes
            if monotonic()>a.deadline-4: raise TimeoutError('reached cumulative GPU lock limit')
            w,h=row['width'],row['height']
            sz=t.stack([targets[0]['orig_size']])
            assert sz.tolist()==([[h,w]] if a.family=='rf' else [[w,h]])
            st=monotonic(); post=forward(samples,sz.cuda())
            b={k:post[k].detach().cpu() for k in ('boxes','scores','labels')}
            assert len(b['scores'])==len(b['boxes'])==len(b['labels'])==300
            boxes[stem], ranks=conv(b,w,h)
            origins[stem]={'image_id':i,'width_height':[w,h],'native_zero_based_ranks':ranks}
            elapsed.append(monotonic()-st)
            assert t.cuda.max_memory_reserved()<=PLAN['limits']['reserved_bytes']
            g.check()
            if len(boxes)==32 and len(wanted)==600:
                atom(a.out/'first32.json',dict(total_elapsed_s=monotonic()-t0,first32_forward_s=sum(elapsed),reserved=t.cuda.max_memory_reserved()))
                if monotonic()+sum(elapsed)/32*(600-32)*1.1>a.deadline-8:
                    raise TimeoutError('first32 projection outside remaining total GPU lock')
            if boxes.keys()==wanted: break
    assert boxes.keys()==wanted
    d=dict(scope='H600 historical native checkpoint only',family=a.family,epoch=a.epoch,counts=len(boxes),
           checkpoint_sha256=hh,ema_sha256=ema,elapsed_s=monotonic()-t0,peak_reserved=t.cuda.max_memory_reserved(),
           peak_allocated=t.cuda.max_memory_allocated(),cpu_s=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime,
           test1000=False,gpu_fitting=False)
    if a.epoch==100:
        ref=job/'final/candidates.json.gz'; assert dig(ref)==s['refsha']
        with gzip.open(ref,'rt') as f: old=json.load(f)
        z=compare(old,boxes)
        yes=z['images']==len(wanted) and not(z['row_count_mismatch'] or z['v_different'])
        d.update(mature_candidate_sha256=s['refsha'],numeric_witness=z,
                 status='PASS_E100_EXACT_WITNESS' if yes else 'BLOCKED_E100_NOT_EXACT')
        atom(a.out/'terminal.json',d)
        return 0 if yes else 69
    out=a.out/'candidates.json.gz'; temp=out.with_suffix('.part')
    with temp.open('xb') as io:
        with gzip.GzipFile(fileobj=io,mode='wb',mtime=0) as gz:
            gz.write(json.dumps({k:boxes[k] for k in stems},allow_nan=False,separators=(',',':')).encode())
        io.flush();os.fsync(io.fileno())
    os.link(temp,out);temp.unlink()
    links=a.out/'native-rank-map.json';atom(links,{k:origins[k] for k in stems})
    d.update(status='SEALED_600',sha256=dig(out),raw_rank_map_sha256=dig(links),images_sha256=dig(ROOT/s['annotation']),candidate_rows=sum(map(len,boxes.values())),
             row_order='native top300 order, clip/filter; ranks refer to retained legacy rows',contract=s['exact_runtime'])
    atom(a.out/'terminal.json',d)
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('family',choices=['rf','deim'])
    p.add_argument('--epoch',type=int,choices=[25,50,100]);p.add_argument('--out',type=Path)
    p.add_argument('--deadline',type=float)
    p.add_argument('--cpu-preflight',action='store_true')
    a=p.parse_args()
    if a.cpu_preflight:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
        s,j,old,m,im=family(a.family)
        print(json.dumps(dict(family=a.family,images=len(im),torch=version('torch'),
              native=version('rfdetr') if a.family=='rf' else version('transformers'),
              no_cuda=True,archive=m['schema'],e100_witness_positions=PLAN['witness_rows'])))
    else:
        sys.path.insert(0,str(ROOT/'runs/ops/recovery-memory-v1-20261218a'))
        try: sys.exit(run(a))
        except Exception as e:
            if a.out and a.out.exists() and not (a.out/'terminal.json').exists():
                atom(a.out/'terminal.json',dict(status='ENGINEERING_STOP',error=repr(e),epoch=a.epoch,family=a.family))
            raise
