"""Full-side H600 only; actual six previously missing banks, no new scoring."""
import gzip
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace
from hashlib import sha256

from export_final6 import BASE, ROOT, atomic, digest, verify

P=BASE/'full6.json'
APPROVAL='Sentinel_416c6260937081918a3192493144eaf0'
C4SRC=ROOT/'runs/production/train2000-20261212/deploy-c4-624dd2e'
PRODSRC=ROOT/'runs/production/full-inference-20261213a/source'

def read(p):return json.loads(Path(p).read_bytes())
def cpu(children=False):
    def get(k):
        a=resource.getrusage(k);return a.ru_utime+a.ru_stime
    return get(resource.RUSAGE_SELF)+(get(resource.RUSAGE_CHILDREN) if children else 0)

def shape_metadata(plan, pack):
    if Path.cwd()!=ROOT:os.chdir(ROOT)
    sys.path.insert(0,str(ROOT))
    import r4b_collect_candidates as c
    import torch
    from e05_competition_eval import CLASSES
    ds=Path('datasets/Train2000')
    images,h=c.inputs('holdout',ds)
    if len(images)!=600 or len({x.stem for x in images})!=600 or h!=plan['relative_image_list_sha256']:
        raise ValueError('wrong reviewed 600 images')
    if torch.cuda.is_initialized():raise ValueError('CUDA activated during metadata checks')
    if pack=='rf':
        import rfdetr
        v=version('rfdetr')
        if v!='1.12.1':raise ValueError('different RF runtime')
        env=ROOT/'.r45-envs/rfdetr-lowenc'
        if env not in Path(rfdetr.__file__).parents:raise ValueError('not historical RF environment')
        vendor=digest(Path(rfdetr.__file__).parent/'models/postprocess.py')
    elif pack=='c4':
        import torchvision
        from pathlib import Path as LocalPath
        vendor_h=sha256()
        for q in sorted((C4SRC/'source'/'engine').rglob('*.py')):
            vendor_h.update((str(q.relative_to(C4SRC))+' '+digest(q)+'\n').encode())
        vendor=vendor_h.hexdigest()
        if torchvision.__version__.split('+')[0]!='0.22.1':raise ValueError('different C4 runtime')
    else:
        import ultralytics
        if Path(ultralytics.__file__).resolve()!=(ROOT/'ultralytics/__init__.py').resolve():raise ValueError('wrong project YOLO runtime')
        vendor=c.runtime_sha256(ROOT)
    return c,torch,CLASSES,ds,images,h,dict(vendor_sha256=vendor,torch=str(torch.__version__))

def launch_child(mode,pack,deadline=None,used=0,remaining_view_cost=0):
    env=os.environ.copy()
    if pack=='c4':
        env['PYTHONPATH']=':'.join(map(str,(C4SRC,C4SRC/'deps',ROOT)))
        env['OMP_NUM_THREADS']='2';env['MKL_NUM_THREADS']='2'
    else:env['PYTHONPATH']=str(ROOT)
    exe=ROOT/'.r45-envs'/('rfdetr-lowenc' if pack=='rf' else 'ltdetr')/'bin/python'
    cmd=[str(exe),'-Bu',str(Path(__file__).resolve()),mode,pack]
    if deadline is not None:cmd += [str(x) for x in (deadline,used,remaining_view_cost)]
    return subprocess.run(cmd,env=env,capture_output=mode=='probe',check=True,text=True)

def pin(plan):
    if plan['approval']!=APPROVAL or plan['scope']!='H600_SIX_MISSING_FULL_BANKS_ONLY':
        raise ValueError('wrong owner contract')
    verify(ROOT/'.e02-split/multimodal_val_30.txt',plan['holdout_sha256'])
    for f,h in plan['source_files'].items():verify(ROOT/f,h)
    for v in plan['parents'].values():verify(ROOT/v['path'],v['sha256'])

def dump_bank(folder,rows,**data):
    if len(rows)!=600 or not any(rows.values()):raise ValueError('incomplete/empty Full native bank')
    folder.mkdir(exist_ok=False,parents=True)
    f=folder/'candidates.json.gz'
    with gzip.open(f,'xt') as z:json.dump(rows,z,separators=(',',':'),allow_nan=False)
    atomic(folder/'report.json',dict(**data,candidate_sha256=digest(f),images=600,
           reads_gt=False,test1000_read=False,trained_on_h600=True))

def worker(pack,deadline,spent,remaining):
    plan=read(P)
    c,torch,classes,ds,images,imsha,env=shape_metadata(plan,pack)
    expected=read(BASE/'cpu-preflight.json')
    if env!=expected['runtime'][pack] or not os.environ.get('INVOCATION_ID'):
        raise ValueError('runtime drift or no isolated service')
    out=BASE/'exports'
    views=[v for v in plan['views'] if (v[1] in ('r0','b2long') if pack=='yolo' else v[1]==pack)]
    def budget():
        if monotonic()>=deadline or cpu()+spent>1200 or sum(x.stat().st_size for x in out.rglob('*') if x.is_file())>536870912:
            raise ValueError('aggregate hard resource limit')
        if torch.cuda.is_initialized() and torch.cuda.max_memory_reserved()>int(3.5*(1<<30)):
            raise ValueError('CUDA reserved exceeds hard cap')
    def watching(it,name,tail):
        t0=None
        for i,row in enumerate(it,1):
            yield row
            if i in (2,32) or i%16==0:budget()
            if i==2:t0=(monotonic(),cpu())
            if i==32:
                elapsed=max(0.01,monotonic()-t0[0]); cp=max(0,cpu()-t0[1])
                remain=1.2*(elapsed/30*568+tail)+9.0
                left=1200-spent-cpu()
                projected_cpu=1.2*(cp/30*568+2*tail)
                atomic(out/(name+'.admission.json'),dict(first_images=32,actual_primary_run=True,
                    next_gpu_upper_s=remain,next_cpu_upper_s=projected_cpu,cuda_reserved=torch.cuda.max_memory_reserved()))
                if monotonic()+remain>deadline or projected_cpu>left:raise ValueError('first32 exceeded projected budget')
    for ix,(name,alias,sz,flip,grid,_estimate) in enumerate(views):
        budget()
        tail=remaining+sum(x[-1] for x in views[ix+1:])
        q=plan['parents'][alias]; ck=ROOT/q['path']; color='RGB'; fp=None
        if pack=='yolo':
            c.WEIGHTS[alias]=(Path(q['path']),q['sha256'])
            c.HOLDOUT_CHANNELS[name]=c.Channel(alias,sz,flip,grid)
            class Watch(list):
                def __iter__(self):return watching(super().__iter__(),name,tail)
            c.inputs=lambda scope,dd: (Watch(images),imsha) if scope=='holdout' and dd==ds else (_ for _ in ()).throw(ValueError('forbidden scope'))
            c.collect_channel('holdout',name,ds,out,'0',None)
            info=read(out/'candidates'/f'{name}.json')
            if info['checkpoint_sha256']!=q['sha256'] or info['image_count']!=600 or info['image_list_sha256']!=imsha:
                raise ValueError('YOLO candidate writer identity mismatch')
            torch.cuda.empty_cache()
            continue
        elif pack=='rt':
            from ultralytics import RTDETR
            from r7_rtdetr import PREDICT,candidate_box
            model=RTDETR(str(ck))
            if model.names!=dict(enumerate(classes)):raise ValueError('RT class order')
            interface=dict(precision='FP32',options=PREDICT,nms=False,topk=300)
            rows={}
            for i in watching(images,name,tail):
                r=model.predict(str(i),device='0',save=False,verbose=False,**PREDICT)[0]
                if Path(r.path).stem!=i.stem:raise ValueError('RT input path drift')
                rows[i.stem]=[[b.category,*b.xywh,b.confidence] for k,xy,s in zip(r.boxes.cls.tolist(),r.boxes.xyxyn.tolist(),r.boxes.conf.tolist())
                      if (b:=candidate_box(int(k),xy,s)) is not None]
        elif pack=='c4':
            from PIL import Image
            from research.r43_production.native_runtime import infer
            spec=importlib.util.spec_from_file_location('c4_exact_full_parent',PRODSRC/'c4_full.py')
            mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
            model,post,fp=mod.load_model(C4SRC/'source',ROOT/q['config'],ck,{'ema_updates':14986})
            if fp!=q['ema_sha256']:raise ValueError('C4 official EMA continuity')
            interface=dict(precision='FP32 no TF32',resize='PIL RGB square1024 unit range',topk=300,nms=False,ema_updates=14986)
            rows={}
            for i in watching(images,name,tail):
                with Image.open(i) as im: rows[i.stem]=infer(model,post,im)
        elif pack=='rf':
            from PIL import Image
            from rfdetr import RFDETR
            from rfdetr.config import TrainConfig
            from rfdetr.training import RFDETRDataModule
            from r12_rf_export_recovery import convert_detections
            effective=read(ROOT/q['config'])
            saved=torch.load(ck,map_location='cpu',weights_only=False,mmap=True)
            if saved['epoch']!=49 or saved['rf_recipe']['id']!=effective['recipe']['id'] or saved['rf_counts']['ema_updates']!=6241:
                raise ValueError('wrong RF Medium Full50 terminal identity')
            if saved['rf_counts']['successful_optimizer_updates']!=6241:raise ValueError('RF clock differs')
            ema=saved['callbacks']['SuccessfulEMA']['average_model_state_dict']
            active={k.removeprefix('module.model.'):v for k,v in ema.items() if k.startswith('module.model.')}
            model=RFDETR.from_checkpoint(ck,trust_checkpoint=True,device='cuda')
            net=model.model.model; net.load_state_dict(active,strict=True)
            finger=sha256()
            for k,v in net.state_dict().items():
                x=v.cpu()
                if not torch.equal(x,active[k].to(dtype=v.dtype)):raise ValueError('RF EMA loaded bytes differ')
                finger.update(k.encode());finger.update(x.contiguous().numpy().tobytes())
            fp=finger.hexdigest();del saved,active,ema
            if fp!=q['ema_sha256'] or list(model.class_names)!=list(classes) or list(model.class_names)!=effective['train']['class_names']:
                raise ValueError('RF EMA fingerprint/class order')
            mc=model.model_config.model_dump(mode='json')
            if any(mc[k]!=effective['model'][k] for k in ('encoder','num_classes','resolution','positional_encoding_size','num_select')):
                raise ValueError('RF architecture differs')
            net.to('cuda').eval()
            # Original RF val loader with labels deliberately absent. Official COCO map:
            # r11_deim.coco_document numbers the same frozen classes 0..11.
            lay=out/'rf-layout'; doc=dict(images=[],annotations=[],categories=[dict(id=i,name=k) for i,k in enumerate(classes)])
            for index,im_p in enumerate(images,1):
                with Image.open(im_p) as im: w,h=im.size
                doc['images'].append(dict(id=index,file_name=str(im_p.resolve()),width=w,height=h))
            for split in ('train','valid'):
                (lay/split).mkdir(parents=True)
                atomic(lay/split/'_annotations.coco.json',doc)
            module=RFDETRDataModule(model.model_config,TrainConfig(**dict(effective['train'],
                   dataset_dir=str(lay),num_workers=0,eval_batch_size=1)))
            module.setup('validate')
            loader=module.val_dataloader()
            lookup={s['id']:s for s in doc['images']}
            interface=dict(precision='native FP16 autocast',resize='official PIL RGB 1024 aspect/padding mask',
                           topk=300,nms=False,ema_updates=6241, labels_present=False)
            rows={}
            for samples,targets in watching(loader,name,tail):
                row=lookup[int(targets[0]['image_id'].item())]
                w,h=row['width'],row['height']
                if len(targets[0]['labels']) or targets[0]['orig_size'].tolist()!=[h,w]:
                    raise ValueError('RF loader labels or width/height drift')
                sizes=torch.stack([x['orig_size'] for x in targets]).to('cuda')
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                    post=model.model.postprocess(net(samples.to('cuda')),sizes)[0]
                det=SimpleNamespace(xyxy=post['boxes'].float().cpu().numpy(),confidence=post['scores'].float().cpu().numpy(),class_id=post['labels'].cpu().numpy())
                rows[Path(row['file_name']).stem]=[[b.category,*b.xywh,b.confidence] for b in convert_detections(det,w,h)]
        else:raise ValueError('nonfrozen pack')
        if list(rows)!=[i.stem for i in images]:raise ValueError('Full native row order drift')
        if any(len(b)>300 for b in rows.values()):raise ValueError('native cap differs')
        dump_bank(out/name,rows,scope='H600',bank=name,image_list_sha256=imsha,
                  checkpoint_sha256=q['sha256'],loaded_ema_sha256=fp,contract=interface,
                  cuda_reserved_bytes=torch.cuda.max_memory_reserved())
        budget()

def main():
    dc=read(P)
    a=sys.argv[1:]
    if a==['--cpu-preflight']:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('must be CUDA hidden')
        pin(dc); rt={}
        for k in ('yolo','rt','rf','c4'):
            z=launch_child('probe',k);rt[k]=json.loads(z.stdout)
        print(json.dumps(dict(status='CPU_PRECHECK_ONLY',images=600,runtime=rt,checkpoint_hashes_verified=True,cuda_enabled=False),indent=2))
    elif len(a)==2 and a[0]=='probe':
        print(json.dumps(shape_metadata(dc,a[1])[-1]))
    elif len(a)==5 and a[0]=='worker':
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise ValueError('exact CUDA visibility')
        worker(a[1],*map(float,a[2:]))
    elif len(a)==3 and a[0]=='--export':
        deadline=float(a[2]); out=Path(a[1]).resolve()
        if out!=BASE/'exports' or out.exists() or not os.environ.get('INVOCATION_ID'):
            raise ValueError('nonisolated wrong run')
        verify(BASE/'cpu-preflight.json',os.environ['CLEAN1400_CPU_PREFLIGHT_SHA256'])
        pin(dc)
        out.mkdir(mode=0o700)
        for i,k in enumerate(('yolo','rt','rf','c4')):
            tail=sum(v[-1] for v in dc['views'][3 if k=='yolo' else i+3:])
            if monotonic()>=deadline or cpu(True)>1200:raise ValueError('time exhausted')
            launch_child('worker',k,deadline,cpu(True),tail)
        receipts=[]
        for name,alias,*_ in dc['views']:
            p=out/'candidates'/f'{name}.json' if alias in ('r0','b2long') else out/name/'report.json'
            q=read(p)
            if q['checkpoint_sha256']!=dc['parents'][alias]['sha256'] or q['image_list_sha256']!=dc['relative_image_list_sha256']:
                raise ValueError('final metadata mismatch')
            receipts.append(dict(view=name,sidecar_sha256=digest(p),candidate_sha256=q['candidate_sha256']))
        atomic(out/'complete.json',dict(status='SEALED_SIX_MISSING_FULL_H600_BANKS',views=receipts,
            cpu_s=cpu(True),systemd_invocation=os.environ['INVOCATION_ID'],scored=False,test1000_read=False))
    else:raise ValueError('unknown mode')

if __name__=='__main__':main()
