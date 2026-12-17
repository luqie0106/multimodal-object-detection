"""Locked H600 evaluation for the final H2-DETR M; never starts or enrolls a service."""
from __future__ import annotations
import argparse, gzip, hashlib, json, math, os, re, sys, time
from pathlib import Path

PIN = 'decdc730f7b0a711d5f36fcd1bb0b4713b73b694'
WEIGHT = '31717e75c492b2e9549b5b6e9ee22116fe46815bf5cde8dd7aa1673827b9ea8f'
PARENT = 'a2a07513eed245bfccec1f78270666a8bc8e37a8c3ac2ccabde88490e1ba433b'
STEPS = 23842
TRAIN_SHA = 'c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
VAL_SHA = '0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d'
MAN_SHA = 'eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa'
UPSTREAM_LOCK = 'ed82f25517442476d99467312672894c3210899d5b258d6ff9909d5813aefadc'
SCENE_SHA = '2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'
ENDPOINT = Path('runs/research/astra-h2detr-ema-recovery-20261217a/result/final_ema.pth')
SOURCE = Path('runs/research/astra-h2detr-prep-20261217a/v2-ema')
COCO = Path('runs/data/mmd-r11-coco')
STAGE2 = Path('runs/research/mature-replay-20261217a/stage2-recovery')
POOL_TOTALS = {'P2E2': 38.5, 'P13E2': 42.5}

def sha(p):
    with Path(p).open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
        return h.hexdigest()

def j(p):
    return json.loads(Path(p).read_text())

def put(p, x):
    def encode(v):
        if hasattr(v, 'tolist'):
            return v.tolist()
        raise TypeError(type(v))
    f = p.with_suffix(p.suffix+'.tmp')
    with f.open('x') as h:
        json.dump(x,h,indent=2,allow_nan=False,default=encode)
        h.write('\n');h.flush();os.fsync(h.fileno())
    os.replace(f,p)

def chk(p, expected):
    assert sha(p)==expected, f'identity changed: {p}'
    return p

def dataset_contract(root):
    def images(name, digest, size):
        obj = j(chk(root/COCO/name, digest))
        ids = [v['id'] for v in obj['images']]
        out = {Path(v['file_name']).stem: v for v in obj['images']}
        assert len(ids)==len(set(ids))==len(out)==size
        assert all(Path(v['file_name']).name==v['file_name'] for v in out.values())
        return out
    train, val = images('train.json',TRAIN_SHA,1400), images('val.json',VAL_SHA,600)
    h600 = [Path(x.replace(chr(92),'/')).stem for x in chk(root/'.e02-split/multimodal_val_30.txt',MAN_SHA).read_text().splitlines() if x.strip()]
    assert len(h600)==600 and set(h600)==val.keys() and not(val.keys()&train.keys())
    return train,val,h600

def upstream_spec(root,out,old_lock):
    chk(old_lock,UPSTREAM_LOCK)
    source=(root/SOURCE/'upstream').resolve()
    manifest=j(old_lock)
    assert manifest['source_commit']==PIN
    expected={name:dg for name,dg in manifest['files'].items() if Path(name).suffix in ('.py','.yml','.yaml')}
    assert all(not Path(name).is_absolute() and '..' not in Path(name).parts and re.fullmatch('[0-9a-f]{64}',dg)
               for name,dg in expected.items())
    # Both train and export share these same sealed files, including guarded loss.
    assert expected['engine/h2detr/criterion.py']=='e19a0a42c05750958508181024761dada6205a07b801a329129d9f307a91ff11'
    assert expected['engine/h2detr/matcher.py']=='d73f285dbe7870a6f4131b81412aebb3cf38fab7a0457c6797326f5624494341'
    actual={str(p.relative_to(source)) for p in source.rglob('*') if p.is_file() and p.suffix in ('.py','.yml','.yaml') and '__pycache__' not in p.parts}
    assert actual==set(expected), (sorted(actual-set(expected)), sorted(set(expected)-actual))
    for k,v in expected.items(): chk(source/k,v)
    p=out/'upstream.seal.json';put(p,{'source_commit':PIN,'files':expected})
    return dict(endpoint=str(ENDPOINT),endpoint_sha256=WEIGHT,parent_sha256=PARENT,optimizer_steps=STEPS,
                variant='M',upstream=str(source.relative_to(root)),upstream_manifest=str(p.resolve()),
                upstream_manifest_sha256=sha(p),config='configs/visdrone/h2detr_m_visdrone.yml')

def native_rows(bundle,image,device,modes):
    import torch
    from PIL import Image
    from native import to_rows
    m,p,tf=bundle;sz=torch.ones((1,2),device=device)
    results={}
    with torch.inference_mode():
        for mode in modes:
            flip=mode=='hflip'
            x=tf(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else image)
            r=p(m(x[None].to(device)),sz)[0]
            results[mode]=to_rows(r['labels'].tolist(),r['boxes'].tolist(),r['scores'].tolist(),flip)
    return results

def load(root,spec,device):
    import torch
    from native import load_bundle,SIZE
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    assert SIZE==1024
    ck=torch.load(chk(root/ENDPOINT,WEIGHT),map_location='cpu',weights_only=True,mmap=True)
    assert ck['train_manifest_sha256']==TRAIN_SHA
    del ck
    return load_bundle(root,spec,device)

def smoke(a):
    import torch
    from PIL import Image
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    spec=upstream_spec(a.root,a.out,a.upstream_lock or (a.root/SOURCE/'../v1/upstream-manifest.json'))
    t=time.monotonic();c=time.process_time()
    # Constant synthetic pixels can produce only clipped/degenerate boxes; use a
    # frozen training image, not a held-out image, to verify this interface.
    train=j(chk(a.root/COCO/'train.json',TRAIN_SHA))['images']
    base=min((v for v in train if v['id'] in (2,6)),key=lambda v:v['id'])
    assert base['id']==2 and Path(base['file_name']).name==base['file_name']
    with Image.open(a.root/'datasets/Train2000/visible'/base['file_name']) as im:
        assert im.size==(base['width'],base['height'])
        rows=native_rows(load(a.root,spec,'cpu'),im.convert('RGB'),'cpu',('id','hflip'))
    assert all(0<len(v)<=300 for v in rows.values()) and not torch.cuda.is_initialized(), {k:len(v) for k,v in rows.items()}
    put(a.out/'native.spec.json',spec)
    put(a.out/'cpu-smoke.json',dict(ok=True,endpoint_sha256=WEIGHT,spec_sha256=sha(a.out/'native.spec.json'),
        rows={k:len(v) for k,v in rows.items()},training_image_id=base['id'],cuda_initialized=False,wall_s=time.monotonic()-t,cpu_s=time.process_time()-c))

def export(a):
    from PIL import Image
    import fcntl
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    # Producer is invoked only by the original supervisor under an authorized GPU budget.
    assert a.gpu_fd>=0 and a.deadline>time.monotonic() and a.reserved_gib>0
    lock=a.root/'runs/ops/mmd-next-stage-20261209.gpu.lock'
    assert os.path.samestat(os.fstat(a.gpu_fd),lock.stat())
    fcntl.flock(a.gpu_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cp=j(a.out/'cpu-smoke.json'); specp=a.out/'native.spec.json'
    assert cp['ok'] and cp['endpoint_sha256']==WEIGHT
    spec=j(chk(specp,cp['spec_sha256']))
    _, rows, stems=dataset_contract(a.root)
    import torch
    _,total=torch.cuda.mem_get_info()
    cap=a.reserved_gib*(1<<30)
    torch.cuda.set_per_process_memory_fraction(min(1.,cap/total))
    bundle=load(a.root,spec,'cuda')
    t0=time.monotonic();c=time.process_time();pred={}
    source=a.root/'datasets/Train2000/visible'
    for i,s in enumerate(stems,1):
        assert time.monotonic()<a.deadline-5, 'H600 producer budget deadline'
        v=rows[s]
        with Image.open(source/v['file_name']) as im:
            assert im.size==(v['width'],v['height'])
            pred[s]=native_rows(bundle,im.convert('RGB'),'cuda',('id','hflip'))
        assert torch.cuda.max_memory_reserved()<=cap
        if i==32:
            projection=(time.monotonic()-t0)*568/32*1.10+12
            remaining=a.deadline-time.monotonic()
            put(a.out/'admission.json',dict(images=32,projection_seconds=projection,remaining_seconds=remaining,
                                         passed=projection<remaining,peak_reserved=torch.cuda.max_memory_reserved()))
            assert projection<remaining,'H600 export exceeds projected budget'
    q=a.out/'native.json.gz';temp=q.with_suffix('.tmp')
    with gzip.open(temp,'xt') as h:json.dump(pred,h,separators=(',',':'),allow_nan=False)
    with temp.open('rb') as h:os.fsync(h.fileno())
    os.replace(temp,q)
    put(a.out/'native.receipt.json',dict(images=len(pred),train_overlap=0,weights=WEIGHT,steps=STEPS,
        raw_sha256=sha(q),model_source=PIN,manifest_sha256=MAN_SHA,views=['id','hflip'],mode='FP32',
        wall_s=time.monotonic()-t0,cpu_s=time.process_time()-c,reserved_bytes=torch.cuda.max_memory_reserved()))

def replay_probe(a):
    import numpy as np
    from dataclasses import replace
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==1
    sys.path[:0]=[str(a.root/a.stage2),str(a.root)]
    chk(a.root/a.stage2/'core.py','4299242d61acc47a0d83d70710de67942832648a2ad225b1435dc2a9035311d9')
    import core as O
    from r9_cpu.d2_rt_duplicates_lib import nms
    from research.r44_production.fusion import make_pool,pool_features
    from postproc_eval import fuse,submit
    train,val,stems=dataset_contract(a.root)
    assert list(O.stems)==stems or set(O.stems)==set(stems)
    names=[name for name,*_ in O.streams]
    i=names.index('C3')
    receipt={}
    s=O.stems[0]
    for name,total in POOL_TOTALS.items():
        O.switch(name)
        assert names.count('C3')==1 and O.ww[i]==4 and sum(O.ww)==total
        per=[bank[s] for _,bank,_ in O.streams]
        pool,kinds=make_pool(fuse(per,.75,O.ww.tolist()),O.c4[s],O.best[s],total,O.cfg['best_weight'])
        u=np.clip(O.heads[O.fold[s]].predict(pool_features(pool,per[O.ix['R6']],per[O.ix['R7']],kinds,'TransferExpanded')),.001,1.)
        ref=submit(nms([replace(x,confidence=float(np.sqrt(x.confidence*v))) for x,v in zip(pool,u)],.90),0)
        row=lambda b:(b.category,tuple(b.xywh),b.confidence)
        assert list(map(row,ref))==list(map(row,O.refs[name][s])), ('baseline divergence',name,s)
        receipt[name]=dict(rows=len(ref),total_weight=float(sum(O.ww)),slot='C3',weight=float(O.ww[i]))
    put(a.out/'scorer-probe.json',dict(training_images=len(train),held_out_images=len(val),overlap=0,
            exact_ref=receipt,asset_core_sha256=sha(Path(O.__file__)),labels_scored=False,frames_per_pool=1))

def score(a):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert len(os.sched_getaffinity(0))==1, 'archived scorer is fixed single core'
    import numpy as np
    from dataclasses import replace
    train,_,stems=dataset_contract(a.root)
    cp=j(a.out/'native.receipt.json')
    assert cp['images']==600 and cp['train_overlap']==0 and cp['weights']==WEIGHT and cp['steps']==STEPS
    assert cp['views']==['id','hflip'] and cp['manifest_sha256']==MAN_SHA
    with gzip.open(chk(a.out/'native.json.gz',cp['raw_sha256']),'rt') as h: raw=json.load(h)
    assert set(raw)==set(stems)
    sys.path[:0]=[str(a.root/a.stage2),str(a.root)]
    import core as O  # archived Stage 2 loader, including old RPSB env and exact asset checks
    assert Path(O.__file__).resolve()==(a.root/a.stage2/'core.py').resolve()
    chk(Path(O.__file__),'4299242d61acc47a0d83d70710de67942832648a2ad225b1435dc2a9035311d9')
    assert Path.cwd()==a.root and set(O.stems)==set(stems)
    from r9_cpu.d2_rt_duplicates_lib import nms
    from e05_competition_eval import top_predictions
    from research.r44_production.fusion import make_pool,pool_features
    from postproc_eval import fuse,submit
    labels=[name for name,*_ in O.streams]
    assert labels.count('C3')==1 and O.ww[labels.index('C3')]==4
    c3=labels.index('C3')
    for s,r in raw.items():
        assert set(r)=={'id','hflip'}
        for v in r.values():
            assert 0<len(v)<=300 and all(len(x)==6 and all(math.isfinite(u) for u in x) and int(x[0])==x[0]
                                and 0<=x[0]<12 and min(x[3:5])>0 and 0<=x[5]<=1 for x in v),(s,'native schema')
    def bank(modes):
        t=O.E.unpack({s:[b for m in modes for b in raw[s][m]] for s in O.stems})
        return {s:nms([b for b in v if b.confidence>=.001],.70) for s,v in t.items()}
    native=bank(('id',));h2=bank(('id','hflip'))
    arms={'native/id':{s:top_predictions(v) for s,v in native.items()}}
    for name,total in POOL_TOTALS.items():
        O.switch(name);assert sum(O.ww)==total and O.ww[c3]==4 and len(labels)==25
        ref={};alt={}
        for s in O.stems:
            per=[bank[s] for _,bank,_ in O.streams]
            def replay(inputs):
                pool,kinds=make_pool(fuse(inputs,.75,O.ww.tolist()),O.c4[s],O.best[s],total,O.cfg['best_weight'])
                wanted=[inputs[O.ix[k]] for k in ('R6','R7')]
                u=np.clip(O.heads[O.fold[s]].predict(pool_features(pool,*wanted,kinds,'TransferExpanded')),.001,1.)
                ranked=[replace(x,confidence=float(np.sqrt(x.confidence*v))) for x,v in zip(pool,u)]
                return submit(nms(ranked,.90),0)
            ref[s]=replay(per)
            expected=O.refs[name][s]
            row=lambda b:(b.category,tuple(b.xywh),b.confidence)
            assert list(map(row,ref[s]))==list(map(row,expected)),('baseline divergence',name,s)
            per[c3]=h2[s]
            alt[s]=replay(per)
        arms[name+'/REF']=ref
        arms[name+'/H2-in-C3']=alt
    # Labels and diagnostics occur only after the fixed model and all geometric outputs are materialized.
    import pickle
    p=a.out/'sealed-arms.pkl';tmp=p.with_suffix('.tmp')
    with tmp.open('xb') as h:pickle.dump(arms,h,protocol=5);h.flush();os.fsync(h.fileno())
    os.replace(tmp,p)
    S,gt,ws,cnt,keys=O.evaluation()
    scenes=j(chk(a.root/'runs/val/mmd-r4a-scene-reviewed.json',SCENE_SHA))['scene_groups']
    train_scenes={str(scenes[s]) for s in train};fresh=np.array([int(str(scenes[s]) not in train_scenes) for s in O.stems])
    assert 0<fresh.sum()<600
    ws=np.vstack((ws,fresh))
    z={k:S.assess_arm(v,gt,O.stems,ws,cnt,keys,None,k) for k,v in arms.items()}
    summary={k:{"mAP_and_AP50_to_AP95":v['ap'][0],"train_scene_disjoint_ap":v['ap'][-1],
                "per_class":np.asarray(v['per_class']).mean(1),
                "rows":int(v['lengths'].sum())} for k,v in z.items()}
    contrast={}
    for name in POOL_TOTALS:
        r,v=(z[name+'/'+k] for k in ('REF','H2-in-C3'))
        d=v['ap']-r['ap']; old=r['winners']>=0; new=v['winners']>=0
        contrast[name]=dict(delta=d[0],paired_scene_ci95=np.quantile(d[1:601],[.025,.975],axis=0),
                folds=d[601:606],new=(new&~old).sum(0),lost=(old&~new).sum(0),train_scene_disjoint_delta=d[-1])
    put(a.out/'metrics.json',dict(outcome='FORMAL_COMPLETE',weights=WEIGHT,stems=600,train_image_overlap=0,
        train_scene_disjoint_images=int(fresh.sum()),candidate_sha256=cp['raw_sha256'],arms_sha256=sha(p),
        exact_REF_images={k:600 for k in POOL_TOTALS},base=('WBF75','real fold-specific RealCredit 32','TransferExpanded',
           'NMS90','Top100','S0 without SAM/Agree20/HS'),stats=summary,contrast=contrast))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('smoke','replay-probe','export','score'))
    p.add_argument('--root',type=Path,default=Path('/home/luqie/projects/mmd'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--upstream-lock',type=Path)
    p.add_argument('--stage2',type=Path,default=STAGE2)
    p.add_argument('--gpu-fd',type=int,default=-1)
    p.add_argument('--reserved-gib',type=float,default=0)
    p.add_argument('--deadline',type=float,default=0)
    a=p.parse_args();assert __debug__
    a.root=a.root.resolve();a.out=a.out.resolve()
    if a.phase=='smoke':
        a.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    else:
        assert a.out.is_dir()
    {'smoke':smoke,'replay-probe':replay_probe,'export':export,'score':score}[a.phase](a)
if __name__=='__main__':main()
