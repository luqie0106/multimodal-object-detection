"""R29 original-pixel crop inference. GPU entry requires explicit authorization.

Preflight builds/loads the parent on CPU and verifies exact official preprocessing;
it never runs a detector forward or queries CUDA/MPS. Crop inference reads a frozen
label-free plan; only full-image control parity uses existing parent predictions.
"""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from PIL import Image
import numpy as np
from r24_data import read, save, sha, unpack, packed
from r29_astra_core import accepted, rejection, box, restore, windows, select_views

CFG = read('r29_astra_protocol.json')
OUT = Path(CFG['output'])


def source_identity():
    files=['r29_astra_protocol.json','r29_astra_core.py','r29_astra_infer.py',
           'r15_deimv2.py','r11_deim.py','r11_deim_runtime.py','r12_deim_transforms.py',
           'r24_data.py','e05_competition_eval.py','r9_cpu/util.py',CFG['recipe']]
    return {p:sha(p) for p in files}


def inputs():
    plan=read(OUT/'plan.json'); diag=read(OUT/'diagnostics.json')
    assert diag['config_sha256']==sha('r29_astra_protocol.json')
    assert diag['plan_sha256']==sha(OUT/'plan.json') and len(plan)==600
    manifest=read(Path(CFG['public_data'])/'manifest.json')
    assert set(plan)==set(manifest['holdout'])
    root=(Path(CFG['data_root'])/'visible').resolve()
    for s,r in plan.items():
        p=Path(r['path']).resolve()
        assert p.parent==root and p.stem==s, 'Only frozen H600 RGB files allowed'
        assert r['windows']==windows(r['size'],CFG)
        assert sha(p)==r['sha256'],s
    return plan


def load():
    import torch
    import r15_deimv2 as D
    torch.set_num_threads(CFG['threads'])
    recipe=read(CFG['recipe'])
    a=SimpleNamespace(config=Path(recipe['training_config']),name=recipe['run'])
    p=D.plan(a); D.runtime(p)
    ckpath=(Path('runs/rgbdt')/recipe['run']/'best.pth').resolve()
    assert sha(ckpath)==recipe['deimv2']['checkpoint_sha256']
    ck=D.load_checkpoint(ckpath,D.identity(a,p),p)
    assert ck['last_epoch']+1==recipe['deimv2']['checkpoint_epoch']
    conf=D.configuration(p,ckpath.parent)
    model=conf.model; model.load_state_dict(ck['ema']['module'],strict=True)
    fp=hashlib.sha256()
    for key,value in model.state_dict().items():
        fp.update(key.encode()); fp.update(value.contiguous().numpy().tobytes())
    assert fp.hexdigest()==recipe['deimv2']['loaded_ema_sha256']
    # Keep stored 1024 anchors, including their rounding. Never regenerate at a new scale.
    assert conf.yaml_cfg['eval_spatial_size']==[CFG['input_size']]*2
    from engine.data.transforms import Compose
    ops=deepcopy(conf.yaml_cfg['val_dataloader']['dataset']['transforms']['ops'])
    assert [v['type'] for v in ops]==['Resize','ConvertPILImage','Normalize']
    transform=Compose(ops)
    del ck
    return torch,conf,model.float().eval(),transform,p


def tensor(transform,image,torch):
    # Empty target and no dataset context. No GT boxes enter this path.
    x,_,_=transform(image,{},None)
    x=x.as_subclass(torch.Tensor)
    assert tuple(x.shape)==(3,1024,1024) and x.dtype==torch.float32 and torch.isfinite(x).all()
    return x.unsqueeze(0)


def sample_stems(plan):
    # Hash-based representative selection, forced representation of both native sizes.
    ordered=sorted(plan,key=lambda s:hashlib.sha256(('r29:'+s).encode()).hexdigest())
    selected=[]
    for dims in sorted({tuple(r['size']) for r in plan.values()}):
        selected.append(next(s for s in ordered if tuple(plan[s]['size'])==dims))
    selected += [s for s in ordered if s not in selected][:CFG['smoke_images']-len(selected)]
    return selected


def preflight():
    plan=inputs(); torch,conf,model,transform,p=load(); records=[]
    conf.yaml_cfg['val_dataloader'].update(num_workers=0,persistent_workers=False)
    ds=conf.val_dataloader.dataset
    ids={Path(ds.coco.imgs[i]['file_name']).stem:j for j,i in enumerate(ds.ids)}
    for s in sample_stems(plan):
        with Image.open(plan[s]['path']) as im:
            im=im.convert('RGB')
            x=tensor(transform,im,torch); native,target=ds[ids[s]]
            assert torch.equal(x[0],native) and target['orig_size'].tolist()==plan[s]['size']
            # Exercise all crop tensors; verify integer crop geometry before any GPU forward.
            for win in plan[s]['windows']:
                crop=im.crop(win); xx=tensor(transform,crop,torch)
                assert crop.size==(win[2]-win[0],win[3]-win[1]) and tuple(xx.shape)==(1,3,1024,1024)
        records.append(dict(stem=s,size=plan[s]['size'],tensor_exact=True,crop_tensors=4))
    assert all(v.device.type=='cpu' for v in model.parameters())
    # CPU postprocessor contract: category-major flattened top300 and [width,height] recovery.
    raw=dict(pred_logits=torch.zeros(1,300,12),pred_boxes=torch.full((1,300,4),.25))
    post=conf.postprocessor(raw,torch.tensor([[1200,675]]))[0]
    assert post['boxes'].shape==(300,4) and torch.isfinite(post['boxes']).all()
    assert torch.allclose(post['boxes'][0],torch.tensor([150.,84.375,450.,253.125]))
    save(OUT/'preflight.json',dict(passed=True,cpu_only=True,no_detector_forward=True,records=records,
        source=source_identity(),plan_sha256=sha(OUT/'plan.json'),checkpoint=read(CFG['recipe'])['deimv2'],
        torch=torch.__version__,peak_gpu_bytes=None))
    print('CPU checkpoint, tensor and geometry preflight passed',flush=True)


def encode(post,win,size,local):
    """Retain raw post rows plus rejection counters and accepted normalized rows."""
    w,h=win[2]-win[0],win[3]-win[1]; rows=[]; raw=[]; counts=Counter()
    for xy,cat,score in zip(post['boxes'].tolist(),post['labels'].tolist(),post['scores'].tolist()):
        assert 0<=cat<12 and np.isfinite([*xy,score]).all() and 0<=score<=1
        clipped=np.clip(xy,0,[w,h,w,h]); raw.append([cat,*xy,score])
        if clipped[2]<=clipped[0] or clipped[3]<=clipped[1]: counts['degenerate']+=1; continue
        if local and score<CFG['candidate_floor']: counts['below_floor']+=1; continue
        reason=rejection(clipped,win,size,CFG) if local else None
        if reason: counts[reason]+=1; continue
        b=box(cat,restore(clipped,win,size),score)
        if b is not None: rows.append(b); counts['accepted']+=1
    return dict(raw=raw,accepted=packed({'s':rows})['s'],counts=dict(counts))


def assert_parity(rows,expected,size):
    # Same stored anchors/FP32 pipeline: require native row order, category and tight value parity.
    assert len(rows)==len(expected)
    if not rows: return dict(max_box_px=0.,max_score=0.)
    a=np.asarray(rows); b=np.asarray(expected)
    assert np.array_equal(a[:,0],b[:,0])
    coord=float((abs(a[:,1:5]-b[:,1:5])*np.tile(size,2)).max())
    score=float(abs(a[:,5]-b[:,5]).max())
    assert coord<.01 and score<1e-5,(coord,score)
    return dict(max_box_px=coord,max_score=score,exact=bool(np.array_equal(a,b)))


def inference(phase):
    # Also guard direct Python invocation. No automatic queue/wait or process termination.
    import psutil
    # Windows venv python.exe is a launcher which remains as our immediate parent.
    # Exempt only that exact executable + identical argv, never another Python workload.
    launcher=psutil.Process().parent()
    own={os.getpid()}
    if (launcher and Path(launcher.exe()).resolve()==Path('.r11-envs/deim/Scripts/python.exe').resolve()
            and launcher.cmdline()[1:]==sys.argv):
        own.add(launcher.pid)
    others=[p.pid for p in psutil.process_iter(['name']) if p.pid not in own and (p.info['name'] or '').lower() in ('python.exe','pythonw.exe')]
    assert not others, f'Other Python workload active; serialize with R28: {others}'
    plan=inputs(); pf=read(OUT/'preflight.json')
    assert pf['passed'] and pf['source']==source_identity() and pf['plan_sha256']==sha(OUT/'plan.json')
    folder=OUT/('smoke' if phase=='smoke' else 'inference'); folder.mkdir(parents=True,exist_ok=True)
    if phase=='infer':
        smoke=read(OUT/'smoke/index.json')
        assert smoke['passed'] and smoke['source']==source_identity()
    # A crashed attempt reserves all its remaining budget; manual inspection required, no silent reset.
    budget_path=OUT/'gpu_budget.json'
    budget=read(budget_path) if budget_path.exists() else dict(limit_seconds=CFG['gpu_seconds_limit'],attempts=[])
    assert all(r.get('finished') for r in budget['attempts']), 'Unfinished attempt requires explicit audit'
    used=sum(r['seconds'] for r in budget['attempts']); assert used<CFG['gpu_seconds_limit']
    attempt=dict(id=time.time_ns(),phase=phase,finished=False,seconds=0,source=source_identity())
    budget['attempts'].append(attempt); save(budget_path,budget)
    start=time.monotonic()
    try:
        torch,conf,model,transform,_=load()
        assert torch.cuda.is_available()
        model=model.cuda(); torch.cuda.reset_peak_memory_stats()
        recipe=read(CFG['recipe']); refpath=Path(recipe['reference_report']).parent/'candidates.json.gz'
        assert sha(refpath)==recipe['deimv2']['candidate_sha256']; ref=read(refpath)
        stems=sample_stems(plan) if phase=='smoke' else list(plan)
        shards={}; timing=[]; parity={}
        identity=dict(source=source_identity(),plan_sha256=sha(OUT/'plan.json'))
        for s in stems:
            if time.monotonic()-start+used>=CFG['gpu_seconds_limit']: raise RuntimeError('R29 GPU budget exhausted')
            dest=folder/f'{s}.json.gz'
            if dest.exists():
                old=read(dest); assert old['identity']==identity and old['stem']==s
                assert len(old['views'])==4 and old['full_parity']
                shards[s]=sha(dest); parity[s]=old['full_parity']
                timing.append(dict(stem=s,view=-1,seconds=old['full_seconds'],reused=True))
                timing.extend(dict(stem=s,view=int(i),seconds=v['seconds'],reused=True) for i,v in old['views'].items())
                continue
            r=plan[s]; record=dict(stem=s,identity=identity,views={})
            with Image.open(r['path']) as im:
                im=im.convert('RGB')
                assert select_views(im,unpack({s:ref[s]})[s],CFG)['selected']==r['selected']
                for i,win in [(-1,[0,0,*r['size']]),*enumerate(r['windows'])]:
                    if time.monotonic()-start+used>=CFG['gpu_seconds_limit']: raise RuntimeError('R29 GPU budget exhausted')
                    x=tensor(transform,im if i==-1 else im.crop(win),torch).cuda()
                    sizes=torch.tensor([[win[2]-win[0],win[3]-win[1]]],device='cuda')
                    torch.cuda.synchronize(); t=time.monotonic()
                    with torch.inference_mode():
                        raw=model(x)
                        assert raw['pred_logits'].shape==(1,300,12) and raw['pred_boxes'].shape==(1,300,4)
                        post=conf.postprocessor(raw,sizes)[0]
                    torch.cuda.synchronize(); seconds=time.monotonic()-t
                    output=encode(post,win,r['size'],i!=-1); output['seconds']=seconds
                    timing.append(dict(stem=s,view=i,seconds=seconds))
                    if i==-1:
                        parity[s]=assert_parity(output['accepted'],ref[s],r['size'])
                        record['full_parity']=parity[s]; record['full_seconds']=seconds
                    else: record['views'][str(i)]=output
                    assert torch.cuda.max_memory_reserved()<=CFG['reserved_gib_limit']*2**30
            save(dest,record); shards[s]=sha(dest)
        save(folder/'index.json',dict(passed=True,images=len(shards),shards=shards,source=source_identity(),
            config_sha256=sha('r29_astra_protocol.json'),plan_sha256=sha(OUT/'plan.json'),timing=timing,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            seconds=time.monotonic()-start,phase=phase,parity=parity))
    finally:
        attempt.update(finished=True,seconds=time.monotonic()-start)
        save(budget_path,budget)
    print('R29 '+phase+' completed',flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('phase',choices=['preflight','smoke','infer']); p.add_argument('--authorize-gpu',action='store_true'); a=p.parse_args()
    if a.phase!='preflight' and not a.authorize_gpu: p.error('GPU is not authorized')
    os.environ['CUDA_VISIBLE_DEVICES']='-1' if a.phase=='preflight' else '0'
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='2'
    if a.phase=='preflight': preflight()
    else: inference(a.phase)


if __name__=='__main__': main()
