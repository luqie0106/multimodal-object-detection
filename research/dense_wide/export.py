"""W native H600 bank; no GT here, no production path."""
import argparse, gzip, hashlib, json, os, sys, time
from pathlib import Path,PurePosixPath
from fit import RUN,PLAN,legacy,guarded,config,cpu_import_check
from geometry import HW,exact,sha,verify_layout,verify_batch,decoded
from rolling import publish,fsync_dir

IM='runs/research/astra-codino-swinl-train1400-20261218a/h600-images-only.json'
IM_SHA='25ae90124ff7b9f7b794fb091f2a3c9aa35ddcec39c391f603f30f0c6692c589'
H600='.e02-split/multimodal_val_30.txt'
H600_SHA='eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa'

def images():
    ims=json.loads(exact(RUN/IM,IM_SHA).read_bytes())['images']
    ids={PurePosixPath(x.strip().replace('\\','/')).stem for x in
         exact(RUN/H600,H600_SHA).read_text(encoding='utf-8-sig').splitlines() if x.strip()}
    assert len(ims)==600==len({a['id'] for a in ims})==len(ids)
    assert {Path(a['file_name']).stem for a in ims}==ids
    assert all(Path(a['file_name']).name==a['file_name'] and a['width']>0 and a['height']>0 for a in ims)
    return sorted(ims,key=lambda a:a['id'])

def packed(path,obj):
    tmp=path.with_suffix('.chunk-pending')
    with tmp.open('xb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',compresslevel=1,mtime=0) as g:
            g.write(json.dumps(obj,separators=(',',':'),allow_nan=False).encode())
        f.flush();os.fsync(f.fileno())
    os.link(tmp,path);tmp.unlink();fsync_dir(path.parent)

def verify(z,ids):
    assert set(z['raw'])==set(z['native'])=={Path(x['file_name']).stem for x in ids}
    for k,r in z['raw'].items():
        assert len(r)<=300 and len(z['native'][k])<=100
        assert {tuple(x) for x in z['native'][k]}<={tuple(x) for x in r}

def export(permit,out):
    assert out.is_absolute() and out.parent.is_relative_to(RUN/'runs/research')
    remain=guarded(permit,out,'export')
    terminal=json.loads((out/'fit-terminal.json').read_bytes())
    assert terminal['outcome']=='COMPLETE_FROZEN_WIDE_FIT' and terminal['exit_code']==0
    d=terminal['checkpoint'];assert d['next_update']==PLAN['steps']
    cp=exact(out/'checkpoints'/d['path'],d['sha256'])
    _,origin=legacy()
    import torch
    from ecdet_adapter import native_to_rows,nms_top100
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert (torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(12,0)
            and torch.cuda.is_bf16_supported() and '5050' in torch.cuda.get_device_name(0))
    cap=int(PLAN['max_reserved_gib']*(1<<30))
    torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory)
    c=config(origin,out); m=c.model; verify_layout(m)
    cfg_digest=hashlib.sha256(json.dumps(c.yaml_cfg,sort_keys=True,default=str,separators=(',',':')).encode()).hexdigest()
    assert cfg_digest==terminal['config_sha256']
    weight=torch.load(cp,map_location='cpu',mmap=True,weights_only=True)
    assert weight['ema']['updates']==PLAN['steps']
    m.load_state_dict(weight['ema']['module'],strict=True);del weight
    m.cuda().eval();post=c.postprocessor.cuda().eval()
    ims=images()
    # Annotations for native export are empty; only class metadata from Train1400 is needed.
    labs=json.loads(exact(Path(c.yaml_cfg['train_dataloader']['dataset']['ann_file']),
                    PLAN['train_annotation_sha256']).read_bytes())['categories']
    assert len(labs)==12
    dest=out/'h600';dest.mkdir(mode=0o700,exist_ok=True)
    merged=dict(checkpoint_sha256=d['sha256'],canvas=list(HW),raw={},native={})
    for start in range(0,600,30):
        remain(8);ids=ims[start:start+30]
        p=dest/f'{start:03d}.json.gz';j=dest/f'{start:03d}.seal.json'
        if p.exists() or j.exists():
            assert p.is_file() and j.is_file(),'unsealed chunk retained, no automatic duplicate work'
            v=json.loads(j.read_bytes());exact(p,v['sha256'])
            assert v['ids']==[a['id'] for a in ids] and v['checkpoint_sha256']==d['sha256']
            with gzip.open(p,'rt') as f:r=json.load(f)
        else:
            ann=dest/f'{start:03d}-images-only.json';v=dict(images=ids,annotations=[],categories=labs)
            if ann.exists():assert json.loads(ann.read_bytes())==v
            else:publish(ann,v)
            cv=config(origin,dest)
            entry=cv.yaml_cfg['val_dataloader']['dataset']
            entry['img_folder']=str(RUN/'datasets/Train2000/visible');entry['ann_file']=str(ann)
            loader=cv.val_dataloader;loader.set_epoch(0)
            assert len(loader)==len(ids) and loader.batch_size==1
            r=dict(checkpoint_sha256=d['sha256'],canvas=list(HW),raw={},native={})
            with torch.inference_mode():
                for (x,targets),im in zip(loader,ids,strict=True):
                    remain(8);verify_batch(x,targets)
                    w,h=im['width'],im['height']
                    assert targets[0]['orig_size'].tolist()==[w,h] and targets[0]['image_id'].item()==im['id']
                    s=Path(im['file_name']).stem
                    box=decoded(torch,m,post,x,(w,h),'cuda')
                    r['raw'][s]=native_to_rows(box,w,h)
                    r['native'][s]=nms_top100([q for q in r['raw'][s] if q[5]>=.001],torch)
                    assert torch.cuda.max_memory_reserved()<=cap
            verify(r,ids);packed(p,r)
            publish(j,dict(checkpoint_sha256=d['sha256'],ids=[a['id'] for a in ids],sha256=sha(p)))
        verify(r,ids)
        assert r['checkpoint_sha256']==d['sha256'] and r['canvas']==list(HW)
        merged['raw'].update(r['raw']);merged['native'].update(r['native'])
    verify(merged,ims)
    p=dest/'native_candidates.json.gz'
    if not p.exists():packed(p,merged)
    else:
        with gzip.open(p,'rt') as f:assert json.load(f)==merged
    publish(dest/'seal.json',dict(outcome='COMPLETE_WIDE_NATIVE_H600_BANK',sha256=sha(p),images=600,
        terminal_parent_sha256=sha(out/'fit-terminal.json'),checkpoint_sha256=d['sha256'],
        canvas=list(HW),raw_rows=sum(map(len,merged['raw'].values())),native_rows=sum(map(len,merged['native'].values())),
        reserved_bytes=torch.cuda.max_memory_reserved(),h600_labels_opened=False,test1000_read=False))
if __name__=='__main__':
    if sys.argv[1:]==['--cpu-import-check']:
        cpu_import_check('export');raise SystemExit(0)
    p=argparse.ArgumentParser();p.add_argument('--permit',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();export(a.permit,a.out)
