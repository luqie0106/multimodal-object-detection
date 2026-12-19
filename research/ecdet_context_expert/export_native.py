"""Native d8752b75 forward, no GT; independent immutable 30-image raw/NMS chunks."""
import gzip,json,os,sys,time,uuid
from pathlib import Path, PurePosixPath

from checkpoint import publish,sha,syncdir
from fit import ARM,CFG,ORIG_SOURCE,SCRIPTS,contract
from preflight import ANN,ANN_SHA,H600,H600_SHA,read_exact

# Existing official H600 image metadata, not labels or predictions.
IMAGES='runs/research/astra-codino-swinl-train1400-20261218a/h600-images-only.json'
IMAGES_SHA='25ae90124ff7b9f7b794fb091f2a3c9aa35ddcec39c391f603f30f0c6692c589'



def images(root):
    z=json.loads(read_exact(root/IMAGES,IMAGES_SHA))['images']
    manifest={PurePosixPath(x.strip().replace('\\','/')).stem for x in read_exact(root/H600,H600_SHA).decode('utf-8-sig').splitlines() if x.strip()}
    assert len(z)==len(manifest)==len({x['id'] for x in z})==600
    assert {Path(x['file_name']).stem for x in z}==manifest
    assert all(Path(x['file_name']).name==x['file_name'] and x['width']>0 and x['height']>0 for x in z)
    return sorted(z,key=lambda x:x['id'])


def gzip_commit(path,x):
    temp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.part')
    try:
        with temp.open('xb') as raw:
            with gzip.GzipFile(fileobj=raw,mode='wb',compresslevel=1,mtime=0) as f:
                f.write(json.dumps(x,separators=(',',':'),allow_nan=False).encode())
            raw.flush();os.fsync(raw.fileno())
        os.link(temp,path);syncdir(path.parent)
    finally:temp.unlink(missing_ok=True)


def verify_rows(z,ids):
    assert set(z['raw'])==set(z['native'])=={Path(x['file_name']).stem for x in ids}
    for n,rows in z['raw'].items():
        assert len(rows)<=300 and len(z['native'][n])<=100
        rowset={tuple(r) for r in rows}
        assert all(tuple(r) in rowset for r in z['native'][n])


def load_bank(arm_dir,root):
    receipt=json.loads((arm_dir/'export.json').read_text())
    p=arm_dir/'h600-native.json.gz'
    assert sha(p)==receipt['bank_sha256'] and receipt['images']==600
    with gzip.open(p,'rt') as f:z=json.load(f)
    assert z['checkpoint_sha256']==receipt['checkpoint_sha256']
    verify_rows(z,images(root))
    return z


def export(arm):
    from runtime import ROOT,OUT,gpu_child
    gpu_child(ROOT,OUT)
    assert arm in ARM
    home=OUT/'arms'/arm;d=json.loads((home/'complete.json').read_text())
    assert d['fit_arm']==arm and d['updates']==d['ema']==1400 and d['exit_code']==0
    if (home/'export.json').exists():
        assert load_bank(home,ROOT)['checkpoint_sha256']==d['checkpoint_sha256']
        return
    c=home/'epoch-2.pth'
    assert c.stat().st_size==json.loads((home/'epoch-2.json').read_text())['bytes']
    assert os.path.samestat(c.stat(),(home/'latest.pth').stat())
    assert sha(c)==d['checkpoint_sha256']
    sys.path[:0]=[str(ROOT/ORIG_SOURCE),str(ROOT/SCRIPTS)]
    import torch
    from engine.core import YAMLConfig
    from ecdet_adapter import native_to_rows,nms_top100
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert torch.cuda.get_device_capability(0)==(12,0) and torch.cuda.is_bf16_supported()
    max_res=contract()['proposed_hard_limit']['max_reserved_cuda_bytes']
    torch.cuda.set_per_process_memory_fraction(max_res/torch.cuda.get_device_properties(0).total_memory)
    deadline=float(os.environ['MMD_EXPERT_CUMULATIVE_DEADLINE'])
    def guard():
        assert time.monotonic()+8<deadline and torch.cuda.max_memory_reserved()<=max_res
    g=YAMLConfig(str(ROOT/CFG))
    p=g.postprocessor.cuda().eval(); m=g.model.eval()
    weights=torch.load(c,map_location='cpu',weights_only=True,mmap=True)
    assert weights['next_update']==weights['ema']['updates']==1400 and weights['arm']==arm
    m.load_state_dict(weights['ema']['module'],strict=True);del weights
    m.cuda()
    chunks=home/'export-chunks';chunks.mkdir(mode=0o700,exist_ok=True)
    ims=images(ROOT); raw={};nms={};origin=time.monotonic()
    categories=json.loads(read_exact(ROOT/ANN,ANN_SHA))['categories']
    for j in range(0,600,30):
        guard()
        ids=ims[j:j+30]; path=chunks/f'{j:03d}.json.gz'; proof=chunks/f'{j:03d}.seal.json'
        if path.exists() and not proof.exists():
            # Only sealed prefixes survive as valid inference.
            preserved=path.with_name(path.name+'.unsealed-'+uuid.uuid4().hex)
            os.rename(path,preserved);syncdir(chunks)
        if path.exists():
            q=json.loads(proof.read_text())
            assert q['sha256']==sha(path) and q['checkpoint_sha256']==d['checkpoint_sha256']
            assert q['ids']==[x['id'] for x in ids]
            with gzip.open(path,'rt') as f: rows=json.load(f)
            assert rows['checkpoint_sha256']==d['checkpoint_sha256']
        else:
            ann=chunks/f'{j:03d}-images-only.json'
            cfg=YAMLConfig(str(ROOT/CFG));dc=cfg.yaml_cfg['val_dataloader']['dataset']
            dc['img_folder']=str(ROOT/'datasets/Train2000/visible');dc['ann_file']=str(ann)
            frames=dict(images=ids,annotations=[],categories=categories)
            if not ann.exists():publish(ann,frames)
            else:assert json.loads(ann.read_text())==frames
            loader=cfg.val_dataloader;loader.set_epoch(0)
            assert loader.batch_size==1 and len(loader)==len(ids)
            rows=dict(checkpoint_sha256=d['checkpoint_sha256'],raw={},native={})
            with torch.inference_mode():
                for (xx,ts),im in zip(loader,ids,strict=True):
                    guard()
                    w,h=im['width'],im['height']
                    assert tuple(xx.shape)==(1,3,1024,1024) and ts[0]['image_id'].item()==im['id']
                    assert ts[0]['orig_size'].tolist()==[w,h]
                    with torch.autocast('cuda',dtype=torch.bfloat16):r=m(xx.to('cuda'))
                    out=dict(pred_logits=r['pred_logits'].float(),pred_boxes=r['pred_boxes'].float())
                    assert all(bool(v.isfinite().all()) for v in out.values())
                    native=p(out,torch.tensor([[w,h]],device='cuda',dtype=torch.float32))[0]
                    s=Path(im['file_name']).stem; q=native_to_rows(native,w,h)
                    rows['raw'][s]=q;rows['native'][s]=nms_top100([a for a in q if a[5]>=.001],torch)
            verify_rows(rows,ids)
            gzip_commit(path,rows)
            publish(proof,dict(sha256=sha(path),checkpoint_sha256=d['checkpoint_sha256'],ids=[x['id'] for x in ids]))
            del loader
        verify_rows(rows,ids);raw.update(rows['raw']);nms.update(rows['native'])
        print('native_export',arm,len(raw),round(time.monotonic()-origin,1),flush=True)
    bank=home/'h600-native.json.gz';merged=dict(checkpoint_sha256=d['checkpoint_sha256'],raw=raw,native=nms)
    if not bank.exists():gzip_commit(bank,merged)
    else:
        with gzip.open(bank,'rt') as f:assert json.load(f)==merged
    publish(home/'export.json',dict(checkpoint_sha256=d['checkpoint_sha256'],bank_sha256=sha(bank),images=len(raw),
          raw_rows=sum(map(len,raw.values())),native_rows=sum(map(len,nms.values())),
          torch_cuda_reserved_peak=torch.cuda.max_memory_reserved(),wall_s=time.monotonic()-origin,
          bf16_fp32_post=True,open_annotations=False,test1000=False))
if __name__=='__main__':export(sys.argv[1])
