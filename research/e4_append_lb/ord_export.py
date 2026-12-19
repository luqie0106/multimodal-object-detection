"""Single authorized ORD E2 inference-only production source. No learning."""
import argparse
import fcntl
import os
from pathlib import Path, PurePosixPath
import re
import sys
import time
from append_s0 import (ROOT, RES, P, CHECKPOINT, TEST_ID, DIMS, LIM, HARD_UNIX,
                       approved, checked, ensure, gz, put, read, sha)

SRC=ROOT/'runs/research/ecdet_x_migration_20261209'
CFG=SRC/'config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml'
ORIG=SRC/'source-guarded-04/ecdetseg'
SCRIPTS=SRC/'formal-scripts-07'
CFG_SHA='463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0'
ADAPTER_SHA='3f9b4b2bdaecb624041c4bdaae47bd84720e56397d80d6cc49cf31f17c9fa3a7'
ANN_SHA='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
E2_H600_SHA='92173fb09ed4e8c794cd68669a717b54742292c1a2f72045b5b3b922353db992'
BASE_EX=ROOT/'runs/research/ecdet-x-context-paired-20261219a-r1/source/export_native.py'
BASE_EX_SHA='78cb998eb59928ccd3fac4bd3447782fa6bcd41bda11492d26c0d3f69e7d880c'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'


def official_visible_rows(allow,dims):
    # The hash-pinned official manifest contains paths relative to Test1000,
    # including the visible/ segment; validate without flattening or rewriting.
    names=allow['official_visible_ids'];files=allow['files']
    ensure(isinstance(names,list) and len(names)==1000 and isinstance(files,dict)
           and isinstance(dims,dict),'fixed official Test1000 manifest schema/count')
    def canonical(n):
        if not isinstance(n,str) or any(ord(c)<32 or ord(c)==127 or c=='\\' for c in n):
            return False
        p=PurePosixPath(n)
        return p.as_posix()==n and p.parts==('visible',p.name) and p.suffix in ('.jpg','.png')
    ensure(all(canonical(n) for n in names),'exact canonical visible/ official file paths')
    stems=[PurePosixPath(n).stem for n in names]
    ensure(len(set(stems))==1000 and set(stems)==set(dims),'fixed official image identities and dimensions')
    for n,s in zip(names,stems,strict=True):
        q=files.get(n);d=dims[s]
        ensure(isinstance(q,dict) and type(q.get('bytes')) is int and q['bytes']>0
               and isinstance(q.get('sha256'),str) and re.fullmatch('[0-9a-f]{64}',q['sha256']) is not None
               and isinstance(d,list) and len(d)==2 and all(type(x) is int and x>0 for x in d),
               'official visible file certificate and dimensions')
    return [dict(id=i+1,file_name=n,width=dims[s][0],height=dims[s][1])
            for i,(n,s) in enumerate(zip(names,stems,strict=True))]

def run(a):
    z=approved(a.permit,a.permit_sha)
    begin=time.monotonic()
    ensure(z['code_sha256']['ord_export.py']==sha(Path(__file__)) and a.permit==RES/'authorized.json' and
        os.environ.get('CUDA_VISIBLE_DEVICES')=='0','same reviewed compute launcher only')
    fd=int(os.environ['MMD_GPU_LOCK_FD']); pid=int(os.environ['MMD_E4_APPEND_PARENT_PID'])
    ensure(os.path.samefile(f'/proc/{pid}/fd/{fd}',LOCK),'actual original GPU lease')
    with LOCK.open('rb') as lk:
        try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise ValueError('GPU lease missing')
    expiry=float(os.environ['MMD_E4_APPEND_DET_DEADLINE'])
    ensure(15<expiry-begin<=min(LIM['det_gpu_s'],HARD_UNIX-time.time()-1),'single measured ORD export budget')
    done=RES/'ord-test-sealed.json'
    ensure(not done.exists() and not (RES/'ord-test-native300.json.gz').exists(),'no second Test1000 export')
    r=read(P/'complete.json');e=read(P/'export.json')
    ensure(r['checkpoint_sha256']==e['checkpoint_sha256']==CHECKPOINT and r['fit_arm']=='ORDINARY' and
       r['exit_code']==0 and r['ema']==r['updates']==1400 and e['images']==600 and e['bank_sha256']==E2_H600_SHA
       and e['bf16_fp32_post'] and e['open_annotations'] is False and e['test1000'] is False,
       'only the E4 historical ORD E2 frozen endpoint')
    cp=checked(P/'epoch-2.pth',CHECKPOINT)
    allow=read(checked(ROOT/'runs/data/mmd-test1000-identity/identity.json',TEST_ID))
    dims=read(checked(ROOT/'runs/production/full-inference-20261213a/ECDetFull/report.json',DIMS))['dimensions']
    ids=official_visible_rows(allow,dims)
    stems=[PurePosixPath(im['file_name']).stem for im in ids]
    categories=read(checked(ROOT/'runs/data/mmd-r11-coco/train.json',ANN_SHA))['categories']
    ensure(len(categories)==12,'original official category mapping')
    ann=RES/'test-images-only.json'
    put(ann,dict(images=ids,annotations=[],categories=categories))
    checked(CFG,CFG_SHA);checked(SCRIPTS/'ecdet_adapter.py',ADAPTER_SHA);checked(BASE_EX,BASE_EX_SHA)
    sys.path[:0]=[str(ORIG),str(SCRIPTS)]
    import torch
    from engine.core import YAMLConfig
    from ecdet_adapter import native_to_rows
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    ensure(torch.cuda.get_device_capability(0)==(12,0) and torch.cuda.is_bf16_supported(),'same RTX5050/BF16 native device')
    cfg=YAMLConfig(str(CFG)); m=cfg.model.eval(); p=cfg.postprocessor.cuda().eval()
    w=torch.load(cp,map_location='cpu',mmap=True,weights_only=True)
    ensure(w['arm']=='ORDINARY' and w['next_update']==w['ema']['updates']==1400,'unaltered final EMA')
    m.load_state_dict(w['ema']['module'],strict=True);del w
    m.cuda()
    z=cfg.yaml_cfg['val_dataloader']['dataset'];z['img_folder']=str(ROOT/'datasets/Test1000');z['ann_file']=str(ann)
    loader=cfg.val_dataloader;loader.set_epoch(0)
    ensure(loader.batch_size==1 and len(loader)==1000,'no TTA, no different batch/dataset, 1000 exactly')
    out={};t0=time.monotonic();warning=False
    with torch.inference_mode():
        for i,((xx,ts),im) in enumerate(zip(loader,ids,strict=True),1):
            ensure(time.monotonic()+6<expiry and time.time()+6<HARD_UNIX,'real 3-minute detector lease cutoff')
            file=(ROOT/'datasets/Test1000'/im['file_name'])
            cert=allow['files'][im['file_name']]
            ensure(file.stat().st_size==cert['bytes'] and sha(file)==cert['sha256'],'same official Test1000 input asset')
            w,h=im['width'],im['height']
            ensure(tuple(xx.shape)==(1,3,1024,1024) and ts[0]['image_id'].item()==im['id'] and
                   ts[0]['orig_size'].tolist()==[w,h],'original exact preprocess, resize and row identity')
            with torch.autocast('cuda',dtype=torch.bfloat16):x=m(xx.cuda())
            x=dict(pred_logits=x['pred_logits'].float(),pred_boxes=x['pred_boxes'].float())
            ensure(all(bool(v.isfinite().all()) for v in x.values()),'native postprocessor cannot receive nonfinite tensor')
            d=p(x,torch.tensor([[w,h]],device='cuda',dtype=torch.float32))[0]
            qq=native_to_rows(d,w,h)
            ensure(0<len(qq)<=300 and all(len(r)==6 and 0<=r[0]<12 for r in qq),'same original 12-class raw300 rows')
            out[Path(im['file_name']).stem]=qq
            mem=torch.cuda.max_memory_reserved()
            if mem>LIM['reserved'] and not warning:
                warning=True;print('WARN_RESERVED_TELEMETRY_ONLY',mem,flush=True)
            if i==32:
                torch.cuda.synchronize()
                elapsed=time.monotonic()-t0
                est=1.20*elapsed*968/32+8
                put(RES/'ord-prefix32.json',dict(images=32,elapsed_s=elapsed,projected_remaining_s=est,
                     checkpoint_sha256=CHECKPOINT,passed=est<expiry-time.monotonic()))
                ensure(est<expiry-time.monotonic(),'original full export cannot fit at actual prefix, no dose reduction')
    torch.cuda.synchronize()
    ensure(set(out)==set(stems) and time.monotonic()<expiry,'genuine same native 1000 output')
    path=RES/'ord-test-native300.json.gz'
    gz(path,dict(schema='ORD_E2_TEST1000_BF16_FP32_RAW300',checkpoint_sha256=CHECKPOINT,rows=out))
    ensure(time.monotonic()<expiry and time.time()<HARD_UNIX,'production seal cannot exceed detector hard deadline')
    put(done,dict(outcome='ORD_E2_SINGLE_NATIVE_TEST1000_EXPORT',checkpoint_sha256=CHECKPOINT,images=len(out),
           split='Test1000',test_image_identity_sha256=TEST_ID,labels_read=False,bank_sha256=sha(path),
           permit_sha256=a.permit_sha,bf16_fp32_post=True,max_reserved_bytes=torch.cuda.max_memory_reserved(),
           reserve_warning_only=warning,elapsed_s=time.monotonic()-begin,training=False,autonomous_submit=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('permit',type=Path);p.add_argument('permit_sha')
    run(p.parse_args())
