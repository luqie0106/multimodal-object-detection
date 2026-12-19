"""Preparable export entry: actual E20/E30/E40/E50, native100/raw300 in one H600 forward."""
import argparse
import fcntl
import gzip
import json
import os
from pathlib import Path
import time

from b50_guard import B, ROOT, INITIAL, GPU_LOCK, B_KERNEL, check, read, sha, use_original
from b50_continue import tick

LR_AUTH='Sentinel_47898b6db79c8191aedd2854f9e226e9'
PRESERVED_SCORER='22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2'
PRESERVED_TRUTH='3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d'
TRUTH=ROOT/'runs/val/mmd-r9b/joint-v1/truth.json.gz'
H=ROOT/B.relative_to(ROOT)/'h-images-only.json'
R=int(7.35*(1<<30))


def approved(p,pin):
    d=read(check(p,pin))
    if d['authorization']!=LR_AUTH or d['scope']!='B50_LOCKED_MILESTONE_1_H600_FORWARD_DUAL':
        raise ValueError('separate frozen H600 milestone required')
    if d['epoch']!=20 or d['updates']!=700*d['epoch'] or not 0<d['gpu_seconds']<=720:
        raise ValueError('cannot re-export E10 or broaden any planned milestone')
    if not os.environ.get('INVOCATION_ID'):
        raise ValueError('persistent isolated phase required')
    return d


def launch(a,p):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise ValueError('explicit CUDA phase')
    fd=int(os.environ['MMD_TRANSFER_DISPATCH_FD']);pid=int(os.environ['MMD_TRANSFER_DISPATCH_PID'])
    if not os.path.samefile(f'/proc/{pid}/fd/{fd}',GPU_LOCK):
        raise ValueError('same original GPU lease required')
    with GPU_LOCK.open('r') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise ValueError('queue lease absent')
    t=time.monotonic(); deadline=float(os.environ['MMD_TRANSFER_DEADLINE'])
    if not 10<deadline-t<=p['gpu_seconds']:raise TimeoutError('milestone 12-minute hard admission')
    if a.out.exists():raise FileExistsError('no repeat H600 inference')
    cog=Path(p['epoch_directory']).resolve(strict=True)
    if not cog.is_relative_to(ROOT/'runs/research') or cog.is_relative_to(B):raise ValueError('invalid milestone path')
    witness=read(check(cog.parent.parent/'independent-e20-readback.json',p['independent_reader_sha256']))
    if (witness['outcome']!='E20_INDEPENDENT_REAL_CPU_MODEL_AND_STATE_PASS'
        or witness['manifest_sha256']!=p['checkpoint_pair_sha256']):
        raise ValueError('reader witness required even for direct child launch')
    rec=read(check(cog/'manifest.json',p['checkpoint_pair_sha256']))
    if rec['completed_epoch']!=p['epoch'] or rec['updates']!=p['updates']:
        raise ValueError('milestone identity differs')
    check(cog/'native.pth',rec['pth_sha256'])
    if (cog/'resume-full.ckpt').stat().st_size!=rec['ckpt_bytes']:
        raise ValueError('sealed complete restart missing')
    if check(H,p['h600_manifest_sha256'])!=H:raise ValueError('original H600 image order only')
    ft,rb,tp,rs=use_original()
    import torch
    import cv2
    import sys
    for k,n in (('cubin','msda-sm120.cubin'),('shim','fused_msda.py'),('manifest','native-build.json')):
        check(ft.KERNEL/n,ft.KERNEL_SHA[k])
    if ft.KERNEL_SHA['cubin']!=B_KERNEL:raise ValueError('wrong CUDA numerics')
    if torch.cuda.get_device_capability()!=(12,0) or not torch.cuda.is_bf16_supported():
        raise ValueError('wrong RTX5050/SM120 device')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(R/torch.cuda.get_device_properties(0).total_memory)
    sys.path.insert(0,str(ft.KERNEL));import fused_msda
    model,_,_=rb.build(INITIAL/'upstream',INITIAL/'input'/'official.pth','fused_msda')
    a.manifest=H;a.endpoint=cog/'native.pth';a.out.mkdir()
    args=dict(profile='last_stage',manifest_sha256=p['h600_manifest_sha256'],endpoint_sha256=rec['pth_sha256'])
    ft.run_export(a,args,deadline,model) # EXACT #147 native + raw300 decode path; no double forward.
    torch.cuda.synchronize()
    n=a.out/'native-H600.json'; v=read(n); r=a.out/'raw300-release.json'; w=read(r)
    if len(v['rows'])!=600 or v['endpoint']!=rec['pth_sha256'] or w['outcome']!='RAW300_SEALED':
        raise ValueError('not a sealed milestone dual output; preserve native file, no automatic retry')
    check(a.out/'fusion-raw300.json',w['sha256'])
    if torch.cuda.max_memory_reserved()>R or fused_msda.COUNTS.get('cpu_reference',0):
        raise ValueError('resource or native fused kernel limit')
    tick(a.out/'forward.json',dict(outcome='LOCKED_H600_NATIVE_AND_RAW300_SEALED',epoch=p['epoch'],
         permit_sha256=a.permit_sha,endpoint_sha256=rec['pth_sha256'],native_sha256=sha(n),
         raw_sha256=w['sha256'],manifest_sha256=p['h600_manifest_sha256'],gpu_peak=torch.cuda.max_memory_reserved(),
         runtime_s=time.monotonic()-t,native_ops=dict(fused_msda.COUNTS),H600_label_access=False,
         Test1000_access=False,stage_select=False))


def score(a,p):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CUDA-hidden isolated evaluation only')
    v=read(a.out/'forward.json')
    if v['outcome']!='LOCKED_H600_NATIVE_AND_RAW300_SEALED' or v['permit_sha256']!=a.permit_sha or v['epoch']!=p['epoch']:
        raise ValueError('do not score an unsealed forward or hypothetical checkpoint')
    t=time.monotonic();c=time.process_time()
    check(B/'code'/'e05_competition_eval.py',PRESERVED_SCORER); check(TRUTH,PRESERVED_TRUTH)
    import sys
    sys.path.insert(0,str(B/'code'));from e05_competition_eval import Box,valid_box,score_competition
    pred=read(check(a.out/'native-H600.json',v['native_sha256']))['rows']
    z=json.loads(gzip.decompress(TRUTH.read_bytes()))['truth']
    if set(z)!=set(pred) or len(z)!=600 or sum(map(len,z.values()))!=4028:
        raise ValueError('official matching holdout identity')
    parse=lambda rows:{s:[Box(int(q[0]),tuple(q[1:5]),float(q[5])) for q in v] for s,v in rows.items()}
    P=parse(pred)
    if any(len(x)>100 or not all(map(valid_box,x)) for x in P.values()):
        raise ValueError('illegal native output, no score')
    output=score_competition(parse(z),P)
    tick(a.out/'score.json',dict(outcome='EXACT_NATIVE_ONLY_H600_SCORE',epoch=p['epoch'],metrics=output,
         original_label_sha256=PRESERVED_TRUTH,source_native_sha256=v['native_sha256'],
         wall_s=time.monotonic()-t,cpu_s=time.process_time()-c,H600_only=True,
         pool_variants=0,test1000_read=False,fit_or_family_selection=False))


if __name__=='__main__':
    j=argparse.ArgumentParser(description=__doc__)
    j.add_argument('mode',choices=('forward','score'));j.add_argument('permit',type=Path)
    j.add_argument('permit_sha');j.add_argument('out',type=Path);a=j.parse_args()
    p=approved(a.permit,a.permit_sha)
    if a.mode=='forward':launch(a,p)
    else:score(a,p)
