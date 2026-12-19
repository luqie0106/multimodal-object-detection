"""Unarmed one-forward GPU entry. Only an independently approved future unit can arm it."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import sys
import time

from seal_frame import digest,seal,publish

WEIGHT_SHA='8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc'
IMAGES_SHA='1a6bf43a5483a918e96246600bc5beaadae40c9defa7779a2d517bf696ce7657'
PINS={'co_deformable_detr_head.py':'f8e55d95cb8eb759687a9fb6b58821736b0138659afa7e71ef488608539aa7e1',
      'co_detr.py':'3e815e8d514cfe2cf4602375e87548664507e891553e162c7a11002fdd93c1c9',
      'co_roi_head.py':'e93290a89042b229c0b7dd98848dec94b1c27733f8ea67160b669462db9646f8',
      'co_atss_head.py':'00adbc5e6709049c749fce3a4cbd2b982294ea1d9c567627ace4272bfbc9d43f',
      'transformer.py':'33115c9b639b9a33dc081b887ca5d88a37698729e9eafd153f12133eb63b1cf6'}
RUN='ONE_FROZEN_B_E10_AUX_FORWARD_NO_TRAIN_NO_PRODUCTION'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--permit',type=Path,required=True)
    p.add_argument('--permit-sha',required=True)
    p.add_argument('--out',type=Path,required=True)
    aa=p.parse_args()
    root=aa.project.resolve();out=aa.out.resolve()
    p=aa.permit
    if not re.fullmatch(r'[a-f0-9]{64}',aa.permit_sha) or digest(p)!=aa.permit_sha:
        raise ValueError('externally approved exact permit pin required')
    lock=root/'runs/ops/mmd-next-stage-20261209.gpu.lock'
    z=json.loads(p.read_bytes())
    assert z['scope']==RUN and z['out']==str(out) and out.is_dir() and not any(out.iterdir())
    assert re.fullmatch(r'Sentinel_[a-f0-9]{32}',z['approval']) and z['new_explicit_gpu_authorization'] is True
    assert os.environ.get('INVOCATION_ID') and os.getenv('CUDA_VISIBLE_DEVICES')=='0'
    cg=Path('/sys/fs/cgroup')/next(x[3:].lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    assert cg.name==z['unit'] and (cg/'memory.swap.max').read_text().strip()=='0'
    assert 0<int((cg/'memory.max').read_text())<=int(z['host_ram_bytes'])
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),lock.stat())
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    t0=time.monotonic()
    end=float(os.environ['MMD_AUX_QUERY_CUMULATIVE_DEADLINE'])
    assert 0<end-t0<=z['gpu_s']
    base=root/'runs/research/astra-codetr-swinb-last-stage-10e-dual-20261218a'
    assets=root/'runs/research/astra-codetr-swinb-frozen-20261218a'
    checkpoint=base/'fit/final-native.pth'
    frames=base/'h-images-only.json'
    assert digest(checkpoint)==WEIGHT_SHA and digest(frames)==IMAGES_SHA
    parents={str(k):v for k,v in z['source_sha256'].items()}
    required=('future_infer.py','inject.py','seal_frame.py')
    here=Path(__file__).resolve().parent
    assert all(digest(here/name)==parents[name] for name in required)
    assert all(digest(assets/'upstream/projects/models'/name)==pin for name,pin in PINS.items())
    sys.path[:0]=[str(base/'code'),str(assets/'tx-pure')]
    import formal_transfer as ft
    from dual_decode import raw300
    import torch,cv2,numpy as np
    from inject import one_image
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    ft.seed_everywhere()
    assert torch.cuda.get_device_capability(0)==(12,0) and torch.cuda.is_bf16_supported()
    cap=int(z['reserved_bytes'])
    torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory)
    sys.path.insert(0,str(ft.KERNEL))
    assert ft.sha(ft.KERNEL/'msda-sm120.cubin')==ft.KERNEL_SHA['cubin']
    assert ft.sha(ft.KERNEL/'fused_msda.py')==ft.KERNEL_SHA['shim']
    import fused_msda
    model,_,_=ft.build(assets/'upstream',assets/'input/official.pth','fused_msda')
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True),strict=True)
    ft.set_profile(model,'last_stage');model.eval().cuda();ft.pin_precision(model)
    entries=json.loads(frames.read_bytes())['images']
    assert len(entries)==len({Path(v['file_name']).stem for v in entries})==600
    old=root/'runs/research/astra-detector-cpu-20261219a'
    assert digest(old/'gpu_end.json')=='3e49106a3d7359bedd1e30184d369bbc09757dfe55a843c08c8d0c8595a044b4'
    assert digest(old/'full/Q32raw.json.gz')=='99022842a959f7b7c10bb333bfa3d2cd57d340168bfc22f13e204d0e308aeb70'
    audited_ids=()
    audits={};total=0;expected_calls=0
    initial_calls=int(fused_msda.COUNTS.get('fused_forward',0))
    begin=time.monotonic()
    for i,r in enumerate(entries,1):
        assert time.monotonic()+8<end and torch.cuda.max_memory_reserved()<=cap
        stem=Path(r['file_name']).stem
        # The pinned pack path supplies exact real (unpadded for B) resize
        # dimensions; labels are not loaded in this process.
        image,meta,_,_=ft.pack_rgb(ft.read_rgb(r,ft.RGB),[],False)
        ev=one_image(model,image.cuda(),meta,raw300=raw300)
        if i<=32:
            with np.load(old/'gpu'/(stem+'.npz'),allow_pickle=False) as before:
                native,lab=ev['Q_native']
                raw=np.column_stack((lab.float().cpu().numpy(),native.float().cpu().numpy()))
                assert np.array_equal(raw,before['Q']) and np.array_equal(
                    ev['q32_cxcywh'].float().cpu().numpy(),before['q32'][0]), 'native or Q32 prefix drift'
            audited_ids=(*audited_ids,stem)
        expected_calls+=12+6*sum(len(ev[k]['id'])>0 for k in ('J_ATSS','J_RoI'))
        # Reading the same file for SHA is bounded I/O, not another forward.
        frame=ft.RGB/r['file_name']
        a=seal(out/(stem+'.npz'),ev,frame_sha256=digest(frame),weight_sha256=WEIGHT_SHA,
               stem=stem,source_sha256=aa.permit_sha)
        audits[stem]=a['archive_sha256'];total+=a['bytes']
        if i==32:
            projected=time.monotonic()+1.2*(time.monotonic()-begin)/32*568+12
            assert projected<=end and total/32*600*1.10<z['disk_bytes'],'first32 full-budget projection fails'
        assert total<z['disk_bytes'] and torch.cuda.max_memory_reserved()<=cap
    torch.cuda.synchronize()
    assert len(audits)==600 and len(audited_ids)==32
    assert fused_msda.COUNTS.get('fused_forward',0)-initial_calls==expected_calls
    assert not fused_msda.COUNTS.get('cpu_reference',0)
    result=dict(state='COMPLETE_NATIVE_AND_BOTH_AUX_CANDIDATE_BANKS',images=600,frame_sha256=audits,
                actual_gpu_active_s=time.monotonic()-t0,reserved_bytes=torch.cuda.max_memory_reserved(),
                feature_route='five native source maps/four encoded decoder levels; independent RoI=0 and ATSS=1',
                audited_native_prefix_count=len(audited_ids),expected_fused_forward=expected_calls,actual_backward=0,updates=0,truth=False,test1000=False,ap=False,ops=dict(fused_msda.COUNTS))
    publish(out/'complete.json',lambda f:f.write(json.dumps(result,indent=1,allow_nan=False).encode()))
if __name__=='__main__':
    main()
