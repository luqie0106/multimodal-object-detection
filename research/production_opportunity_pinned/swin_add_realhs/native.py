"""Production-only image adapter for the exact E6/E10 frozen native entrypoints."""
import hashlib
import io
import json
import math
import os
import fcntl
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from sealed import ROOT,RUN,ARM,C,LIM,IDENT,DIM,atomic,read,sha,check

L0=ROOT/'runs/research/astra-codino-swinl-train1400-20261218a'
B0=ROOT/'runs/research/astra-codetr-swinb-last-stage-10e-dual-20261218a'
B143=ROOT/'runs/research/astra-codetr-swinb-frozen-20261218a'
K=ROOT/'runs/research/astra-codino-prep-20261217a/v5-fused-msda'
TEST=ROOT/'datasets/Test1000'

PINS={
 'L':{
  L0/'code/formal.py':'b766617485894711982d6b8e7f04547dc57c15e6c6fefb8b2ae8a8077cd59eeb',
  L0/'code/plan.json':'beb6043f8d6a461ce2b3aac299feb30aa6dd99eb8e167cc82da43c30ea6d566e',
  L0/'code/asset-pins.json':'cc7e13ebd9168630d4f25e7af3e9e94968633e07a98265eab2fdaca434720fe4',
  L0/'train/endpoint.ckpt':C['L'],
 },
 'B':{
  B0/'code/formal_transfer.py':'425a390bd9e6aff8f7ff9459702812aefa548bcc88e477c066e63d90df1909f6',
  B0/'code/revision_hooks.py':'2d7249abef217e8194689b8dfb20b1cbd5b6f4d6e002d31f42e25e773d610e32',
  B0/'code/dual_decode.py':'a586734de05b272bbc4688f89086c7d5df861b2014d241225a92bd59e2c77f9b',
  B0/'code/route_b.py':'e2d2f20d28a750826c3fbcd8971e9eb38da7ff53c3e4d4917a81355cb450d041',
  B0/'code/ops.py':'95c94d484b6c6de1fb7e646a6d69f63f1b009447cff468dca8907cc3112b9035',
  B0/'code/transfer_profiles.py':'2c2f13a31d7a682f886d21f3ff0228ffef9c693ce3eec03d7a9ddd0b2040bd9a',
  B143/'input/official.pth':'56b80502c1b57cd8ffe272c66fb005158d4a25243102dd1a4396d98d5af7b2ba',
  B0/'fit/final-native.pth':C['B'],
 },
}
OPS={
 K/'msda-sm120.cubin':'ddeacd131db7b57e373e2766c27a033b3a1929ed27c84fae2ddb283e6b4508f7',
 K/'fused_msda.py':'527013035daaca4c965daf705291d61c79826c061ebe525275aa80efa1368a40',
 K/'native-build.json':'c539ddb8480b6ee318d71b7c8a9a21e7997cd4dc10b6bd019bdbba95a05e7be0',
}
LIMIT=int((3.5 if ARM=='L' else 7.35)*2**30)


def preflight():
    assert ARM in C and os.environ['CUDA_VISIBLE_DEVICES']==''
    for p,h in (OPS|PINS[ARM]).items():check(p,h)
    # Keep the historical native source package, not a reconstructed environment.
    if ARM=='L':
        for r in read(L0/'code/asset-pins.json')['files']:
            p=ROOT/r['path']
            if p.name!='train.json':check(p,r['sha256'])
    else:
        lock = B143/'STAGED.json'
        check(lock,'03094f55c8ef782d2472cd91cff9d17a0664839e0f0ac1629f989dba03e18163')
    manifest=check(ROOT/'runs/data/mmd-test1000-identity/identity.json',IDENT)
    sizes=check(ROOT/'runs/production/full-inference-20261213a/ECDetFull/report.json',DIM)
    ids=read(manifest)['official_visible_ids']
    assert len(ids)==len({Path(x).stem for x in ids})==1000
    assert {Path(x).stem for x in ids}==set(read(sizes)['dimensions'])
    atomic(RUN/'native-preflight.json',dict(arm=ARM,checkpoint=C[ARM],identity=IDENT,dimensions=DIM,checked_sources=len(OPS|PINS[ARM])))


def image(cv2,np,Image,name,meta,w,h):
    p=Path(name)
    assert p.parts==('visible',p.name)
    path=(TEST/p).resolve(strict=True)
    assert path.parent==(TEST/'visible').resolve()
    raw=path.read_bytes()
    assert len(raw)==meta['bytes'] and hashlib.sha256(raw).hexdigest()==meta['sha256']
    if p.suffix.lower() in ('.jpeg','.jpg'):
        with Image.open(io.BytesIO(raw)) as im:
            assert im.getexif().get(274,1)==1, 'JPEG orientation not the official frame'
    rgb=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
    assert rgb is not None and rgb.shape==(h,w,3)
    return rgb


def build_l(torch,cv2,deadline):
    sys.path[:0]=[str(L0/'code'),str(K)]
    import formal as F
    M,fit,fr,_=F.setup(SimpleNamespace(root=ROOT),F.config(),deadline)
    F.read_endpoint(M,torch,L0/'train/endpoint.ckpt',F.config(),F.config()['weights_sha256'])
    M.cuda().eval()
    from mmdet.structures import DetDataSample
    from fused_msda import COUNTS
    from ops_bridge import CALLS
    cfg=M.query_head.test_cfg
    assert M.eval_module=='detr' and not M.use_lsj and cfg['max_per_img']==300
    assert cfg['nms']['type']=='soft_nms' and cfg['nms']['iou_threshold']==.8
    M.data_preprocessor._non_blocking=True
    def one(rgb,w0,h0,index):
        ratio=math.sqrt((1024*1024)/(w0*h0))
        w,h=max(1,round(w0*ratio)),max(1,round(h0*ratio))
        im=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_LINEAR)
        sample=DetDataSample(metainfo=dict(img_id=index,img_shape=(h,w),ori_shape=(h0,w0),
                    scale_factor=(w/w0,h/h0),flip=False,flip_direction=None))
        tensor=torch.from_numpy(im.transpose(2,0,1).copy()).pin_memory()
        pack=M.data_preprocessor(dict(inputs=[tensor],data_samples=[sample]),training=False)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            r,=M(pack['inputs'],pack['data_samples'],mode='predict')
        d=r.pred_instances
        boxes,scores,labels=d.bboxes.float().cpu(),d.scores.float().cpu(),d.labels.cpu()
        assert len(boxes)==len(scores)==len(labels)<=300
        assert bool(torch.isfinite(boxes).all()) and bool(torch.isfinite(scores).all())
        b,s,c=boxes.tolist(),scores.tolist(),labels.tolist()
        rows=[]
        for (x1,y1,x2,y2),score,cat in zip(b,s,c):
            assert 0<=score<=1 and 0<=cat<12
            x1,y1,x2,y2=max(0,x1),max(0,y1),min(w0,x2),min(h0,y2)
            if x2>x1 and y2>y1:
                rows.append([cat,(x1+x2)/(2*w0),(y1+y2)/(2*h0),(x2-x1)/w0,(y2-y1)/h0,score])
        return rows,dict(boxes=b,scores=s,classes=c)
    def seal():
        assert COUNTS['fused_forward']==CALLS['msda']==12000
        assert not COUNTS['cpu_reference'] and not COUNTS['fused_backward']
        return dict(COUNTS)
    return one,seal


def build_b(torch):
    sys.path[:0]=[str(B0/'code'),str(B143/'tx-pure'),str(K)]
    from formal_transfer import pack_rgb,normalized_rows
    from route_b import build,pin_precision,seed_everywhere
    from transfer_profiles import set_profile
    from revision_hooks import export_image
    seed_everywhere()
    M,_,_=build(B143/'upstream',B143/'input/official.pth','fused_msda')
    M.load_state_dict(torch.load(B0/'fit/final-native.pth',map_location='cpu',weights_only=True),strict=True)
    set_profile(M,'last_stage')
    M.eval().cuda()
    pin_precision(M)
    from fused_msda import COUNTS
    def one(rgb,w0,h0,index):
        im,meta,*_=pack_rgb(rgb,[],False)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            f=M.extract_feat(im.cuda(),[meta])
            b,l,raw=export_image(M.query_head,f,meta)
        assert raw is not None and len(raw)==300
        assert all(len(x)==7 and 0<=x[-1]<300 and 0<=x[0]<12 for x in raw)
        h,w=im.shape[-2:]
        native=normalized_rows(b.cpu().tolist(),l.cpu().tolist(),w,h)
        return [r[:6] for r in raw],dict(raw300_query=raw,native100=native)
    def seal():
        assert COUNTS['fused_forward']>0 and not COUNTS['cpu_reference'] and not COUNTS['fused_backward']
        return dict(COUNTS)
    return one,seal


def export():
    import gzip
    import cv2
    import numpy as np
    import torch
    from PIL import Image

    assert ARM in C and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    deadline=float(os.environ['K_STAGE_DEADLINE'])
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock').stat())
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check(RUN/'anchor.json',read(RUN/'pre-gpu-seal.json')['anchor_sha'])
    pre=read(check(RUN/'native-preflight.json',read(RUN/'pre-gpu-seal.json')['native_sha']))
    assert pre['arm']==ARM and pre['checkpoint']==C[ARM]
    assert torch.__version__=='2.7.1+cu128' and torch.version.cuda=='12.8'
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()==(12,0)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(LIMIT/torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    images=read(check(ROOT/'runs/data/mmd-test1000-identity/identity.json',IDENT))
    dims=read(check(ROOT/'runs/production/full-inference-20261213a/ECDetFull/report.json',DIM))['dimensions']
    names=images['official_visible_ids']
    predict,finish=build_l(torch,cv2,deadline) if ARM=='L' else build_b(torch)
    out=RUN/'native'
    out.mkdir()
    bank={}
    tick=time.monotonic()
    with torch.no_grad(), gzip.open(out/'native-source.jsonl.gz.part','xt',compresslevel=2) as file:
        for index,name in enumerate(names,1):
            assert time.monotonic()+5<deadline, 'fixed native GPU cap'
            stem=Path(name).stem;w,h=dims[stem]
            rgb=image(cv2,np,Image,name,images['files'][name],w,h)
            rows,native=predict(rgb,w,h,index)
            assert stem not in bank and len(rows)<=300
            bank[stem]=rows
            file.write(json.dumps(dict(stem=stem,**native),separators=(',',':'),allow_nan=False)+'\n')
            assert torch.cuda.max_memory_reserved()<=LIMIT, 'fixed CUDA reserved cap'
            if index==8:t8=time.monotonic()
            if index==32:
                remaining=deadline-time.monotonic()
                forecast=(time.monotonic()-t8)*(1000-index)*1.20/24+15
                atomic(RUN/'native-admission.json',dict(images=32,projected_s=forecast,remaining_s=remaining,
                       reserved=torch.cuda.max_memory_reserved(),passed=forecast<remaining))
                assert forecast<remaining, 'fixed native projected cap'
            if index%100==0:print('NATIVE',ARM,index,flush=True)
    assert len(bank)==1000 and set(bank)==set(dims)
    counts=finish()
    (out/'native-source.jsonl.gz.part').replace(out/'native-source.jsonl.gz')
    with gzip.open(out/'candidates.json.gz.part','xt',compresslevel=2) as file:
        json.dump(bank,file,allow_nan=False,separators=(',',':'))
    (out/'candidates.json.gz.part').replace(out/'candidates.json.gz')
    atomic(out/'report.json',dict(arm=ARM,images=1000,checkpoint=C[ARM],identity=IDENT,dimensions=DIM,
                labels_read=False,ordered_rows=sum(map(len,bank.values())),box_format='class,cx,cy,w,h,score',
                before_ingress=True,input='RGB 1024-area one view, native BF16; no TTA',
                prediction_sha=sha(out/'candidates.json.gz'),raw_sha=sha(out/'native-source.jsonl.gz'),
                reserved=torch.cuda.max_memory_reserved(),elapsed_s=time.monotonic()-tick,ops=counts,exit_code=0))


if __name__=='__main__':
    {'preflight':preflight,'export':export}[sys.argv[1]]()
