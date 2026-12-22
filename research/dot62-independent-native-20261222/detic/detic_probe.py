"""Official Detic R50 checkpoint, CPU-only admission. Project-local packages, original Fusion."""
import argparse, hashlib, json, os, resource, statistics, sys, time
from collections import Counter
from pathlib import Path
ROOT=Path.home()/'projects/mmd'
D=Path(__file__).resolve().parent
ART=Path.home()/'.local/share/mmd-q-ssd-20261221/detic-native-20261222a'
PY=Path.home()/'miniconda3/envs/fusion/bin/python'
DETIC=D/'vendor/Detic'
SOURCES={'Detic':'436cda2a2347df60a7c66daca0e8c59f93dc5e79','d2':'8b61e102e7708427e039ecd9691bf159f4d34e5d','C2':'8745e012e4dbdf560ac2f27e0b771d4907ad4aaf'}
# 1-indexed official LVIS class IDs, restricted semantic subset. Generic car excludes multi-axle vehicles.
MAP={
0:(793,),1:(118,200,214,336,366,434,506,575,601,769,886,1199),2:(80,99,107,162,163,225,378,569,576,853,929,943,944),
3:(19,90,232,301,358,464,558,656,795,878,889,982,1018),4:(1019,1026),5:(94,),6:(207,692,800),
7:(41,57,62,71,142,808,980,983,1078,1147),8:(235,626,627,731,1027,1051),9:(23,),10:(397,),11:(1120,)}
CLASS_MAP={i-1:k for k,keys in MAP.items() for i in keys}
assert sum(map(len,MAP.values()))==len(CLASS_MAP)
def need(x,m):
    if not x:raise RuntimeError(m)
def pin(p,h=None):
    k=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):k.update(b)
    k=k.hexdigest()
    if h is not None:need(k==h,'content identity '+str(p))
    return k
def lib_path():
    p=ROOT/'runs/research/astra-codetr-swinb-frozen-20261218a/tx-pure'
    q=ROOT/'runs/production/astra-guided-hard-plus2-lb-realhs-20261221a-source/sam-fusion-overlay-r1/packages'
    r=ROOT/'runs/ops/deps-transformers-4.55.4-20261217/py'
    sys.path[:0]=list(map(str,(D/'timm_0.5.4',D/'deps',D/'vendor/d2',DETIC,D/'vendor/C2',D/'vendor/CLIP',p,q,r)))
def emit(p,z):
    t=p.with_name('.'+p.name+'.'+str(os.getpid()))
    with t.open('x') as f:json.dump(z,f,allow_nan=False,sort_keys=True);f.flush();os.fsync(f.fileno())
    os.link(t,p);t.unlink()
def build(cfg_only, expected_sha=None):
    import torch,numpy as np
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from detectron2.layers.batch_norm import FrozenBatchNorm2d
    from centernet.config import add_centernet_config
    from detic.config import add_detic_config
    from detic.modeling.utils import reset_cls_test
    from detectron2.data.datasets.lvis_v1_categories import LVIS_CATEGORIES
    need(len(LVIS_CATEGORIES)==1203 and all(i==v['id'] for i,v in enumerate(LVIS_CATEGORIES,1)),'canonical LVIS contiguous order')
    typed={str(c):{str(i):LVIS_CATEGORIES[i-1]['name'] for i in ls} for c,ls in MAP.items()}
    cfg=get_cfg();add_centernet_config(cfg);add_detic_config(cfg)
    file=DETIC/'configs/Detic_LCOCOI21k_CLIP_R5021k_640b32_4x_ft4x_max-size.yaml'
    cfg.merge_from_file(str(file));cfg.MODEL.DEVICE='cpu'
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST=.3  # official R50/640 LVIS recipe
    cfg.INPUT.MIN_SIZE_TEST=640;cfg.INPUT.MAX_SIZE_TEST=640
    cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH='rand' # official initial construct; LVIS embeddings installed after checkpoint
    cfg.MODEL.MASK_ON=False
    cfg.freeze()
    m=build_model(cfg).eval()
    def info():
        return dict(torch=torch.__version__,forward_cpu_class=type(m).__name__,architecture=cfg.MODEL.META_ARCHITECTURE,
            proposals=cfg.MODEL.PROPOSAL_GENERATOR.NAME,roi_heads=cfg.MODEL.ROI_HEADS.NAME,official_score_gate=.30,catalog=typed,
            marks=dict(weight_count=sum(p.numel() for p in m.parameters()),input_format=cfg.INPUT.FORMAT,top=cfg.TEST.DETECTIONS_PER_IMAGE),
            sources=SOURCES,cpu_affinity=sorted(os.sched_getaffinity(0)))
    if cfg_only:return cfg,m,info()
    model=ART/'official-detic-r50-640.pth'
    need(model.stat().st_size==1173016744,'official weight bytes')
    wd=pin(model,expected_sha)
    try:d=torch.load(model,map_location='cpu',weights_only=True,mmap=True)
    except RuntimeError as e:
        if 'mmap can only be used' not in str(e):raise
        d=torch.load(model,map_location='cpu',weights_only=True)
    state=d['model'] if 'model' in d else d
    target=m.state_dict()
    extras=[];filtered={}
    for k,v in state.items():
        if k.endswith('.zs_weight'):extras.append(k);continue # classifier frozen external 1203 installed once below
        if k not in target:
            need(k.startswith('roi_heads.mask_head.'),'checkpoint unexpected learned key '+k)
            extras.append(k);continue
        need(target[k].shape==v.shape,'checkpoint shape '+k)
        filtered[k]=v
    out=m.load_state_dict(filtered,strict=False)
    # Original Detectron2 exported FrozenBN without the runtime num_batches_tracked
    # counter. torch uses mean/variance (loaded from the original file) in eval mode.
    missing_bn=[]
    for k in out.missing_keys:
        if k.endswith('.zs_weight'):continue
        pre,attr=k.rsplit('.',1)
        bn=m.get_submodule(pre)
        need(attr=='num_batches_tracked' and isinstance(bn,(FrozenBatchNorm2d,torch.nn.modules.batchnorm._BatchNorm))
             and not bn.training and target[k].dtype==torch.int64 and int(target[k])==0 and
             all(pre+'.'+a in filtered for a in ('weight','bias','running_mean','running_var')),
             'unexpected learned state or incomplete eval BN '+k)
        missing_bn.append(k)
    need(not out.unexpected_keys and len(missing_bn)==53,str(out))
    npy=DETIC/'datasets/metadata/lvis_v1_clip_a+cname.npy'
    x=np.load(npy,allow_pickle=False);need(x.shape==(1203,512) and np.isfinite(x).all(),'official LVIS feature matrix')
    reset_cls_test(m,str(npy),1203)
    meta=info()
    meta.update(loaded_keys=len(filtered),ignored_mask_or_reset_keys=extras,eval_bn_only_omitted_counters=len(missing_bn),weight_sha256=wd,weight_bytes=model.stat().st_size,lvis_weight_sha256=pin(npy))
    return cfg,m,meta
def frames(k):
    # Only the train-side B700 labels' frozen roster and scene metadata are consulted pre-inference.
    p=ROOT/'runs/research/c3r-20261214a/B.json'
    pin(p,'3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a')
    ss=ROOT/'runs/val/mmd-r4a-scene-reviewed.json'
    pin(ss,'2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2')
    stems=json.loads(ss.read_bytes())['scene_groups']
    roster=json.loads(p.read_bytes())['images']
    sort=lambda a:hashlib.sha256(('detic-fixed-b700-scene-v1:'+a['file_name']).encode()).digest()
    out=[];sc=set()
    for im in sorted(roster,key=sort):
        s=Path(im['file_name']).stem;q=str(stems[s])
        if q not in sc:out.append(im);sc.add(q)
        if len(out)==k:break
    need(len(out)==k,'cannot freeze desired unique scenes');return out
def main():
    a=argparse.ArgumentParser();a.add_argument('--config-only',action='store_true');a.add_argument('--n',type=int,default=4);a.add_argument('--output',default='cpu-real4');a.add_argument('--reuse-prefix')
    args=a.parse_args()
    need(Path(sys.executable)==PY and os.getenv('CUDA_VISIBLE_DEVICES')=='','canonical CPU only')
    lib_path();os.chdir(DETIC)
    import torch,cv2,numpy as np
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    cfg,m,meta=build(args.config_only);print(json.dumps(meta,allow_nan=False),flush=True)
    if args.config_only:return
    from detectron2.data import transforms as T
    from torchvision.ops import batched_nms
    augment=T.ResizeShortestEdge([640,640],640)
    out={};seconds=[];cnt=Counter();proposals={};native_capture=[]
    roster=frames(args.n); reused=None
    if args.reuse_prefix:
        a=D/(args.reuse_prefix+'-aggregate.json'); rr=json.loads(a.read_text()); reused=pin(a)
        p=D/(args.reuse_prefix+'.private.json'); q=D/(args.reuse_prefix+'-center-proposals.private.json')
        out=json.loads(p.read_text());proposals=json.loads(q.read_text())
        need(rr['weight_sha256']==meta['weight_sha256'] and rr['gpu'] is False and rr['frames']==4 and
             set(out)==set(proposals)=={Path(z['file_name']).stem for z in roster[:4]},'sealed exact real CPU first four')
        cnt.update(str(y[0]) for rows in out.values() for y in rows)
        n_reused=len(out)
    else:n_reused=0
    def retain(_mod,_ins,result):
        z=result[0][0]
        native_capture.append((z.proposal_boxes.tensor.detach().cpu().numpy(),z.image_size))
    m.proposal_generator.register_forward_hook(retain)
    for im in roster[n_reused:]:
        r=ROOT/'datasets/Train2000/visible'/im['file_name'];x=cv2.imread(str(r),cv2.IMREAD_COLOR)
        h,w=x.shape[:2];need((h,w)==(im['height'],im['width']),'registered RGB')
        if cfg.INPUT.FORMAT=='RGB':x=x[:,:,::-1]
        image=augment.get_transform(x).apply_image(x)
        image=torch.as_tensor(image.astype('float32').transpose(2,0,1))
        t=time.monotonic()
        with torch.inference_mode():z=m([{'image':image,'height':h,'width':w}])[0]['instances']
        sec=time.monotonic()-t
        need(len(native_capture)==1,'actual CenterNet2 origin')
        native,sz=native_capture.pop();hh,ww=sz
        if len(native):
            native=np.clip(native/np.asarray([ww,hh,ww,hh]),0,1)
            native=native[(native[:,2]>native[:,0])&(native[:,3]>native[:,1])]
        proposals[Path(im['file_name']).stem]=native.tolist()
        bb=z.pred_boxes.tensor.cpu().numpy();cl=z.pred_classes.cpu().numpy();co=z.scores.cpu().numpy()
        need(np.isfinite(bb).all() and np.isfinite(co).all() and ((0<=cl)&(cl<1203)).all(),'canonical finite native row')
        rows=[]
        ii=[i for i,b in enumerate(cl) if int(b) in CLASS_MAP]
        pick=batched_nms(torch.from_numpy(bb[ii]),torch.from_numpy(co[ii]),torch.tensor([CLASS_MAP[int(cl[i])] for i in ii],dtype=torch.int64),.70).tolist()
        ids=[ii[j] for j in pick[:300]]
        for a,b,c in zip(bb[ids],cl[ids],co[ids]):
            i=int(b)
            if i not in CLASS_MAP:continue
            x0,y0,x1,y1=a
            if x1<=x0 or y1<=y0:continue
            yy=CLASS_MAP[i];cnt[str(yy)]+=1
            rows.append([yy,float((x0+x1)/(2*w)),float((y0+y1)/(2*h)),float((x1-x0)/w),float((y1-y0)/h),float(c),i+1])
        out[Path(im['file_name']).stem]=rows;seconds.append(sec)
        print(json.dumps(dict(i=len(out),all_rows=len(cl),strict_semantic_rows=len(rows),wall_s=sec),allow_nan=False),flush=True)
    need(not torch.cuda.is_initialized(),'no CUDA')
    emit(D/(args.output+'.private.json'),out)
    emit(D/(args.output+'-center-proposals.private.json'),proposals)
    emit(D/(args.output+'-aggregate.json'),dict(meta,frames=len(out),row_by_class=dict(cnt),median_native_center_proposals=statistics.median(map(len,proposals.values())),median_s=statistics.median(seconds),
        new_frames=len(seconds),reused_frames=n_reused,reused_prefix_receipt_sha256=reused,
        total_new_forward_wall_s=sum(seconds),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        uses_existing_bank_or_gt_for_candidate_selection=False,gpu=False))
if __name__=='__main__':main()
