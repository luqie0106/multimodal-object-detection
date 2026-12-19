"""One native input/encoder/decoder pass per image; additional outputs are decodes, not forwards."""
from common import *
import fcntl,gzip,inspect,math,textwrap,types
from unittest.mock import patch

def rows(v, proposals=False):
    import torch
    b=v.bboxes.float().cpu();s=v.scores.float().cpu()
    req(len(b)==len(s) and bool(torch.isfinite(b).all()) and bool(torch.isfinite(s).all()),'nonfinite output')
    x=dict(boxes=b.tolist(),scores=s.tolist())
    if not proposals:
        l=v.labels.cpu()
        req(l.dtype==torch.int64 and len(l)==len(s) and bool(((l>=0)&(l<12)).all()),'head class ontology differs')
        x['labels']=l.tolist()
    return x

class FixedTopK:
    """Signed native body; read actual indices once, reuse them without re-TopK."""
    def __init__(self,q,soft):
        attr='_predict_by_feat_single'
        fn=getattr(q,attr).__func__
        native_file=Path(inspect.getfile(fn))
        source_ck(native_file,'fac7c5cdb0dff2f93189a54bdf3f9dfba8f4c2b34cad36aafefb649bd7195c4f')
        self.q=q;self.attr=attr;self.soft=soft
        body=textwrap.dedent(inspect.getsource(fn))
        pre='        scores, indexes = cls_score.view(-1).topk(max_per_img)'
        post='        results = results[keep_idxs]'
        req(body.count(pre)==body.count(post)==1 and fn.__globals__['batched_nms'] is soft,
             'unknown source or exact classifier TopK/NMS taps changed')
        body=body.replace(post,'        _observe_kept(keep_idxs)\n'+post)
        self.scope=dict(fn.__globals__,_capture_native=self.take_native,
                        _recover_topk=self.reuse,_observe_kept=self.kept,batched_nms=self.nms)
        exec(compile(body.replace(pre,pre+'\n        _capture_native(scores, indexes)'),str(native_file),'exec'),self.scope)
        self.native=types.MethodType(self.scope[attr],q)
        exec(compile(body.replace(pre,'        scores, indexes = _recover_topk()'),str(native_file),'exec'),self.scope)
        self.replay=types.MethodType(self.scope[attr],q)
    def clear(self):
        self.mode='NATIVE';self.observed={};self.raw=None;self.retained={}
    def take_native(self,s,i):
        req(self.mode=='NATIVE' and self.raw is None and len(i)==300,'unexpected original TopK')
        self.raw=(s.clone(),i.clone())
    def reuse(self):
        req(self.mode!='NATIVE' and self.raw is not None,'missing true native ordered flat IDs')
        return tuple(x.clone() for x in self.raw)
    def kept(self,k):
        req(self.mode not in self.retained,'unexpected multiple calls to same head decode')
        self.retained[self.mode]=self.raw[1][k]
    def nms(self,b,s,l,cfg):
        import torch
        req(self.raw is not None and len(b)==300 and torch.equal(s,self.raw[0])
            and torch.equal(l,self.raw[1]%12),'exact ordered query/logit class/score changed before Soft-NMS')
        if self.mode=='NATIVE':
            req(not self.observed and b.dtype==s.dtype==torch.bfloat16,'native Soft-NMS dtype changed')
            self.observed.update(box=b,score=s,labels=l,cfg=cfg)
            return self.soft(b,s,l,cfg)
        req(self.observed and cfg==self.observed['cfg'],'native Soft-NMS policy changed')
        if self.mode=='OFFSET':
            req(torch.equal(b,self.observed['box']),'position before offset unexpectedly changed')
            b=b.float()
        req(b.dtype==torch.float32,'expected FP32 coordinate boundary')
        return self.soft(b,s,l,cfg)
    def predict(self,mode,x,meta):
        self.mode=mode
        with patch.object(self.q,self.attr,self.native if mode=='NATIVE' else self.replay):
            return self.q.predict_by_feat(*x,[meta],rescale=True)[0]

def decode_one(torch,tap,x,meta,ref,delta):
    from mmdet.models.layers.transformer import inverse_sigmoid
    logits,n,x1,x2,features=x
    req(logits.dtype==n.dtype==delta.dtype==torch.bfloat16 and ref.dtype==torch.float32
        and n.shape==(6,1,900,4) and logits.shape==(6,1,900,12) and ref.shape==delta.shape==(1,900,4),
        'BF16 regression residual / FP32 pre-head reference contract changed')
    tap.clear()
    native=tap.predict('NATIVE',x,meta)
    offset=tap.predict('OFFSET',x,meta)
    with torch.autocast(delta.device.type,enabled=False):
        iv=inverse_sigmoid(ref.float(),eps=1e-3)
        full=(delta.float()+iv).sigmoid()
        req(full.dtype==torch.float32,'precision not retained')
        req(torch.equal(delta.clone().add_(iv).sigmoid(),n[-1]),'captured OUTER residual/reference cannot reproduce actual L output')
    fp=tap.predict('FULL',(logits,full[None],x1,x2,features),meta)
    l=tap.observed['labels'];b=tap.observed['box'];offsets=l.to(b)*(b.max()+b.new_tensor(1))
    shift=b+offsets[:,None]
    bad=((b[:,2:] > b[:,:2]).all(1) & (shift[:,2:] <= shift[:,:2]).any(1)).sum().item()
    return dict(NATIVE=native,OFFSET=offset,FULL=fp),bad

def runtime():
    sys.path[:0]=[str(E6/'code'),str(CODE)]
    import cv2,torch,formal,fit,freeze
    return cv2,torch,formal,fit,freeze

def post_imports():
    # On actual GPU path freeze.build has already called fit.deps(), as
    # the original E6 export did. That inserts the hash-pinned vendored
    # MMDetection and mmcv runtime before those names are importable.
    from mmdet.structures import DetDataSample
    from mmcv.ops import batched_nms
    from fused_msda import COUNTS
    from ops_bridge import CALLS
    return DetDataSample,batched_nms,COUNTS,CALLS

def import_only(tag):
    r=ready(tag)
    req(os.environ.get('CUDA_VISIBLE_DEVICES')=='','import-only must not see CUDA')
    cv2,torch,formal,fit,freeze=runtime()
    req(not torch.cuda.is_initialized(),'CUDA must not be initialized by imports')
    cfg=fit.deps() # Same source/bootstrap called by freeze.build on GPU.
    Det,batch,calls,ops=post_imports()
    req(not torch.cuda.is_initialized() and cfg.model.query_head.num_classes==12
        and cfg.model.query_head.num_query==900,'wrong runtime closure, no CUDA context allowed')
    print(json.dumps(dict(outcome='ACTUAL_L_E6_GPU_CLI_IMPORT_CLOSURE_VERIFIED_CUDA_HIDDEN',
         source=r['source'],mmdet_module=Det.__module__,nms_module=batch.__module__,
         original_classes=12,original_queries=900,cuda_initialized=False,model_forward=False,labels_read=False)))

def run(tag,deadline):
    started=time.monotonic()
    seal=ready(tag);_,fence=live_row()
    req(os.environ.get('INVOCATION_ID') and os.environ['CUDA_VISIBLE_DEVICES']=='0'
         and OUT.joinpath('claimed').read_text().strip()==tag,'named real systemd entry required')
    with LEASE.open('r+b') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise RuntimeError('actual original FIFO lock not held')
    cg0=cg()
    req(int((cg0/'memory.max').read_text())==RAM and int((cg0/'memory.swap.max').read_text())==0,'systemd envelope differs')
    req(shutil.disk_usage(OUT).free>=DISK+512*(1<<20),'SSD safety margin')
    req(time.monotonic()+25<deadline,'insufficient original GPU window')
    ck(ENDPOINT,CP)
    cv2,torch,formal,fit,freeze=runtime()
    torch.set_num_threads(1);cv2.setNumThreads(1)
    p=formal.config();torch.manual_seed(p['seed'])
    req(torch.__version__=='2.7.1+cu128' and torch.version.cuda=='12.8' and torch.cuda.get_device_capability()==(12,0)
         and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),'true runtime version/SM120 mismatch')
    torch.cuda.set_per_process_memory_fraction(VRAM/torch.cuda.get_device_properties(0).total_memory,0)
    torch.cuda.reset_peak_memory_stats()
    m,official=freeze.build(p['weights_sha256'])
    DetDataSample,batched_nms,COUNTS,CALLS=post_imports()
    req(p['weights_sha256']==official['weights_sha256'],'frozen parent differs')
    formal.read_endpoint(m,torch,ENDPOINT,p,p['weights_sha256'])
    m.cuda().eval()
    q=m.query_head;cfg=q.test_cfg
    req(m.eval_module=='detr' and not m.use_lsj and q.loss_cls.use_sigmoid and q.num_classes==12 and q.num_query==900 and cfg['max_per_img']==300
         and cfg.get('score_thr',0)==0 and cfg['nms']['type']=='soft_nms' and cfg['nms']['iou_threshold']==.8 and len(m.bbox_head)==len(m.roi_head)==1,
         'old L native and auxiliary heads architecture differs')
    tap=FixedTopK(q,batched_nms)
    m.data_preprocessor._non_blocking=True
    k=rd(MANIFEST);data=k['images']
    req(set(k)=={'images'} and len(data)==len({r['id'] for r in data})==len({r['file_name'] for r in data})==600
        and all(set(r)=={'id','file_name','width','height'} and Path(r['file_name']).name==r['file_name'] for r in data),
        'not the frozen 600 image-only manifest')
    req(not ({r['file_name'] for r in data}&{r['file_name'] for r,_ in fit.annotation()}),'original E6 image split mismatch')
    cap={};reg=[]
    def ref_hook(_mod,_inp,x):cap['ref']=x[1][-2].detach()
    def reg_hook(_mod,_inp,x):reg.append(x.detach().clone())
    q.transformer.register_forward_hook(ref_hook)
    q.reg_branches[5].register_forward_hook(reg_hook)
    tmp=OUT/'five-arms.jsonl.gz.part';dst=OUT/'five-arms.jsonl.gz'
    loop=time.monotonic();t16=None;collapse=0
    with NATIVE.open() as parent,torch.no_grad(),tmp.open('xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',compresslevel=1,mtime=0) as out:
        for i,r in enumerate(data,1):
            req(time.monotonic()+3<deadline,'remaining GPU lease')
            h0,w0=r['height'],r['width'];name=r['file_name']
            im=cv2.imread(str(fit.RGB/name),cv2.IMREAD_COLOR)
            req(im is not None and im.shape==(h0,w0,3),'actual image shape mismatch')
            ratio=math.sqrt(1024*1024/(w0*h0));w,h=max(1,round(w0*ratio)),max(1,round(h0*ratio))
            im=cv2.resize(im,(w,h),interpolation=cv2.INTER_LINEAR)
            ds=DetDataSample(metainfo=dict(img_id=r['id'],img_shape=(h,w),ori_shape=(h0,w0),
                 scale_factor=(w/w0,h/h0),flip=False,flip_direction=None))
            pack=m.data_preprocessor(dict(inputs=[torch.from_numpy(im.transpose(2,0,1).copy()).pin_memory()],
                                         data_samples=[ds]),training=False)
            ds=pack['data_samples'][0];meta=ds.metainfo;reg.clear();cap.clear()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                f0=m.extract_feat(pack['inputs'])
                x=q.forward(f0,[meta])
                req(len(reg)==2 and set(cap)=={'ref'},'native one decoder + outer-head residual capture not exact')
                arms,loss=decode_one(torch,tap,x,meta,cap['ref'],reg[1]);collapse+=loss
            mapped=[v.float() for v in x[-1]]
            with torch.autocast('cuda',enabled=False):
                prop,=m.rpn_head.predict(mapped,[ds],rescale=False)
                arms['ATSS'],=m.bbox_head[0].predict(mapped,[ds],rescale=True)
                arms['ROI'],=m.roi_head[0].predict(mapped,[prop],[ds],rescale=True)
            vals={a:rows(arms[a]) for a in ARMS}
            reference=json.loads(next(parent))
            req(reference==dict(image_id=r['id'],image=name,**vals['NATIVE']),
                f'original sealed native rows differ at ordinal {i}; no second GPU run')
            record=dict(image_id=r['id'],image=name,width=w0,height=h0,arms=vals,RPN=rows(prop,True),
                        offset_collapse=loss,raw_query_flat_ids=tap.raw[1].cpu().tolist(),
                        retained_query_flat_ids={k:v.cpu().tolist() for k,v in tap.retained.items()})
            out.write((json.dumps(record,allow_nan=False,separators=(',',':'))+'\n').encode())
            used=torch.cuda.max_memory_reserved()
            req(used<=VRAM,'approved 5 GiB CUDA reserved exceeded')
            if i==16:t16=time.monotonic()
            if i==32:
                left=deadline-time.monotonic()
                projected=1.12*(time.monotonic()-t16)*(600-i)/16+18
                publish(OUT/'prefix32.json',dict(images=i,historical_native_exact=i,projected_remaining_s=projected,
                     time_left_s=left,passed=projected<left,first32_keep=True))
                req(projected<left,'first32 genuine throughput cannot fit all frozen arms under the 8min lease')
            if i%32==0 or i==600:
                out.flush();raw.flush();os.fsync(raw.fileno())
                req(size()<DISK and not resources(cg0)['swap_now'],'disk/swap limit')
                print(i,round(time.monotonic()-loop,2),used,dict(COUNTS),flush=True)
        req(not parent.read(),'unexpected reference tail')
    # gzip fileobj was not closed until both stream contexts exited; sync trailer.
    with tmp.open('r+b') as raw:os.fsync(raw.fileno())
    torch.cuda.synchronize()
    req(time.monotonic()<deadline and COUNTS['fused_forward']==CALLS['msda']==7200
         and not COUNTS['cpu_reference'] and not COUNTS['fused_backward'],'budget/one per image actual kernel proof')
    commit(tmp,dst)
    publish(OUT/'export-seal.json',dict(outcome='TRUE_L_E6_FIVE_ARMS_H600_SEALED',checkpoint_sha256=CP,
         prior_native_sha256=OLD_NATIVE,native_equal_images=600,images=600,arms=ARMS,
         bank_sha256=sha(dst),bytes=dst.stat().st_size,offset_collapse=collapse,
         updates=0,reads_H600_images=True,reads_H600_truth=False,reads_Test1000=False,
         same_image_forward=True,dispatch=dict(COUNTS),lease_unit=os.environ['INVOCATION_ID'],
         peak_reserved=torch.cuda.max_memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated(),
         resources=resources(cg0),elapsed_s=time.monotonic()-started))
if __name__=='__main__':
    if sys.argv[1]=='--check-imports':import_only(sys.argv[2])
    else:run(sys.argv[1],float(sys.argv[2]))
