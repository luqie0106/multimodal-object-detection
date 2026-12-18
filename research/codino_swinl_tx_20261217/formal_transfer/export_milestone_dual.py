"""Future signed milestone export. One true Co-DINO forward, two row banks."""
import argparse
from contextlib import contextmanager
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import textwrap
import time
import types

from continue_entry import NEW, ROOT, boundary, proposed
import epoch_resume_prep as E
import formal as F
from score import VAL_SHA
from verify_e6_source import pinned_read

BODY_SHA = 'fac7c5cdb0dff2f93189a54bdf3f9dfba8f4c2b34cad36aafefb649bd7195c4f'
DETECTOR_SHA = '8a9959b7a563042b10fa2a914ce6fd5cd330232a4edad5ed6785287c97d55b7e'
CATEGORIES = ('person', 'boat', 'animal', 'seat', 'sign', 'bicycle',
              'car', 'ball', 'light', 'garbage can', 'uav', 'tricycle')
MILESTONES = (10,20,24)


def _cpu(t):
    return t.detach().to(device='cpu',copy=True)


class Evidence:
    def __init__(self):
        self.clear()

    def clear(self):
        self.raw=None
        self.keep=None

    def before_softnms(self, results, query_index, flat_index):
        import torch
        if self.raw is not None or self.keep is not None:
            raise RuntimeError('expected exactly one native candidate decode per image')
        self.raw=(_cpu(results.bboxes).float(), _cpu(results.scores).float(),
                  _cpu(results.labels), _cpu(query_index), _cpu(flat_index))
        box,s,label,q,f=self.raw
        assert box.shape==(300,4) and s.shape==label.shape==q.shape==f.shape==(300,)
        assert torch.isfinite(box).all() and torch.isfinite(s).all()
        assert ((0<=s)&(s<=1)).all() and (s[:-1]>=s[1:]).all()
        assert len(f.unique())==300 and q.min()>=0 and q.max()<900
        assert torch.equal(f//12,q) and torch.equal(f%12,label)
        assert ((0<=label)&(label<12)).all()

    def after_softnms(self, keep):
        import torch
        assert self.raw is not None and self.keep is None
        self.keep=_cpu(keep)
        assert self.keep.ndim==1 and self.keep.dtype==torch.int64
        assert len(self.keep.unique())==len(self.keep)<=300
        assert not len(self.keep) or (self.keep.min()>=0 and self.keep.max()<300)

    def records(self, pred, image):
        import torch
        raw_box,raw_s,raw_l,q,f=self.raw
        ranks=self.keep[:100]
        n=pred[:100]
        nbox, ns,nl=_cpu(n.bboxes).float(),_cpu(n.scores).float(),_cpu(n.labels)
        assert len(pred)==len(self.keep) and len(n)==len(ranks)<=100
        assert torch.equal(nbox,raw_box[ranks])
        assert torch.equal(nl,raw_l[ranks])
        assert torch.isfinite(ns).all() and ((ns>=0)&(ns<=1)).all()
        w,h=int(image['width']),int(image['height'])
        # Native source owns clipping; preserve its values. BF16 rescale can
        # leave small rounding tails. Check geometric frame, never edit rows.
        assert (raw_box[...,0::2]>=0).all() and (raw_box[...,1::2]>=0).all()
        assert (raw_box[...,0::2]<=w*1.02).all() and (raw_box[...,1::2]<=h*1.02).all()
        assert (raw_box[:,2:]>=raw_box[:,:2]).all()
        ident=dict(image_id=image['id'],image=image['file_name'],original_wh=[w,h])
        raw=dict(**ident,boxes=raw_box.tolist(),scores=raw_s.tolist(),labels=raw_l.tolist(),
                 query_ids=q.tolist(),flat_ids=f.tolist())
        native=dict(**ident,boxes=nbox.tolist(),scores=ns.tolist(),labels=nl.tolist(),
                    query_ids=q[ranks].tolist(),flat_ids=f[ranks].tolist(),raw_ranks=ranks.tolist())
        return native,raw


@contextmanager
def observe_native_postprocess(head,sink):
    """Copy the exact approved *method* in memory, inserting two read-only taps.

    The actual topk (including ties), decode and Soft-NMS run once unchanged.
    Capturing their local indices avoids a second topk and guessed row IDs.
    No repository source or bundled compiled operator is modified.
    """
    method = head._predict_by_feat_single
    if (not head.loss_cls.use_sigmoid or head.num_classes!=12 or head.num_query!=900
            or head.test_cfg.get('score_thr',0)!=0 or head.test_cfg['max_per_img']!=300
            or head.test_cfg['nms']['type']!='soft_nms' or head.test_cfg['nms']['iou_threshold']!=.8):
        raise ValueError('not the original 900-query / twelve-class Co-DINO export contract')
    fn=method.__func__
    if F.digest(inspect.getfile(fn))!=BODY_SHA:
        raise ValueError('real MMDetection head source no longer matches reviewed native method')
    native=textwrap.dedent(inspect.getsource(fn))
    pre='    if with_nms and results.bboxes.numel() > 0:'
    post='        results = results[keep_idxs]'
    if native.count(pre)!=1 or native.count(post)!=1:
        raise ValueError('capture points disappeared or ambiguous')
    native=native.replace(pre,'    _capture.before_softnms(results, bbox_index, indexes)\n'+pre,1)
    native=native.replace(post,'        _capture.after_softnms(keep_idxs)\n'+post,1)
    scope=dict(fn.__globals__,_capture=sink)
    exec(compile(native,inspect.getfile(fn),'exec'),scope)
    attr=fn.__name__
    had=attr in vars(head)
    previous=vars(head).get(attr)
    setattr(head,attr,types.MethodType(scope[attr],head))
    try:
        yield
    finally:
        if had:setattr(head,attr,previous)
        else:delattr(head,attr)


def read_images(path, train_ids):
    d=json.loads(path.read_text())
    assert set(d)=={'images'} and len(d['images'])==600
    rows=d['images']
    keys={'id','file_name','width','height'}
    assert all(set(x)==keys and type(x['id']) is int and x['width']>0 and x['height']>0 for x in rows)
    assert len({x['id'] for x in rows})==600
    assert len({Path(x['file_name']).stem for x in rows})==600
    names={x['file_name'] for x in rows}
    assert not names&train_ids
    assert all(Path(n).name==n and Path(n).suffix.lower() in ('.png','.jpg','.jpeg') for n in names)
    return rows


def permit(a):
    r=json.loads(a.approval.read_text())
    if (r.get('scope')!='swinl_extension_dual_h600_export'
          or not str(r.get('owner_authorization')).startswith('Sentinel_')
          or r.get('epoch')!=a.epoch or r.get('entry_sha256')!=F.digest(__file__)
          or r.get('extension_plan_sha256')!=F.digest(NEW)
          or r.get('milestone_checkpoint_sha256')!=a.checkpoint_sha256
          or r.get('checkpoint_kind')!='extension_epoch_training_state'
          or r.get('parent_e6_sha256')!=a.parent_e6_sha256
          or r.get('evaluation_authority_sha256')!=VAL_SHA
          or r.get('h600_image_list_sha256')!=F.digest(a.images)
          or type(r.get('gpu_seconds')) is not int or not 30<r['gpu_seconds']<=720
          or r['gpu_seconds']>r.get('remaining_export_gpu_seconds',0)):
        raise PermissionError('distinct reviewed H600 dual export release required')
    sys.path.insert(0,str(ROOT/F.CACHE));from isolate_a import lease
    lease()
    return float(os.environ['MMD_CODINO_GPU_T0'])+r['gpu_seconds']-5


def export(args):
    end=permit(args)
    doc, sha,_=pinned_read(args.checkpoint,args.checkpoint_sha256)
    assert sha==args.checkpoint_sha256
    base=F.config();p=proposed()
    boundary(doc,base,p,args.epoch+1,args.parent_e6_sha256)
    args.root=ROOT
    m,fit,freeze,torch=F.setup(args,base,end)
    import cv2
    from fused_msda import COUNTS
    from ops_bridge import CALLS
    from mmdet.structures import DetDataSample
    assert F.digest(inspect.getfile(type(m)))==DETECTOR_SHA
    assert m.eval_module=='detr' and not m.use_lsj
    E.merge_nonbackbone(doc,m,torch,base['weights_sha256'])
    del doc
    m.cuda().eval()
    m.data_preprocessor._non_blocking=True
    rows=read_images(args.images,{r['file_name'] for r,_ in fit.annotation()})
    args.out.mkdir(parents=True,exist_ok=False,mode=0o700)
    npath,rpath=(args.out/n for n in ('native-top100.jsonl','raw-top300.jsonl'))
    ntmp,rtmp=(n.with_suffix('.part') for n in (npath,rpath))
    sink=Evidence()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    with observe_native_postprocess(m.query_head,sink), torch.no_grad(), \
            ntmp.open('x') as n, rtmp.open('x') as r:
        for image in rows:
            F.require_time(end,2)
            ow,oh=image['width'],image['height']
            im=cv2.imread(str(fit.RGB/image['file_name']),cv2.IMREAD_COLOR)
            assert im is not None and im.shape==(oh,ow,3)
            z=math.sqrt(1024**2/(ow*oh))
            w,h=max(1,round(ow*z)),max(1,round(oh*z))
            im=cv2.resize(im,(w,h),interpolation=cv2.INTER_LINEAR)
            pack=m.data_preprocessor(dict(
                 inputs=[torch.from_numpy(im.transpose(2,0,1).copy()).pin_memory()],
                 data_samples=[DetDataSample(metainfo=dict(
                     img_id=image['id'],img_shape=(h,w),ori_shape=(oh,ow),
                     scale_factor=(w/ow,h/oh),flip=False,flip_direction=None))]),training=False)
            sink.clear()
            old=COUNTS['fused_forward']
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred,=m(pack['inputs'],pack['data_samples'],mode='predict')
            assert COUNTS['fused_forward']>old and not COUNTS['cpu_reference']
            a,b=sink.records(pred.pred_instances,image)
            n.write(json.dumps(a,separators=(',',':'),allow_nan=False)+'\n')
            r.write(json.dumps(b,separators=(',',':'),allow_nan=False)+'\n')
            F.budget_guard(torch,base)
        for stream in (n,r):stream.flush();os.fsync(stream.fileno())
    assert COUNTS['fused_forward']==CALLS['msda']>0 and not COUNTS['fused_backward']
    for a,b in ((ntmp,npath),(rtmp,rpath)):
        os.link(a,b);a.unlink()
    fit.save(args.out/'dual-bank-export.json',dict(status='MILESTONE_NATIVE_AND_RAW_COMPLETE',
        epoch=args.epoch,images=600,model_forwards=600,checkpoint_sha256=sha,
        parent_e6_sha256=args.parent_e6_sha256,annotation_identity=VAL_SHA,
        evaluation_images_sha256=F.digest(args.images),classes=CATEGORIES,
        prec='BF16 AMP, original shared positional decode, original native softNMS',
        native_top100_sha256=F.digest(npath),raw_top300_sha256=F.digest(rpath),
        native_row_mapping='raw rank and flat query×class index',elapsed_s=time.monotonic()-start,
        peak_reserved=F.budget_guard(torch,base),dispatch=dict(COUNTS)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='action',required=True);s.add_parser('describe')
    q=s.add_parser('export');q.add_argument('--epoch',required=True,type=int,choices=MILESTONES)
    for n in ('approval','checkpoint','images','out','checkpoint-sha256','parent-e6-sha256'):
        q.add_argument('--'+n,required=True,type=Path if not n.endswith('sha256') else str)
    a=p.parse_args()
    if a.action=='describe':
        print(json.dumps(dict(owner_release_required=True,epochs=MILESTONES,classes=CATEGORIES,
            e6='reuse old post-soft-NMS native rows only; raw not recoverable; no rerun',
            files=['native-top100.jsonl','raw-top300.jsonl','dual-bank-export.json'],
            entry_sha256=F.digest(__file__)),indent=2))
    else:export(a)
