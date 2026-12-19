"""Single frozen whole-instance context crop; no fitting or image access on import."""
from hashlib import blake2b
from math import sqrt
from typing import NamedTuple

CLASSES=(4,5,8)  # sign, bicycle, light; ball 7 stays ordinary supervision
SEED=20261219
class Plan(NamedTuple):
    rect: tuple | None
    reason: str
    target: int | None
    kept: tuple


def token(image_id, epoch, name):
    b=f'{SEED}/{int(image_id)}/{int(epoch)}/{name}'.encode()
    return int.from_bytes(blake2b(b,digest_size=8).digest(),'big')


def area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def inter(a,b):
    return area((max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])))


def cap_box(b,w,h):
    return (max(0,min(w,b[0])),max(0,min(h,b[1])),max(0,min(w,b[2])),max(0,min(h,b[3])))


def target_scale(b,w,h):
    return 1024*sqrt(area(b)/(w*h))


def crop_plan(boxes, labels, w, h, image_id, epoch, *, expert):
    if len(boxes)!=len(labels) or w<=0 or h<=0:
        raise ValueError('source geometry and label identity')
    keep=tuple(range(len(labels)))
    if not expert:
        return Plan(None,'ordinary',None,keep)
    if token(image_id,epoch,'identity-arm')%2:
        return Plan(None,'same_full_image',None,keep)
    classes=sorted({c for b,c in zip(boxes,labels) if c in CLASSES and 0<target_scale(b,w,h)<96})
    if not classes:
        return Plan(None,'no_eligible_small_target',None,keep)
    c=classes[token(image_id,epoch,'class')%len(classes)]
    ix=sorted((target_scale(b,w,h),i) for i,(b,z) in enumerate(zip(boxes,labels)) if z==c and 0<area(b) and target_scale(b,w,h)<96)[0][1]
    bx=boxes[ix]; sc=target_scale(bx,w,h)
    ratio=.60 if sc<32 else .75
    cx,cy=(bx[0]+bx[2])/2,(bx[1]+bx[3])/2
    for f in (ratio,.85):
        cw,ch=round(w*f),round(h*f)
        lx=max(0,min(w-cw,round(cx-cw/2))); ty=max(0,min(h-ch,round(cy-ch/2)))
        rect=(lx,ty,lx+cw,ty+ch)
        contained=[]; cut=False
        for i,b in enumerate(boxes):
            a=inter(rect,b)
            if a==0:continue
            if rect[0]<=b[0]<=b[2]<=rect[2] and rect[1]<=b[1]<=b[3]<=rect[3]:
                contained.append(i)
            else:cut=True;break
        if not cut and ix in contained:
            return Plan(rect,'context_crop',c,tuple(contained))
    return Plan(None,'neighbor_cut_fallback',c,keep)


def kept_xyxy(boxes, plan):
    if plan.rect is None:return tuple(tuple(boxes[i]) for i in plan.kept)
    x,y,*_=plan.rect
    return tuple((boxes[i][0]-x,boxes[i][1]-y,boxes[i][2]-x,boxes[i][3]-y) for i in plan.kept)


def crop_bundle(planes, plan):
    if not planes or len(set(x.size for x in planes))!=1:raise ValueError('unaligned planes')
    return tuple(im.crop(plan.rect) for im in planes) if plan.rect else tuple(planes)


def bind_train_dataset(dataset, *, expert):
    """Wrap the native pre-transform XYXY loader; never invoked on validation."""
    if dataset.return_masks or dataset.remap_mscoco_category:raise ValueError('exact authorized bbox-only, contiguous MMD contract')
    if not expert:return
    import torch
    from torchvision.tv_tensors import BoundingBoxes
    original=dataset.load_item
    def wrapped(idx):
        im,target=original(idx)
        box=target['boxes']
        labels=target['labels']
        b=box.tolist()
        p=crop_plan(b,labels.tolist(),*im.size,int(target['image_id'].item()),dataset.epoch,expert=True)
        if p.rect is None:return im,target
        assert set(target)<={'boxes','labels','image_id','idx','area','iscrowd','orig_size'},target.keys()
        im,=crop_bundle((im,),p)
        t=dict(target)
        select=torch.tensor(p.kept,dtype=torch.long)
        for k in ('labels','area','iscrowd'):t[k]=target[k].index_select(0,select)
        t['boxes']=BoundingBoxes(torch.tensor(kept_xyxy(b,p),dtype=box.dtype),format='XYXY',canvas_size=(im.height,im.width))
        t['orig_size']=target['orig_size'].new_tensor(im.size)
        return im,t
    dataset.load_item=wrapped


def project_append(frame_rows, stream):
    """Only filtering before mature member ingress; original scores/coords/order retained."""
    if stream not in ('all12','target3'):raise ValueError(stream)
    if any(len(x)!=6 or isinstance(x[0],bool) or int(x[0])!=x[0] or not 0<=x[0]<12 for x in frame_rows):
        raise ValueError('native raw class,cx,cy,w,h,score bank required')
    return [row for row in frame_rows if stream=='all12' or row[0] in CLASSES]
