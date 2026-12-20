"""Real frozen B94 annotation-only footprint assignment on pinned original H2 P3."""
from collections import Counter,defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import ast,hashlib,json,math,os,resource,sys,time
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

P=Path.home()/'projects/mmd'
R=P/'runs/research'
NATIVE=R/'astra-h2detr-prep-20261217a/v1/upstream/engine/h2detr/decoder.py'
TRAIN_SHA='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
GRID=(128,128)
EPS=.01
SIZE=1024
STRIDE=8
G=1<<30
LEAF='SENTINEL_OWNER_COORDS_ONLY_EXTRA_P3'

def need(x,title):
    if not x:raise ValueError(title)

def sha(v):
    return hashlib.sha256(v).hexdigest()

def pin(path,digest):
    z=path.read_bytes()
    need(sha(z)==digest,f'identity mismatch: {path}')
    return z

def module_frag(source,snames,cvars):
    t=ast.parse(source)
    for name in snames:need(sum(getattr(x,'name',None)==name for x in t.body)==1,name)
    body=[x for x in t.body if getattr(x,'name',None) in snames]
    src=ast.Module(body=body,type_ignores=[])
    exec(compile(src,'<sealed_func_fragment>','exec'),cvars)
    return cvars

def h2_grid(native_sha):
    text=pin(NATIVE,native_sha).decode()
    t=ast.parse(text)
    cls=next(x for x in t.body if isinstance(x,ast.ClassDef) and any(getattr(y,'name',None)=='_generate_anchors' for y in x.body))
    init=next(y for y in cls.body if getattr(y,'name',None)=='__init__')
    prm=dict(zip((q.arg for q in init.args.args[-len(init.args.defaults):]),init.args.defaults))
    need(ast.literal_eval(prm['eps'])==EPS and ast.literal_eval(prm['feat_strides'])[0]==STRIDE,'native eps/stride changed')
    gen=next(y for y in cls.body if getattr(y,'name',None)=='_generate_anchors')
    g={'torch':torch}
    exec(compile(ast.Module(body=[gen],type_ignores=[]),str(NATIVE),'exec'),g)
    z,v=g['_generate_anchors'](SimpleNamespace(eps=EPS),[list(GRID)],device='cpu')
    zz=z[0].numpy();valid=v[0,:,0].numpy()
    xy=np.stack(np.meshgrid(np.arange(128),np.arange(128), indexing='xy'),-1).reshape(-1,2)
    positions=(xy+.5)/128
    # Check true native flatten/analytic mask/center mapping first; use native logits for gradient targets.
    need(np.array_equal(valid,((positions>EPS)&(positions<1-EPS)).all(1)), 'native valid mask does not match CPU geometry')
    need(np.max(np.abs(z[0,valid].sigmoid().numpy()[:,:2]-positions[valid]))<1e-7,'native row/phase mismatch')
    return xy,positions,valid,zz

def exact_panels(source,census):
    # Reuse the original bytes and deterministic 94-pair resolver literally.
    # No stock RPN assigner, reserve simulation, model, or images are rerun.
    v={'Path':Path,'P':P,'ANN':P/'runs/data/mmd-r11-coco/train.json','census':census,
       'defaultdict':defaultdict,'np':np,'math':math,'linear_sum_assignment':linear_sum_assignment,
       'need':need,'torch':torch,'json':json}
    return module_frag(source,('frames','identity'),v)['frames'](TRAIN_SHA)

@dataclass(frozen=True)
class Selection:
    stock: tuple
    extras: tuple
    owner: np.ndarray

def select(boxes,position,xy,valid,allow_halo):
    """One center-based stock auxiliary point per GT; appended footprint positives only."""
    if boxes.dtype!=np.float64:boxes=boxes.astype(np.float64)
    x0,y0=(xy/128).T
    x1,y1=((xy+1)/128).T
    allown=np.zeros(len(position), dtype=np.int32)
    peak=np.zeros(len(position), dtype=np.int16)
    area=[];center=[]
    xp,yp=position.T
    for i,(l,t,r,b) in enumerate(boxes):
        frac=np.maximum(0,np.minimum(x1,r)-np.maximum(x0,l))*np.maximum(0,np.minimum(y1,b)-np.maximum(y0,t))
        touch=frac>0
        allown[touch]=i
        peak+=touch
        area.append(frac)
        # Strict inside GT. Boundary-only contact is never evidence.
        center.append((l<xp)&(xp<r)&(t<yp)&(yp<b))
    owner=np.where(valid&(peak==1),allown,-1).astype(np.int32)
    stock=[]; extras=[]
    for i,b in enumerate(boxes):
        x=(b[0]+b[2])/2;y=(b[1]+b[3])/2
        dist=(xp-x)**2+(yp-y)**2
        basis=np.flatnonzero((owner==i)&center[i])
        ordered=sorted(map(int,basis),key=lambda j:(dist[j],j))
        base=ordered[0] if ordered else -1
        stock.append(base)
        eligible=np.flatnonzero(owner==i) if allow_halo else basis
        ix=sorted((int(j) for j in eligible if j!=base),
                  key=lambda j:(not center[i][j],-area[i][j],dist[j],j))
        extras.append(tuple(ix[:2]))
    # No overlapping positive on the same physical cell across objects, even across classes.
    sel=[j for j in stock if j>=0]+[j for k in extras for j in k]
    need(len(set(sel))==len(sel),'ownership conflict or duplicated positive footprint')
    return Selection(tuple(stock),tuple(extras),owner), np.stack(area),np.stack(center),peak

def box_logit(x):
    return torch.logit(x.clamp(.0001,.9999))
def cxcywh(t):
    return torch.cat(((t[:,:2]+t[:,2:])*.5,t[:,2:]-t[:,:2]),-1)

def gradient_probe(seed_packet,native_prior):
    """No full model/real features/optimizer step. Real guarded cell IDs and GT."""
    (hard,c,hard_q,c_q,boxes,_)=seed_packet
    torch.manual_seed(46)
    x=torch.randn((8,256),dtype=torch.float32,requires_grad=True)
    original_score=torch.nn.Linear(256,12);original_box=torch.nn.Linear(256,4)
    original_before=[m(x).detach().clone() for m in (original_score,original_box)]
    import copy
    aux=tuple(copy.deepcopy(m) for m in (original_score,original_box))
    def loss(q,gt,cl):
        l=aux[0](x[:len(q)].detach());d=aux[1](x[:len(q)].detach())
        p=torch.from_numpy(native_prior[list(q)]).float()
        want=cxcywh(torch.as_tensor(boxes[[gt]],dtype=torch.float32)).repeat(len(q),1)
        y=torch.zeros_like(l);y[:,cl]=1
        return torch.nn.functional.binary_cross_entropy_with_logits(l,y)+torch.nn.functional.smooth_l1_loss(d+p,box_logit(want))
    gt_T,gt_C=hard,c;class_id=int(seed_packet[-1])
    lhs=loss(hard_q,gt_T,class_id);rhs=loss(c_q,gt_C,class_id)
    lhs.backward()
    gr=[float(m.weight.grad.norm()) for m in aux]
    need(len(hard_q)==len(c_q)>0 and all(math.isfinite(g) and g>0 for g in gr),'no matched differentiable extra dose')
    need(x.grad is None and all(m.weight.grad is None for m in (original_score,original_box))
         and all(torch.equal(m(x).detach(),old) for m,old in zip((original_score,original_box),original_before)),
         'frozen stock proposal producer mutated')
    return dict(mode='actual positive row/target ids, synthetic detached feature vectors; cloned class/box tensors only',
                ordinary_branch_bitwise=True,ordinary_branch_grad_untouched=True,freeze_parent_feature_stop_gradient=True,
                positive_dose_each=len(hard_q),class_gradient_l2=gr[0],box_gradient_l2=gr[1],
                objective_difference=float((lhs-rhs).detach()),optimizer_steps=0)

def _json(cmd):
    print(json.dumps(cmd,sort_keys=True,allow_nan=False))

def run(anchor_py,census,native_sha):
    need(os.getenv('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==1,'CPU read-only single core')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    cpu0=time.process_time(); now=time.monotonic()
    xy,pos,valid,prior=h2_grid(native_sha)
    panel=exact_panels(anchor_py,census)
    # Existing pair panel stores resized area-preserving coordinates for RPN.
    # Divide by that view's actual dimensions, instead of reusing its phase; H2
    # warps the same official box to 1024 square. No other coordinate conversion.
    acc={}
    for arm in ('centre','exclusive_footprint'):
        collect=Counter(); by_class=Counter(); by_band=Counter(); scenes=set();images=0;example=None;flip_same=0
        for scene,meta,raw,pm in panel:
            hh,ww=meta['img_shape'][:2]
            bx=raw.numpy().astype(np.float64)/np.array([ww,hh,ww,hh])
            base,areas,centers,peak=select(bx,pos,xy,valid,allow_halo=arm!='centre')
            mirror=bx.copy();mirror[:,[0,2]]=1.-bx[:,[2,0]]
            refl,_,_,_=select(mirror,pos,xy,valid,allow_halo=arm!='centre')
            any_active=False;occ=set()
            for t,c,cl,band in pm:
                kt,kc=base.extras[t],base.extras[c]
                k=min(len(kt),len(kc))
                km=min(len(refl.extras[t]),len(refl.extras[c]))
                flip_same+=int(k==km)
                collect['original_pairs']+=1
                collect['hard_with_ordinary_positive']+=int(base.stock[t]>=0)
                collect['same_image_control_with_ordinary_positive']+=int(base.stock[c]>=0)
                collect['hard_available_before_equalizing']+=len(kt)
                collect['control_available_before_equalizing']+=len(kc)
                collect['common_matched_pairs']+=int(k>0)
                collect['both_get_two']+=int(k==2)
                collect['hard_can_add_without_old_center']+=int(base.stock[t]<0 and len(kt)>0)
                collect['hard_can_add_without_old_center_matched']+=int(base.stock[t]<0 and k>0)
                collect['hard_lacks_extra_after_boundary_or_collision']+=int(not kt)
                collect['hard_has_p3_footprint_overlapping_another_gt']+=int(bool(np.any((areas[t]>0)&(peak>1))))
                collect['extra_per_side']+=k
                collect['halo_points_outside_gt_center_hard']+=sum(not centers[t,j] for j in kt[:k])
                collect['halo_points_outside_gt_center_control']+=sum(not centers[c,j] for j in kc[:k])
                if k:
                    notover=set(kt[:k]+kc[:k]);need(len(notover)==2*k and not (notover&occ),'trial signal shares a cell or GT')
                    need(set(base.stock).isdisjoint(notover),'stock P3 positive changed')
                    occ.update(notover);by_class[str(cl)]+=k;by_band[str(band)]+=k;scenes.add(scene);any_active=True
                    if example is None:example=(t,c,kt[:k],kc[:k],bx,cl)
            images+=any_active
        need(collect['original_pairs']==94,'archived B94 identity drift')
        acc[arm]=dict(geometry=collect,by_class_equalized_extra_positive_rows=by_class,by_scale_equalized_extra_positive_rows=by_band,
          effect_images=images,effect_scenes=len(scenes),normalize_flip_dose_identity_pairs=flip_same)
        if example is not None and arm=='exclusive_footprint':acc[arm]['gradient_fixture']=gradient_probe(example,prior)
    need(not torch.cuda.is_initialized(),'CUDA cannot initialize')
    _json(dict(outcome='MEASURED_B94_EXTRA_POSITIVE_P3_GEOMETRY_AND_ACTUAL_SOURCE_CPU_FIXTURE',
               no_detector_forward=True,no_ap=True,no_images_or_h600_test=True,model_weights_opened=False,train_gpu=False,
               scope='same archived 94 matched pairs; prospective geometry availability, not live encoder logits/false-positive/AP',
               p3_shape=list(GRID),native_valid_cells=int(valid.sum()),source_sha=native_sha,host=dict(
                 cpu_s=time.process_time()-cpu0, wall_s=time.monotonic()-now,
                 peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),arms=acc))
