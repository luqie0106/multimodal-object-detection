"""OCC700 image-only, paired transform. No model, data paths or optimizer."""
from __future__ import annotations
import hashlib
import numpy as np

MEAN = np.array([.485, .456, .406], np.float32)[:,None,None]
STD = np.array([.229, .224, .225], np.float32)[:,None,None]
GRID = (1, 3, 5, 7, 9, 11, 13, 15)
SEED = b"mmd-occ700-a-v1"
SHAPE = (3, 1024, 1024)

def key(step, position, image_id, tag):
    return hashlib.sha256(SEED+b"|"+f"{step}|{position}|{image_id}|{tag}".encode()).digest()

def pixels(box):
    a = np.asarray(box, dtype=np.float64)
    if a.shape != (4,) or not np.isfinite(a).all() or a[2] <= a[0] or a[3] <= a[1]:
        raise ValueError("invalid canonical normalized xyxy guard")
    return (max(0,int(np.floor(a[0]*1024))),
            max(0,int(np.floor(a[1]*1024))),
            min(1024,int(np.ceil(a[2]*1024))),
            min(1024,int(np.ceil(a[3]*1024))))

def intersects(a, b):
    return min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])

def paired(image, *, step, position, image_id, targets, guards):
    """Return (target-side, box-external, diagnostic), or both inputs unchanged.
    Canonical float32 normalized BCHW member; inputs/boxes after the SAME native
    flip. Targets in original criterion order. Guards include ALL official boxes
    (including ignored/crowd/difficult) with one designated original GT index.
    Each targets row is (xyxy, its unique index in guards). No boxes are written.
    """
    if not 7000 <= step < 7700 or position not in (0,1) or image.shape != SHAPE or image.dtype != np.float32:
        raise ValueError("wrong paired training ingress")
    if not np.isfinite(image).all():
        raise ValueError("nonfinite untouched input")
    reg = [pixels(g) for g in guards]
    if any(not (0<=l<r<=1024 and 0<=t<b<=1024) for l,t,r,b in reg):
        raise ValueError("unresolved canonical guarded bbox")
    order = []
    for source_order,(box,gid) in enumerate(targets):
        if (not isinstance(gid,int) or not 0<=gid<len(reg) or
            not np.array_equal(np.asarray(box,dtype=np.float32),np.asarray(guards[gid],dtype=np.float32))):
            raise ValueError("criterion target cannot be joined to official guard bijectively")
        order.append((key(step,position,image_id,f"choice:{source_order}"),source_order,gid))
    if len(set(gid for _,_,gid in order)) != len(order):
        raise ValueError("ambiguous duplicate target identity in guarded boxes")
    def unapply(rect):
        l,t,r,b=rect
        return np.rint(np.clip(image[:,t:b,l:r]*STD+MEAN,0.,1.)*255).astype(np.float32)
    for _,_,gid in sorted(order):
        l,t,r,b=reg[gid]; bw,bh=r-l,b-t
        if min(bw,bh)<24:
            continue
        ww,hh = int(round(bw*.31)),int(round(bh*.73))
        tt=t+(bh-hh)//2
        ll=l if key(step,position,image_id,"side")[0]%2==0 else r-ww
        rg=(ll,tt,ll+ww,tt+hh)
        if any(intersects(rg,g) for j,g in enumerate(reg) if j!=gid):
            continue
        if not .20 <= ww*hh/(bw*bh) <= .25:
            continue
        yy,xx=np.indices((hh,ww))
        ramp=np.minimum(np.minimum(xx+1, ww-xx),np.minimum(yy+1,hh-yy))
        alpha=np.minimum(1.,ramp.astype(np.float32)/4)[None]
        # Same image-constant neutral value, not computed from target/background.
        fill=np.float32(127)
        p=unapply(rg)
        mag=float(np.abs(np.rint(p + (fill-p)*alpha)-p).mean())
        if mag<6.0:
            continue
        def background_boxes():
            # Fixed 8×8 grid with stable, treatment-independent traversal order.
            out=set()
            for i in GRID:
                for j in GRID:
                    x,y=round((1024-ww)*i/16),round((1024-hh)*j/16)
                    out.add((x,y,x+ww,y+hh))
            return sorted(out,key=lambda b:(key(step,position,image_id,f"bg:{b}"),b))
        for bg in background_boxes():
            if any(intersects(bg,g) for g in reg):
                continue
            q=unapply(bg)
            mb=float(np.abs(np.rint(q + (fill-q)*alpha)-q).mean())
            if not .80 <= mb/mag <= 1.25:
                continue
            def blend(rect, px):
                ol,ot,or_,ob=rect
                z=image.copy()
                z[:,ot:ob,ol:or_]=((np.rint(px+(fill-px)*alpha)/np.float32(255))-MEAN)/STD
                return z
            return blend(rg,p),blend(bg,q),dict(active=True,area=ww*hh,
                fraction_bbox=ww*hh/(bw*bh),target_l1=mag,outside_l1=mb,
                side="left" if ll==l else "right",registry_index=gid)
    return image,image,dict(active=False)

def test_fixture():
    # Non-operational numeric transform fixture; not a real training update.
    rng=np.random.default_rng(625)
    a=(rng.integers(0,256,SHAPE,dtype=np.uint8).astype(np.float32)/255.-MEAN)/STD
    g=[(.2,.3,.4,.5),(.6,.15,.7,.28)]
    x,y,r=paired(a,step=7000,position=0,image_id=17,targets=[(g[0],0)],guards=g)
    xx,yy,rr=paired(a,step=7000,position=0,image_id=17,targets=[(g[0],0)],guards=g)
    assert r==rr and r["active"] and .80<=r["outside_l1"]/r["target_l1"]<=1.25
    assert np.array_equal(x,xx) and np.array_equal(y,yy)
    mx,my=np.any(x!=a,axis=0),np.any(y!=a,axis=0)
    assert mx.any() and my.any() and not (mx&my).any()
    assert paired(a,step=7000,position=0,image_id=17,targets=[(g[0],0)],guards=[*g,(0.,0.,1.,1.)])[2]["active"] is False
    try:paired(a,step=7000,position=0,image_id=17,targets=[(g[0],1)],guards=g)
    except ValueError:pass
    else:raise AssertionError("incorrect target join not rejected")
    subpixel=(g[0][0]+1.e-5,*g[0][1:])
    assert pixels(subpixel)==pixels(g[0])
    try:paired(a,step=7000,position=0,image_id=17,targets=[(subpixel,0)],guards=g)
    except ValueError:pass
    else:raise AssertionError("quantization hides pre-rounding target mismatch")
    print("OCC700_OVERLAY_NUMERIC_FIXTURE_PASS (not actual model update)")

if __name__=="__main__":
    test_fixture()
