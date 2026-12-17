"""Geometry-only, synthetic-testable PBJ pair contract. No parent loads, fits or scoring."""
import numpy as np


def bounds(box, shape):
    x1, y1, x2, y2 = map(float, box)
    h, w = shape
    if not 0 <= x1 < x2 <= w or not 0 <= y1 < y2 <= h:
        raise ValueError("not a valid original-image xyxy")
    return x1, y1, x2, y2


def overlap(a, b):
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def fractional(box, shape, stride):
    """Area of the feature cell in the region, covering valid original pixels only."""
    h, w = shape
    x0 = np.arange(0, w, stride)
    y0 = np.arange(0, h, stride)
    x1, y1, x2, y2 = overlap(box, (0, 0, w, h))
    mx = np.maximum(0, np.minimum(x0 + stride, x2) - np.maximum(x0, x1))
    my = np.maximum(0, np.minimum(y0 + stride, y2) - np.maximum(y0, y1))
    return np.outer(my, mx) / stride**2


def sides(box, thickness):
    l, t, r, b = box
    return (
        ((l, t, min(l + thickness, r), b), (l - thickness, t, l, b)),
        ((l, t, r, min(t + thickness, b)), (l, t - thickness, r, t)),
        ((max(r - thickness, l), t, r, b), (r, t, r + thickness, b)),
        ((l, max(b - thickness, t), r, b), (l, b, r, b + thickness)),
    )


def summarize(feat, mask):
    mass = mask.sum()
    if not mass:
        return np.r_[0.0, np.zeros(feat.shape[0])]
    return np.r_[np.log1p(mass), np.einsum("chw,hw->c", feat, mask)/mass]


def paired(feat, a, b, shape, stride=8):
    """Common region is invariant; two ordered summaries reverse exactly on a/b swap."""
    a, b = bounds(a, shape), bounds(b, shape)
    am, bm = (fractional(x, shape, stride) for x in (a, b))
    assert feat.shape[1:] == am.shape == bm.shape
    assert np.isfinite(feat).all()
    ac = fractional(overlap(a,b),shape,stride)
    ma, mb = np.maximum(am-ac, 0), np.maximum(bm-ac, 0)
    def for_box(box, mask):
        z = [summarize(feat,mask)]
        for inner, outer in sides(box, stride):
            z += [summarize(feat,fractional(inner,shape,stride)),
                  summarize(feat,fractional(outer,shape,stride))]
        return np.concatenate(z)
    return summarize(feat,ac),for_box(a,ma),for_box(b,mb)


def antisym(head, c, a, b):
    return head(c,a,b) - head(c,b,a)


def match_delta(ma, mb):
    """Signed symmetric difference and directional harm markers; both rows audited."""
    a, b = np.asarray(ma,dtype=bool),np.asarray(mb,dtype=bool)
    assert a.shape == b.shape == (10,)
    return np.subtract(a.astype('int8'),b.astype('int8')),b&~a,a&~b


def check():
    h,w,s=67,99,8
    coords1=(7.,9.,32.,48.); coords2=(8.,9.,34.,48.)
    rng=np.random.default_rng(20261217)
    f=rng.normal(size=(12,(h+s-1)//s,(w+s-1)//s))
    c,a,b=paired(f,coords1,coords2,(h,w))
    cc,bb,aa=paired(f,coords2,coords1,(h,w))
    assert all(np.array_equal(x,y) for x,y in zip((c,a,b),(cc,aa,bb)))
    c0,x,y=paired(f,coords1,coords1,(h,w))
    assert np.array_equal(x,y)
    def head(c,a,b):
        return a[:10]*np.exp(-b[:10]) + c[:10]
    odd=antisym(head,c,a,b)
    assert np.array_equal(odd,-antisym(head,cc,bb,aa))
    assert not antisym(head,c0,x,y).any()
    q=(0.,0.,float(w),float(h))
    assert fractional(q,(h,w),s).sum()*s*s == h*w
    ab = fractional(coords1,(h,w),s)
    cb = fractional(overlap(coords1,coords2),(h,w),s)
    assert (ab>=cb).all() and ((ab-cb).sum()*s*s == 39)
    ra=np.arange(10)<8;rb=np.arange(10)<7
    delta,lost,gain=match_delta(ra,rb)
    rev,rev_l,rev_g=match_delta(rb,ra)
    assert np.array_equal(delta,-rev) and np.array_equal(lost,rev_g) and np.array_equal(gain,rev_l)
    print("PASS: original-pixel clipping, subcell masks, symmetric common area, exact antisymmetry and directional loss.")


if __name__=='__main__':
    check()
