"""Readiness only: the fixed Clean1400 S0 core has no launch/CLI or fitter."""
import gzip
import json
import math
from pathlib import Path

IDS={
    'REF26': tuple(range(26)),
    'Mixed25': tuple(i for i in range(26) if i!=19),
    'Clean1400-25': tuple(i for i in range(26) if i!=19)}
WT={'REF26':46.5,'Mixed25':42.5,'Clean1400-25':42.5}

def stream_mapping(path,chunk_size=1<<18):
    """Each item of a top-level mapping; one image/bank row list decoded at a time."""
    path=Path(path)
    ff=gzip.open if path.suffix=='.gz' else open
    dec=json.JSONDecoder(parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite JSON '+x)))
    with ff(path,'rt',encoding='utf8') as f:
        buf='';eof=False
        def more():
            nonlocal buf,eof
            s=f.read(chunk_size)
            if not s:eof=True
            buf+=s
        def trim():
            nonlocal buf
            while not buf.strip() and not eof:more()
            buf=buf.lstrip()
        def token():
            nonlocal buf
            while True:
                trim()
                try:x,j=dec.raw_decode(buf)
                except json.JSONDecodeError:
                    if eof:raise
                    more();continue
                buf=buf[j:]
                return x
        def consume(sign):
            nonlocal buf
            trim()
            if not buf.startswith(sign):raise ValueError('expected '+sign)
            buf=buf[1:]
        consume('{');trim()
        if buf.startswith('}'):
            consume('}')
        else:
            seen=set()
            while True:
                key=token()
                if not isinstance(key,str) or key in seen:raise ValueError('non-string or duplicated source key')
                seen.add(key);consume(':')
                val=token();yield key,val
                trim()
                if buf.startswith('}'):
                    consume('}');break
                consume(',')
        trim()
        if buf:raise ValueError('trailing bytes')

def numeric_bank(records,stems):
    """Compact owned arrays preserve incoming float64, physical row order and exact ties."""
    import numpy as np
    bank={};want=set(stems)
    for k,v in records:
        if k in bank or k not in want:raise ValueError('bad H600 stem identity')
        q=np.asarray(v,dtype=np.float64)
        if not len(q):q=np.empty((0,6),dtype=np.float64)
        if (q.ndim!=2 or q.shape[1]!=6 or not np.isfinite(q).all() or
            ((q[:,0]<0)|(q[:,0]>=12)|(q[:,0]!=q[:,0].astype('int64'))).any() or
            ((q[:,5]<0)|(q[:,5]>1)).any()):
            raise ValueError('bad candidate schema or values')
        bank[k]=q
    if set(bank)!=want or len(want)!=600:raise ValueError('incomplete common H600 bank')
    return bank

def image_s0(raw_by_slot, weights, head, arm):
    """One complete reference image. raw_by_slot uses native banks, except signed LT pre-NMS70."""
    from e05_competition_eval import Box
    from r9_cpu.d2_rt_duplicates_lib import nms
    from postproc_eval import fuse
    from research.r44_production.fusion import make_pool, rerank_pool
    ix=IDS[arm]
    if set(raw_by_slot)!=set(ix) or head.n_features_in_!=32:
        raise ValueError('F1 order or OOF head dimensionality differs')
    def boxes(r):return [Box(int(x[0]),tuple(map(float,x[1:5])),float(x[5])) for x in r]
    raw={i:boxes(raw_by_slot[i]) for i in ix}
    ww=[weights[i] for i in ix]
    if not math.isclose(sum(ww),WT[arm],rel_tol=0.0,abs_tol=1e-12):
        raise ValueError('source capacity differs')
    # YOLO already uses original detector NMS. W FullLocal-A and prevalidated LT70 already merged.
    already=set(range(12))|{15,23,24}
    pp={i:raw[i] if i in already else nms([b for b in raw[i] if b.confidence>=.001],.7) if i==25 else nms(raw[i],.7) for i in ix}
    fused=fuse([pp[i] for i in ix],.75,ww)
    pool, kinds=make_pool(fused,nms(raw[22],.9),nms(raw[21],.7),sum(ww),4)
    return rerank_pool(pool,pp[16],pp[17],kinds,head,'TransferExpanded')
