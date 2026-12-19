"""One authorized frame -> immutable, reconstructable native/J lineage archive."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def digest(p):
    with Path(p).open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
        return h.hexdigest()


def cpu(t):
    return t.detach().cpu().numpy()


def as_arrays(out):
    import numpy as np
    flat={}
    for k in ('Q_native','Q32','ATSS_native','RoI_native'):
        det,labels=out[k]
        flat[k+'__xyxy_score']=cpu(det.float());flat[k+'__labels']=cpu(labels)
    for k in ('Q_native_raw300','Q32_raw300'):
        boxes,q,labels=out[k]
        flat[k+'__normalized_cxcywh_score']=cpu(boxes)
        flat[k+'__query']=cpu(q);flat[k+'__labels']=cpu(labels)
    for src in ('J_ATSS','J_RoI'):
        j=out[src]
        for k,v in j.items():
            flat[src+'__'+k]=np.asarray(v if isinstance(v,int) else cpu(v))
    for k in ('valid_and_original_hw','batch_hw','fmap_hw','source_binding'):
        flat[k]=np.asarray(out[k])
    flat['query_logits']=cpu(out['query_logits'].float())
    flat['q32_cxcywh']=cpu(out['q32_cxcywh'])
    for k,v in flat.items():
        if v.dtype.kind not in 'Ubiuf' or (v.dtype.kind in 'f' and not np.isfinite(v).all()):
            raise ValueError(f'invalid independently archived value {k}')
    return flat


def sync(p):
    fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def publish(path,write):
    path=Path(path)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.'+path.name+'.')
    try:
        with os.fdopen(fd,'wb') as f:write(f);f.flush();os.fsync(f.fileno())
        os.link(tmp,path);sync(path.parent)
    finally:Path(tmp).unlink(missing_ok=True)


def seal(path,out,*,frame_sha256,weight_sha256,stem,source_sha256):
    import numpy as np
    path=Path(path)
    srcs=(frame_sha256,weight_sha256,source_sha256)
    if not all(len(h)==64 and set(h)<=set('0123456789abcdef') for h in srcs):
        raise ValueError('exact tensor source, immutable input frame and checkpoint identities needed')
    if stem!=path.stem:
        raise ValueError('stem mismatch')
    arrays=as_arrays(out)
    if path.exists() or path.with_suffix('.seal.json').exists():
        raise FileExistsError('no archived frame overwrite')
    publish(path,lambda f:np.savez(f,**arrays))
    seal=dict(stem=stem,archive_sha256=digest(path),bytes=path.stat().st_size,
              frame_sha256=frame_sha256,weight_sha256=weight_sha256,source_sha256=source_sha256,
              shape={k:list(v.shape) for k,v in arrays.items()},dtype={k:str(v.dtype) for k,v in arrays.items()})
    publish(path.with_suffix('.seal.json'),
            lambda f:f.write((json.dumps(seal,indent=1,allow_nan=False)+'\n').encode()))
    return seal
