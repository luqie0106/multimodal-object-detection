"""CPU-only transfer ingest/export contract regressions; no detectors/H600."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import base64
import json
import os
import sys

import cv2
import numpy as np
import torch

import formal_transfer as a
from route_b import witness,sha


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    p=Path(sys.argv[1])
    d=json.loads(p.read_bytes())
    x=cv2.imdecode(np.frombuffer(base64.b64decode(d['base64']),dtype=np.uint8),cv2.IMREAD_COLOR)
    old,meta,b,l=witness(d,1024)
    new,m,bb,ll=a.pack_rgb(x,d['labels'],False)
    assert torch.equal(old,new) and torch.equal(b[0],bb) and torch.equal(l[0],ll)
    for k in meta[0]:
        assert np.array_equal(meta[0][k],m[k]),k
    f,_,bf,_=a.pack_rgb(x,d['labels'],True)
    assert torch.equal(f,new.flip(-1)) and torch.allclose(bf[:,[0,2]], new.shape[-1]-bb[:,[2,0]], atol=.00013,rtol=0)
    r=a.normalized_rows([[0,0,1365,768,.7],[8,4,20,12,.7]], [9,2],1365,768)
    assert r==[[9,.5,.5,1.,1.,.7],[2,14/1365,8/768,12/1365,8/768,.7]]
    try:a.normalized_rows([[0.,0.,1365.1,768,.7]],[9],1365,768)
    except ValueError:pass
    else:raise AssertionError("out-of-bound geometry accepted")
    try:a.normalized_rows([[0,0,1,1,.2],[0,0,2,2,.3]],[1,2],1365,768)
    except ValueError:pass
    else:raise AssertionError("out-of-order native scores accepted")
    with TemporaryDirectory() as z:
        p=Path(z)/'test.json'
        p.write_text(json.dumps({'owner_approval':a.PREP_AUTH}))
        try:a.original_scope(SimpleNamespace(permit=p,permit_sha=sha(p)))
        except ValueError as e:
            if 'distinct future GPU authorization' not in str(e):raise
        else:raise AssertionError("CPU-only token accepted as GPU approval")
    print(json.dumps(dict(actual_cpu_image_1024_preprocessing_exact=True,flip_geometry_verified=True,
        synthetic_output_native_order_verified=True,bounds_and_sort_fail_closed=True,
        cpu_only_authority_cannot_start_gpu=True,gpu=False,fit=False,h600=False,test1000=False),indent=2))


if __name__=='__main__':main()
