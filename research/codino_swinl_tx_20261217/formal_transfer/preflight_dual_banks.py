"""Independent CPU candidate-only validation before scoring immutable banks."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path

from formal import digest


def check_pair(n,r):
    def ident(a):
        return a['image_id'],a['image'],tuple(a['original_wh'])
    if ident(n)!=ident(r):
        raise ValueError('native/raw image, basename or original geometry differs')
    for bank,k in ((r,300),(n,len(n['raw_ranks']))):
        q,l,f,b,s=(bank[x] for x in ('query_ids','labels','flat_ids','boxes','scores'))
        if not all(len(v)==k for v in (q,l,f,b,s)) or len(set(f))!=k:
            raise ValueError('bank length or row identity differs')
        for q0,l0,f0,b0,s0 in zip(q,l,f,b,s):
            if (any(type(v) is not int for v in (q0,l0,f0))
                    or not 0<=q0<900 or not 0<=l0<12 or f0!=q0*12+l0
                    or len(b0)!=4 or not all(math.isfinite(v) for v in b0)
                    or not 0<=s0<=1):
                raise ValueError('invalid 12-class/query geometry readout')
    if len(n['raw_ranks'])>100 or len(set(n['raw_ranks']))!=len(n['raw_ranks']):
        raise ValueError('invalid native Top100 capacity or duplicate raw identity')
    for j,k in enumerate(n['raw_ranks']):
        if type(k) is not int or not 0<=k<300:
            raise ValueError('invalid exact mapping into raw rows')
        for f in ('flat_ids','query_ids','labels','boxes'):
            if n[f][j]!=r[f][k]:
                raise ValueError('native row is not exactly mapped to its pre-softNMS source')
    if any(a<b for a,b in zip(r['scores'],r['scores'][1:])):
        raise ValueError('raw bank lost native topk order')


def read_pair(root, epoch):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise PermissionError('this candidate-only audit is CPU-only')
    from export_milestone_dual import CATEGORIES
    from score import VAL_SHA
    if epoch not in (10,20,24):
        raise ValueError('no new raw bank for epoch6; use the existing native-only artifact')
    s=json.loads((root/'dual-bank-export.json').read_text())
    if (s['epoch']!=epoch or s['status']!='MILESTONE_NATIVE_AND_RAW_COMPLETE'
          or s['annotation_identity']!=VAL_SHA or tuple(s['classes'])!=CATEGORIES
          or s['images']!=600 or s['model_forwards']!=600):
        raise ValueError('not the exact frozen H600 native/raw export protocol')
    N=root/'native-top100.jsonl'
    R=root/'raw-top300.jsonl'
    if digest(N)!=s['native_top100_sha256'] or digest(R)!=s['raw_top300_sha256']:
        raise ValueError('immutable candidate bank digest mismatch')
    seen=set();names=set();native=[];raw=[]
    with N.open() as fN,R.open() as fR:
        for n,r in itertools.zip_longest(fN,fR):
            if n is None or r is None:
                raise ValueError('differing image coverage')
            a,b=json.loads(n),json.loads(r)
            check_pair(a,b)
            if a['image_id'] in seen or a['image'] in names:
                raise ValueError('duplicate H600 image identity')
            native.append(a);raw.append(b);seen.add(a['image_id']);names.add(a['image'])
    if len(seen)!=600:
        raise ValueError('incomplete H600 coverage')
    return s,native,raw


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sealed_export',type=Path);p.add_argument('--epoch',required=True,type=int)
    a=p.parse_args()
    s,n,r=read_pair(a.sealed_export,a.epoch)
    print(json.dumps(dict(status='DUAL_CANDIDATE_MAP_VERIFIED',epoch=a.epoch,image_count=len(n),
       checkpoint_sha256=s['checkpoint_sha256'],native_sha256=s['native_top100_sha256'],
       raw_sha256=s['raw_top300_sha256'],labels_read=False),indent=2))
