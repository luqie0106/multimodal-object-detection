"""Future authenticated CPU binder to the fixed mature B+L/Q32 ancestry."""
import gzip
from importlib import util
import json
from pathlib import Path
import sys

import numpy as np
from pool_contract import Row
from seal_frame import digest

CORE='59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea'
L_LOADER='9ed0ad9c748fbe45b0e377956a155a4a8913914fe9453b9f78528a74b800fbfd'
L_BANK='fc86d96b6903b4c12002ed015e428f8f7cac228bfd7678486efa94aff857ad77'
Q_BANK='99022842a959f7b7c10bb333bfa3d2cd57d340168bfc22f13e204d0e308aeb70'
BASE={'P2E2':'00620e3393f70c831f4da9a5cfb6d985064169287f50e266e2e91039ce3642da',
      'P13E2':'184df40450a8373bf120ea6b5a2d708c44988cf165629dfb24ae1e2ea6b7b9de'}
OUTCOMES={'P2E2':60.531859255825275,'P13E2':60.54834948189926}

def checked(p,h):
    if not p.is_file() or p.is_symlink() or digest(p)!=h:raise ValueError('bank identity mismatch: '+str(p))
    return p

def module(p,h,name):
    spec=util.spec_from_file_location(name,checked(p,h));m=util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def gz(path):
    with gzip.open(path,'rt') as f:return json.load(f)

def bind(root,pool):
    from e05_competition_eval import Box
    require_scope=pool in BASE
    if not require_scope:raise ValueError('only fixed P2E2/P13E2 baselines')
    r=Path(root)/'runs/research'
    old=r/'astra-detector-cpu-20261219a'
    maturity=r/'mature-replay-20261217a/joint/core.py'
    l_location=r/'astra-codetr-l6-b10-append-dual-20261218a'
    core=module(maturity,CORE,'canonical_mature_for_aux')
    sys.path.insert(0,str(l_location))
    l_prev=module(l_location/'e6_mature_replay.py',L_LOADER,'canonical_l_for_aux')
    if l_prev.PRED_SHA!=L_BANK:raise ValueError('native L digest did not match anchor')
    l,_=l_prev.bank(core)
    raw=gz(checked(old/'full/Q32raw.json.gz',Q_BANK))
    core.switch(pool)
    if len(core.ww)!=25 or sum(core.ww)!=(38.5 if pool=='P2E2' else 42.5):
        raise ValueError('wrong mature 25-route parent')
    with np.load(checked(old/'pool'/(pool+'-precision.npz'),BASE[pool]),allow_pickle=False) as z:
        if list(z['stems'])!=core.stems or z['ap'].shape[0]!=606 or z['ap'][0,0]!=OUTCOMES[pool]:
            raise ValueError('exact original paired baseline')
    base={}
    reference={}
    for j in range(0,600,30):
        stamps=core.stems[j:j+30]
        d=gz(old/'pool'/f'{pool}-precision-{j:03}.json.gz')
        if set(d)!=set(stamps):raise ValueError('held baseline block stem drift')
        reference.update(core.E.unpack(d))
        for s in stamps:
            b=[Box(int(t[0]),tuple(t[1:5]),float(t[5])) for t in raw[s]]
            ids={id(v):f'Q32:{int(x[6])}:{int(x[0])}' for v,x in zip(b,raw[s])}
            b_sealed=[Row(v,(ids[id(v)],)) for v in core.nms(b,.7)]
            birth=[list(w[s]) for _,w,_ in core.streams]+[list(l[s])]
            history=[[Row(v,(f'OLD:{slot}:{row}',)) for row,v in enumerate(seq)] for slot,seq in enumerate(birth)]
            base[s]=history+[b_sealed]
    core.ww=np.r_[core.ww,[2.,2.]]
    core.labels=list(core.labels)+['L_E6_REAL','Q32']
    return core,base,reference


class PacketBank:
    def __init__(self,p):
        self.p=Path(p)
        self.complete=json.loads((self.p/'complete.json').read_bytes())
        if self.complete['state']!='COMPLETE_NATIVE_AND_BOTH_AUX_CANDIDATE_BANKS' or self.complete['images']!=600:
            raise ValueError('independent candidate bank not completely sealed')
    def __iter__(self):
        return iter(self.complete['frame_sha256'])
    def __getitem__(self,s):
        f=self.p/(s+'.npz')
        p=json.loads((f.with_suffix('.seal.json')).read_bytes())
        if p['stem']!=s or p['archive_sha256']!=self.complete['frame_sha256'][s]:
            raise ValueError('new frame lineage seal inconsistent')
        with np.load(checked(f,p['archive_sha256']),allow_pickle=False) as z:
            return dict(z)
