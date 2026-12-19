"""Separate future guarded CPU score: B slot only, fixed L E6/other 25 sources."""
import gzip,importlib,json,os,sys
from pathlib import Path
import numpy as np
import bridge as B

OLD=Path.home()/'projects/mmd/runs/research/astra-detector-cpu-20261219a'
PIN={'P2E2':'00620e3393f70c831f4da9a5cfb6d985064169287f50e266e2e91039ce3642da',
     'P13E2':'184df40450a8373bf120ea6b5a2d708c44988cf165629dfb24ae1e2ea6b7b9de'}
APR=['R_RPN','R_Mix','U_Mix']
SCORE_SOURCE='9ed0ad9c748fbe45b0e377956a155a4a8913914fe9453b9f78528a74b800fbfd'

def boxes(z,Box,valid):
    x=[Box(int(v[0]),tuple(float(q) for q in v[1:5]),float(v[5])) for v in z]
    B.require(all(valid(q) for q in x) and all(int(v[0])==v[0] for v in z),'legal native class/geometry score')
    return x

def one_fixed_slot(root,bank,out,guard,requested_after_gpu_digest):
    """Caller supplies separate approved release+guard; official E05 is downstream of all hashes."""
    import entry as E
    B.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={6}
        and not out.exists(),'original one-core CUDA-hidden mature scorer')
    seal=E.j(E.pinned(bank/'sealed-h600.json',requested_after_gpu_digest))
    B.require(seal['images']==600 and not seal['h600_labels_read'] and seal['endpoint']==B.E10_SHA,
            'exact independently archived B eval')
    out.mkdir(mode=0o700)
    sys.path.insert(0,str(root))
    p=root/'runs/research/astra-codetr-l6-b10-append-dual-20261218a/e6_mature_replay.py'
    E.pinned(p,SCORE_SOURCE);sys.path.insert(0,str(p.parent))
    prior=importlib.import_module('e6_mature_replay')
    E.pinned(prior.CORE,prior.CORE_SHA)
    core=prior.mod(prior.CORE,'same_ler_b_roi_scope');core.OUT=out
    B.require(len(core.stems)==600 and len(core.labels)==25,'exact mature pool')
    from e05_competition_eval import Box,valid_box,score_competition
    original_l,_=prior.bank(core)
    sources={k:{} for k in APR};single={k:{} for k in ('Q32',*APR)}
    for i,s in enumerate(core.stems):
        if i%20==0:guard()
        p=E.pinned(bank/(s+'.npz'),seal['sha256_by_stem'][s])
        with np.load(p,allow_pickle=False) as npz:
            for k,v in single.items():
                x=boxes(npz[k+'__native'],Box,valid_box)
                v[s]=core.submit(x,0)
            for k,v in sources.items():
                x=boxes(npz[k+'__pool'],Box,valid_box)
                B.require(len(x)<=300,'actual fusion ingress separate from native Top100')
                v[s]=core.nms(x,.70)
    generated={}
    for pool in PIN:
        guard();core.switch(pool);weights=core.ww.copy()
        for k,v in sources.items():
            core.ww=np.r_[weights,2.,2.]
            x={}
            try:
                for i,s in enumerate(core.stems):
                    if i%20==0:guard()
                    q=[y[s] for _,y,_ in core.streams]
                    x[s]=core.compose(q+[original_l[s],v[s]],s,'REF')['REF']
            finally:core.ww=weights
            name=pool+'-'+k
            b={s:[[int(q.category),*map(float,q.xywh),float(q.confidence)] for q in values] for s,values in x.items()}
            p=out/(name+'.json.gz')
            E.write_atomic(p,gzip.compress(json.dumps(b,allow_nan=False,separators=(',',':')).encode(),compresslevel=2))
            generated[name]=B.digest(p)
    E.pub(out/'labels-still-unread-seal.json',dict(scope='all_same_B_slot_S0_predictions_label_free',hashes=generated))
    _,gt,_,_,_=core.evaluation()
    independent={k:score_competition(gt,v) for k,v in single.items()}
    report={}
    for pool,ph in PIN.items():
        guard();core.switch(pool)
        with np.load(E.pinned(OLD/'pool'/f'{pool}-precision.npz',ph),allow_pickle=False) as f:
            B.require(f['stems'].tolist()==core.stems,'original E6 L×2+B E10 Q32×2 baseline')
            ref={k:f[k] for k in f.files}
        done={}
        for k in APR:
            name=pool+'-'+k
            with gzip.open(E.pinned(out/(name+'.json.gz'),generated[name]),'rt') as f:
                x=core.E.unpack(json.load(f))
            done[k]=core.evaluate(x,name)
        report[pool]={k:{**core.stat(v),'delta_vs_Q32_slot':core.delta(v,ref)} for k,v in done.items()}
        report[pool]['paired_independent_geometry']=core.delta(done['R_Mix'],done['R_RPN'])
        report[pool]['paired_matching_training']=core.delta(done['U_Mix'],done['R_Mix'])
    p=out/'complete.json'
    E.write_atomic(p,(json.dumps({'stage':'S0','scope':'same_B_x2_only','independent_native':independent,
      'pool_report':report,'gt_read_after_candidates_sealed':True,'test1000':False},
      allow_nan=False,indent=2,default=lambda x:x.tolist())+'\n').encode())
    return B.digest(p)
