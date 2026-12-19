"""Separate future guarded CPU score: B slot only, fixed L E6/other 25 sources."""
import argparse,gzip,importlib,json,os,sys
from collections import Counter
from pathlib import Path
import numpy as np
import b_night_score_common as B

OLD=Path.home()/'projects/mmd/runs/research/astra-detector-cpu-20261219a'
PIN={'P2E2':'00620e3393f70c831f4da9a5cfb6d985064169287f50e266e2e91039ce3642da',
     'P13E2':'184df40450a8373bf120ea6b5a2d708c44988cf165629dfb24ae1e2ea6b7b9de'}
APR=['R_RPN','R_Mix','U_Mix']
OLD_SINGLE_SHA='9384203186493c30b1de71bbfa91625aaece377079b73a8a7c971669496eff65'
TRUTH_REL='runs/val/mmd-r9b/joint-v1/truth.json.gz'
TRUTH_SHA='3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d'
SCORE_SOURCE='9ed0ad9c748fbe45b0e377956a155a4a8913914fe9453b9f78528a74b800fbfd'

def boxes(z,Box,valid):
    x=[Box(int(v[0]),tuple(float(q) for q in v[1:5]),float(v[5])) for v in z]
    B.require(all(valid(q) for q in x) and all(int(v[0])==v[0] for v in z),'legal native class/geometry score')
    return x

def one_fixed_slot(root,bank,out,guard,requested_after_gpu_digest,*,permit,seal):
    """Caller supplies separate approved release+guard; official E05 is downstream of all hashes."""
    import b_night_score_common as E
    B.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={6}
        and not out.exists(),'original one-core CUDA-hidden mature scorer')
    B.require(seal==E.j(E.pinned(bank/'sealed-h600.json',requested_after_gpu_digest)) and
            seal['images']==600 and not seal['h600_labels_read'] and seal['endpoint']==B.E10_SHA and
            seal['scope']=='B_HYBRID' and seal['original_pool_refs']==PIN,

            'exact independently archived B eval')
    out.mkdir(mode=0o700)
    try:return _proper_replay(root,bank,out,guard,permit,seal,requested_after_gpu_digest)
    except Exception as e:
        E.pub(out/'engineering-stop.json',dict(exception=repr(e),weights_and_candidates_preserved=True,no_rerun=True))
        raise

def _proper_replay(root,bank,out,guard,permit,seal,requested_after_gpu_digest):
    import b_night_score_common as E
    fit=E.j(E.pinned(bank/'fit-seal.json',seal['fit_seal_sha256']))
    u=fit['independent_u']
    B.require(u['name']=='U-final-raw.pth' and u['parent_sha256']==B.E10_SHA and u['updates']==1400
         and u['arm']=='U' and fit['updates_per_arm']==1400 and (bank/u['name']).stat().st_size==u['bytes'],
         'missing genuine independently exported complete U weight')
    E.pinned(bank/u['name'],u['sha256'])
    sys.path.insert(0,str(root))
    p=root/'runs/research/astra-codetr-l6-b10-append-dual-20261218a/e6_mature_replay.py'
    E.pinned(p,SCORE_SOURCE);sys.path.insert(0,str(p.parent))
    prior=importlib.import_module('e6_mature_replay')
    E.pinned(prior.CORE,prior.CORE_SHA)
    core=prior.mod(prior.CORE,'same_ler_b_roi_scope');core.OUT=out
    B.require(len(core.stems)==600 and len(core.labels)==25,'exact mature pool')
    from e05_competition_eval import Box,valid_box,score_competition,top_predictions
    original_l,_=prior.bank(core)
    sources={k:{} for k in APR};single={k:{} for k in ('Q32',*APR)}
    hist=Path(permit['historical_manifest']).resolve(strict=True)
    proof=E.j(E.pinned(hist,seal['historical_manifest_sha256']))
    with gzip.open(E.pinned(OLD/'full/Q32raw.json.gz',proof['q32raw_sha256']),'rt') as f:old_raw=json.load(f)
    B.require(set(old_raw)==set(core.stems),'exact Q32 raw baseline coverage')
    for i,s in enumerate(core.stems):
        if i%20==0:guard()
        p=E.pinned(bank/(s+'.npz'),seal['sha256_by_stem'][s])
        with np.load(p,allow_pickle=False) as npz:
            B.require(np.array_equal(npz['Q32__pool'],np.asarray(old_raw[s],dtype='d')) and
                      len(npz['lineage_U'])<=300 and len(npz['lineage_R'])<=300,'full exact raw candidate identity and 300 rows')
            for k,v in single.items():
                x=boxes(npz[k+'__native'],Box,valid_box)
                v[s]=top_predictions(x)  # Original SINGLE E05 no production confidence cutoff.
            for k,v in sources.items():
                x=boxes(npz[k+'__pool'],Box,valid_box)
                B.require(len(x)<=300,'actual fusion ingress separate from native Top100')
                v[s]=core.nms(x,.70)
    del old_raw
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
    # Reproduce Codex's single-model Q32 tie/image order from that exact authority,
    # not from the mature-pool stage's potentially different stem sorting.
    _,gt,_,_,_=core.evaluation()
    with gzip.open(E.pinned(root/TRUTH_REL,TRUTH_SHA),'rt') as f:native_stems=list(json.load(f)['truth'])
    B.require(set(native_stems)==set(gt) and all(set(v)==set(gt) for v in single.values()),'native H600 image set')
    labels={s:gt[s] for s in native_stems}
    independent={k:score_competition(labels,{s:v[s] for s in native_stems}) for k,v in single.items()}
    old_single=E.j(E.pinned(OLD/'full/Q32.json',OLD_SINGLE_SHA))['all']
    new=independent['Q32']
    B.require(abs(new['mAP50-95']-old_single['mAP50-95'])<1e-12 and
        all(abs(v-old_single['by_iou'][k])<1e-12 for k,v in new['by_iou'].items()),'exact archived historical native mAP and 10 IoU cells')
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
        report[pool]['Q32_archived_baseline_ap']=ref['ap'][0]
        report[pool]['paired_matching_training']=core.delta(done['U_Mix'],done['R_Mix'])
    p=out/'complete.json'
    E.pub(out/'resources.json',guard())
    E.write_atomic(p,(json.dumps({'stage':'S0','scope':'same_B_x2_only','independent_native':independent,
      'pool_report':report,'bank_sha256':requested_after_gpu_digest,'fit_sha256':seal['fit_seal_sha256'],
      'gpu_terminal_sha256':permit['native_gpu_terminal_sha256'],'U_sha256':u['sha256'],
      'parent_sha256':B.E10_SHA,'menu':'Swin-B_E10_Q32_ATSS_RPN','held_out_images':600,
      'gt_read_after_candidates_sealed':True,'test1000':False},
      allow_nan=False,indent=2,default=lambda x:x.tolist())+'\n').encode())
    return B.digest(p)


if __name__=='__main__':
    from score_backend import guarded
    p=argparse.ArgumentParser();p.add_argument('permit',type=Path);p.add_argument('pin')
    a=p.parse_args();print(guarded(a.permit,a.pin,'B_HYBRID',one_fixed_slot))
