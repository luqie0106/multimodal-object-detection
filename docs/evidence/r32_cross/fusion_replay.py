"""Fixed candidate-only replay. Run in original Windows fusion env from project root.

May place this driver and r32_cross_fusion.py in a fresh external scratch directory;
set PYTHONPATH to the project root. Sole write: the specified fresh JSON receipt.
"""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name] = '2'

import joblib
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
import r32_cross_fusion as F
import r29_astra_production as B
import r32_astra as M
from r24_data import unpack, packed
from r32_production import checked, require, sha
from postproc_eval import submit, fuse

# Fixed before looking at predictions. Spans all five archived R31 folds.
INDICES = tuple(range(0,600,60))
R31 = Path('runs/research/mmd-r31-astra')
R29 = Path('runs/research/mmd-r29-astra')
XDIR = Path('runs/research/mmd-r32-astra/study/x-01')
HASHES = {}


def read(path, h):
    path = checked(path,h); HASHES[path.as_posix()] = h
    return M.R.read(path)


def sample(raw, ss):
    return unpack({s:raw[s] for s in ss})


def digest(rows):
    return hashlib.sha256(json.dumps(packed({'s':rows})['s'], separators=(',',':'), allow_nan=False).encode()).hexdigest()


def main(out):
    assert not out.exists() and __debug__; t0=time.monotonic(); F.runtime()
    idx=read('docs/MMD_R14_assets.json','037e8951ddf8c8f59c1ccd4711b477168a83c8f1f398524c5cbb2515c79eb461')
    build=read(R31/'evidence/build.json',M.CFG['r31_build'])
    m=idx['h600']['manifest']; path=checked(m['path'],m['sha256']); HASHES[path.as_posix()]=m['sha256']
    stems=[Path(z).stem for z in path.read_text().splitlines()]; assert len(set(stems))==600
    ss=[stems[i] for i in INDICES]; plan=defaultdict(list); banks={}
    for asset in idx['train1400_assets']:
        n=asset['id']; alias={'RF-native-Final':'F','RT1400-1024':'R','DEIM-Native-Final':'D'}
        if n.startswith('F1/') or n in alias: plan[asset['candidate']['path']].append((alias.get(n,n.split('/')[-1]),asset))
    for p, sources in plan.items():
        data=read(p,sources[0][1]['candidate']['sha256'])
        for name,asset in sources:
            r=data
            for k in (asset.get('json_selector') or '').split('.'):
                if k: r=r[k]
            banks[name]=sample(r,ss)
        del data,r
    recipe=read('mmd_r20_v10.json','3b06b185fb604a53a32d124b4a0254ab28c8b920e35ac556e4661516cc17f1d9')
    parent=sample(read(Path(recipe['reference_report']).parent/'candidates.json.gz',recipe['deimv2']['candidate_sha256']),ss)
    shard=read(R29/'inference/index.json','e72989095f13f7d244120d2efa2d537aeca658cae4b648fa08e3908cad9073b3')['shards']
    cfg=M.H.CFG; local=sample(read(cfg['enhanced'],cfg['enhanced_sha256']),ss)
    raw={k:sample(read(R31/'input'/(n+'.json.gz'),h),ss) for k,(n,h,_) in cfg['sources'].items() if k in ('R6','R7')}
    rawx=sample(read('runs/ops/r28-jobs/mmd-r28-x-1024-cpu3/managed/final/candidates.json.gz',
                     '130487c7593187563636cb9f7ebc6505fad82c10c9a620e40c8d42c2631e57b3'),ss)
    saved={k:sample(read(R31/'predictions'/(k+'.json.gz'),M.CFG['references'][k]),ss) for k in ('V12','Cross','RealCredit')}
    saved['cross200']=sample(read(R31/'cross200.json.gz',build['proposal_sha256']),ss)
    for k,h in [('Cross-Final','7dbc06f2adc45abc2759cffd304b1c79395771a3f385363a4733779f3a8b063c'),
                ('Refit-Final-transfer','626a1f60735ac06fb045ded2898c3bf348dba6ac767c823f2f86d98dedd3acdc')]:
        saved[k]=sample(read(XDIR/'predictions'/(k+'.json.gz'),h),ss)
    xsha='7fef27f5bd1448db790410c5ce8e5819f27c3adc3c2c38d34011293ac083eab9'; xp=checked(XDIR/'features/Refit-Final.npz',xsha); HASHES[xp.as_posix()]=xsha
    with np.load(xp,allow_pickle=False) as z: matrix=z['x']  # never open y
    starts=np.r_[np.flatnonzero(matrix[:,1]==0),len(matrix)]
    assert matrix.dtype==np.float32 and matrix.shape==(119952,32) and len(starts)==601 and starts[0]==0
    folds=read(R31/'evidence/split.json',M.CFG['r31_split'])['folds']; fid={r['stem']:j for j,te in enumerate(folds) for r in te}
    modelrefs=read(R31/'evidence/paired.json',M.CFG['r31_paired'])['models']; oof={}
    for j in set(fid[s] for s in ss):
        p=R31/'models'/f'RealCredit-{j}.joblib'; h=modelrefs[str(p)]; oof[j]=joblib.load(checked(p,h)); HASHES[p.as_posix()]=h
    full=F.load_full(F.DEFAULT_HEAD); assert modelrefs[str(R31/'models/RealCredit-full.joblib')]==F.R31_HEAD
    detail={}
    for i,s in zip(INDICES,ss):
        views=read(R29/'inference'/(s+'.json.gz'),shard[s])['views']
        enhanced=B.enhanced_parent(parent[s],views,[],'A'); assert enhanced==local[s],s
        weights=build['weights']; per=[B.old_nms(banks[n][s],.7) if n in ('R','D','F') else banks[n][s] for n in build['names'][:-1]]+[enhanced]
        assert submit(fuse(per,.75,weights),0)==saved['V12'][s]
        a,b,c=raw['R6'][s],raw['R7'][s],rawx[s]; n6,n7,nx=(B.old_nms(r,.7) for r in (a,b,c))
        actual=F.image_arms(F.ARMS,per,weights,a,b,c,full)
        assert actual[F.FIXED]==saved['Cross'][s]
        fold=oof[fid[s]]; receipt={}
        for name,x in [(F.D,False),(F.WITH_X,True)]:
            rows=M.pretop(F.proposals(per,weights,n6,n7,nx if x else None)); features=M.features(rows,n6,n7)
            if x:
                assert submit(rows,0)==saved['Cross-Final'][s]
                assert np.array_equal(features,matrix[starts[i]:starts[i+1]])  # all 32 ordered columns
            else: assert rows==saved['cross200'][s]
            # Legacy R31 study's two credit blocks were individually cast before the final column_stack.
            legacy=np.column_stack((M.H.context(rows),M.H.credit(rows,n6).astype('float32'),M.H.credit(rows,n7).astype('float32'))).astype('float32')
            assert np.array_equal(features,legacy)
            assert M.rerank(rows,fold.predict(legacy))==saved['Refit-Final-transfer' if x else 'RealCredit'][s]
            # Independent deployment reference: no archived full-head predictions, use R31 study formula directly.
            pred=full.predict(legacy)
            expected=submit([M.Box(b.category,b.xywh,float(np.sqrt(b.confidence*np.clip(u,.001,1)))) for b,u in zip(rows,pred)],0)
            assert actual[name]==expected
            receipt[name]=dict(pretop=len(rows),feature_f32_sha256=hashlib.sha256(features.astype('<f4').tobytes()).hexdigest(),
                               top100_rows=len(expected),full_row_sha256=digest(expected))
        detail[s]=dict(manifest_index=i,fold=fid[s],raw_rows=list(map(len,(a,b,c))),nms_rows=list(map(len,(n6,n7,nx))),
                       enhanced_rows=len(enhanced),fixed_top100_sha256=digest(actual[F.FIXED]),**receipt)
    assert 'torch' not in sys.modules
    report=dict(schema='r32-cross-h600-fixed-sample-v1',passed=True,indices=list(INDICES),folds=sorted(oof),sample=detail,
                scope='10/600 H600 manifest stride 60; sampled rows only; exact Box equality (before .8f), not approximate metrics',
                checks=['production enhanced_parent(A) equals archived FullLocal-A', 'V12 top100 equals R31 archive',
                        'unheaded top100 equals archived Cross (Codex and Astra identical SHA)', 'Cross pretop200 equals R31 archive',
                        'Cross+Final fixed top100 equals R32 archive', 'Cross+Final 32 columns equal archived R32 x matrix slice, bit exact',
                        'both 32-column matrices equal R31 ordered context/R6/R7 derivation', 'original held-out fold heads exactly reproduce R31 RealCredit and R32 Refit-Final-transfer archived rows',
                        'original R31 full-head outputs for both arms equal directly evaluated legacy formula; row fingerprints are new, not archive matches'],
                ap_computations=0,head_fits=0,label_reads=0,detector_forwards=0,test_images=0,torch_imported=False,
                code={**F.CODE,'r32_cross_fusion.py':sha(F.__file__),'fusion_replay.py':sha(__file__)},full_head_sha256=F.R31_HEAD,
                input_files_sha256=HASHES,versions=F.VERSIONS,python=sys.version,seconds=round(time.monotonic()-t0,3),
                peak_working_set=psutil.Process().memory_info().peak_wset,priority='BelowNormal',threads=2)
    with out.open('x',encoding='utf8') as f: json.dump(report,f,indent=2); f.write('\n')


if __name__=='__main__':
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    with threadpool_limits(limits=2): main(Path(sys.argv[1]))
