"""Fixed paired scene uncertainty for the completed Round8 cache study."""
import os,sys
from pathlib import Path
if os.name!='nt': raise RuntimeError('Windows CPU only')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[k]='1'
import argparse
from collections import defaultdict
import numpy as np, psutil
from threadpoolctl import threadpool_limits,threadpool_info
import r15_score as P
import r38_r39_evaluate as E
from r4b_evaluate import rank_diagnostics,scene_resamples
from r9_validate_cpu import weighted_metrics

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=False)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    src=Path('runs/research/mmd-round8/fixed-03/evidence'); report=P.read(src/'report.json'); assert report['exit_code']==0
    spec=P.read('mmd_r38_r39_v16.json'); stems=[p.stem for p in E.validation_images(E.checked(Path('.'),spec['manifest']),Path('.'))]
    truth,dims=E.truth_inputs(Path('.'),spec,stems)
    index=P.read('docs/MMD_R14_assets.json')['h600']; scenes=P.read(E.checked(Path('.'),index['scene_groups']))['scene_groups']; novel=set(P.read(E.checked(Path('.'),index['scene_slices']))['novel'])
    blocks=defaultdict(list)
    for i,s in enumerate(stems): blocks[scenes[s]].append(i)
    assert len(blocks)==364
    samples=[np.ones(len(stems),int),*scene_resamples([blocks[k] for k in sorted(blocks)],len(stems),300)]
    folds=P.read(E.checked(Path('.'),spec['folds']))['folds']; tables={}; slices={}
    names=['V16','best-V16-add4','final-V16-add4','1024-final-V16-add4']
    for name in names:
        p=src/(name+'.json.gz');assert P.sha(p)==report['results'][name]['prediction_sha256']; raw=E.unpack(P.read(p));rows={s:raw[s] for s in stems}
        rank,counts,_=rank_diagnostics(truth,rows,dims);tables[name]=weighted_metrics(rank,counts,samples)
        assert max(abs(tables[name][0,j]-report['results'][name]['metrics'][key]) for j,key in enumerate(P.KEYS))<1e-12
        slices[name]={}
        for label,ss in [('novel',[s for s in stems if s in novel]),('shared',[s for s in stems if s not in novel]),*[(f'fold{j}',[r['stem'] for r in f]) for j,f in enumerate(folds)]]:
            slices[name][label]=dict(images=len(ss),metrics=E.metrics({s:truth[s] for s in ss},{s:rows[s] for s in ss}))
        print(name+' statistics complete',flush=True)
    pairs={}
    for name,ref in [('best-V16-add4','V16'),('final-V16-add4','V16'),('final-V16-add4','1024-final-V16-add4')]:
        d=100*(tables[name]-tables[ref]);pairs[name+' minus '+ref]=dict(delta_pp=dict(zip(P.KEYS,d[0])),ci95_pp={k:list(np.quantile(d[1:,j],[.025,.975])) for j,k in enumerate(P.KEYS)})
    assert 'torch' not in sys.modules
    P.write(out/'report.json',dict(pairs=pairs,slices=slices,scenes=len(blocks),repeats=300,seed=20261124,source_sha256=P.sha(src/'report.json'),statistics_sha256=P.sha(__file__),resource=dict(numeric_threads=threadpool_info(),workers=0,priority=str(psutil.Process().nice()),torch_imported=False),limitations='Conditional on fixed historical predictions; excludes training randomness and model/recipe selection. Shared-scene and historical H600 selection bias remain. V20 excluded from holdout inference.',exit_code=0))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
