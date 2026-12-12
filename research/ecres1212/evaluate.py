"""Matched P2/P13 slot, scene-paired bootstrap and predeclared GT diagnostics."""
import argparse,json,sys,time,multiprocessing as mp
from pathlib import Path
run=Path(__file__).resolve().parent
sys.path.insert(0,str(run.parent/'ema1212'))
import score as S
import numpy as np
arm=sys.argv[1]
out=run/arm
S.run=run
S.arm=arm
S.d=d=S.R.load(argparse.Namespace(root=S.root,out=out/'inputs',views=S.ops/'flip-tta-20261211/views',closeout=S.close))
S.P,S.E,S.stems,S.truth,S.nms=[d[k] for k in ('P','E','stems','truth','nms')]
scene={r['stem']:r['scene'] for rows in d['folds'] for r in rows}
scenes=sorted(set(scene.values()));sid=[scenes.index(scene[s]) for s in S.stems]
S.draws=np.random.default_rng(20261207).multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=600)[:,sid]
def rows(folder,tag):
    return S.E.unpack(S.P.read(folder/('final_ema_h600_'+tag+'.json'))['rows'])
ref=rows(S.ec/'final_export','nms70_top100')
pred=rows(out,'nms70_top100')
pred={s:pred[s] for s in ref}
res={'single':S.compare(pred,ref,'ec50')}
print(res,flush=True)
S.write(out/'single.json',res)
from strata import analyze
res['strata']=analyze(S.truth,ref,pred)
raw=rows(out,'raw_top300')
d['cand']['ECDet']={s:S.nms([b for b in raw[s] if b.confidence>=.001],.7) for s in S.stems}
del raw
summary=S.P.read(S.close/'results/summary.json')
for label,cid in S.K.CONTEXTS.items():
    d['original_job']=summary[cid]['job']
    S.streams,S.job=S.R.streams(d,False)
    ctrl=S.E.unpack(S.P.read(S.close/f'results/{cid}/predictions.json.gz'))
    cache=out/(label+'.json.gz')
    if cache.exists():poolbank=S.E.unpack(S.P.read(cache))
    else:
        with mp.get_context('fork').Pool(2) as pool:
            poolbank=dict(pool.map(S.predict,S.stems,chunksize=8))
        S.E.save_bank(cache,poolbank)
    res[label]=S.compare(poolbank,ctrl,label)
    print(label,res[label],flush=True)
    S.write(out/'partial.json',res)
S.write(out/'result.json',res)
