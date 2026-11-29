"""Only the requested A/B/C saved-prediction cross-review; no fusion search."""
import json
import os
from collections import defaultdict
from pathlib import Path
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np
from r14_astra_research import load, read, unpack, metrics, sha, save, KEYS
from r4b_evaluate import rank_diagnostics, scene_resamples
from r9_validate_cpu import weighted_metrics

OUT=Path('runs/val/mmd-r14-cross-review')


def main():
    d=load(members=False);stems=d['stems']
    ca=read('runs/val/mmd-r14-claude/win/ledger.json')
    aa=read('runs/val/mmd-r14-astra/ledger.json')
    entries={
        'A':('runs/val/mmd-r14-astra/predictions/fixed15_F4_n70.json.gz',aa['fixed15_F4_n70']),
        'B':('runs/val/mmd-r14-claude/win/predictions/y3.5_224_rf_final.json.gz',ca['y3.5_224_rf_final']),
        'C':('runs/val/mmd-r14-claude/win/predictions/y3.5_224_rf_best.json.gz',ca['y3.5_224_rf_best'])}
    assert ca['y3.5_224_rf_final']['config']=={'yolo':3.5,'hetero':[['rt',None,2],['native',.7,2],['rf_final',.7,4]]}
    scene=read(d['index']['h600']['scene_groups']['path'])['scene_groups'];groups=defaultdict(list)
    for i,s in enumerate(stems):groups[scene[s]].append(i)
    ordered=sorted(groups);samples=scene_resamples([groups[g] for g in ordered],600,300)
    identity=np.ones(600,int);largest=sorted(ordered,key=lambda g:-len(groups[g]))[:8];omissions=[]
    for g in largest:
        w=identity.copy();w[groups[g]]=0;omissions.append(w)
    novel=set(read(d['index']['h600']['scene_slices']['path'])['novel'])
    out={'protocol':'r14-ABC-direct-paired-review-v1','images':600,'GT':4028,'scene_groups':len(groups),
         'repeats':300,'seed':20261124,'sources':{},'pairs':{},'limitations':'Conditional post-selection intervals; no historical selection or RF Best checkpoint bias correction.'}
    tables={}
    for name,(path,rec) in entries.items():
        bank=unpack(read(path));bank={s:bank[s] for s in stems}
        sc=metrics(d['truth'],bank)
        for k in KEYS:
            rk='mAP50' if k=='AP50' else k
            assert abs(sc[k]-rec['metrics'][rk])<1e-12,(name,k)
        rank,counts,sizes=rank_diagnostics(d['truth'],bank,d['dims'])
        table=weighted_metrics(rank,counts,[identity,*samples,*omissions]);tables[name]=table
        assert max(abs(table[0,i]-sc[k]) for i,k in enumerate(KEYS))<1e-12
        out['sources'][name]={'path':path,'sha256':sha(path),'config':rec['config'],'metrics':sc,'size':sizes,'slices':{}}
        for label,ss in [('novel',[s for s in stems if s in novel]),('shared',[s for s in stems if s not in novel])]:
            out['sources'][name]['slices'][label]=metrics({s:d['truth'][s] for s in ss},{s:bank[s] for s in ss})
    for a,b in [('B','A'),('C','B')]:
        delta=100*(tables[a]-tables[b])
        out['pairs'][a+'-'+b]={'metrics':{k:{'delta_pp':delta[0,i],'ci95_pp':np.quantile(delta[1:301,i],[.025,.975]),
          'positive_fraction':float((delta[1:301,i]>0).mean())} for i,k in enumerate(KEYS)},
          'largest_scene_omission_delta_pp':delta[301:,0],
          'per_class_delta_pp':{c:100*(out['sources'][a]['metrics']['per_class'][c]['AP50-95']-out['sources'][b]['metrics']['per_class'][c]['AP50-95']) for c in out['sources'][a]['metrics']['per_class']}}
    save(OUT/'direct_pairs.json',out)
    print(json.dumps(out['pairs'],default=lambda x:x.tolist(),indent=2))


if __name__=='__main__':main()
