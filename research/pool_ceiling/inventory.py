"""Build public provenance tables from frozen metadata, never from competition data."""
import json
import subprocess
from pathlib import Path
from audit import inputs,save,P
import audit
from types import SimpleNamespace
import sys

audit.local=Path(sys.argv[1]);audit.remote=Path(sys.argv[2]);audit.out=Path(sys.argv[3])
audit.args=SimpleNamespace(pilot=None)
records=inputs()[-1]
prod=Path('docs/evidence/r12-irx-20261213/production')
p=P.read(prod/'complete.json')['arms']['real']['fusion']
r=P.read('research/r38_round8/production_sources.json')
lt=P.read('docs/evidence/r45_production_20261207/registry.json')['R45J-P13']['r45_candidates']
w=p['base_weights']+list(p['context_weights'].values())+[v for k,v in p['streams_after_context']]
assert len(w)==26 and sum(w)==46.5
new={14:('RF Full50','RGB',p['full_inputs']['RFFull']),22:('C4 DEIM-D-FINE-X Full120','RGB',p['full_inputs']['C4Full']),
     23:('LT-DETR Final6300','RGB',lt['R45Final']),24:('LT-DETR Best5244','RGB',lt['R45Best']),
     25:('ECDet-X IRX Real Final50 EMA','RGB-IR',p['extra_input'])}
views=[v['id'] for v in r['ordered_baseline'][:12]]+['1024','native','native','full + four windows A','640','1024',
    '1024','1024','1024','1280','1024','1024','1024','1024']
members=[]
for i,v in enumerate(w):
    if i in new:
        name,mod,q=new[i];sha=q['checkpoint_sha256']
    else:
        ck=r['ordered_baseline'][i]['checkpoint'] if i<20 else ['C3','Best'][i-20]
        q=r['checkpoints'][ck]
        name=ck+' '+q['model'];mod=q['modality'];sha=q['sha256']
    full=i in [1,6,7,8,9,10,11,12,14,19,22]
    j=None if i==19 else i-int(i>19)
    members.append(dict(slot=i,model=name,modality=mod,checkpoint_sha256=sha,train=2000 if full else 1400,
        view=views[i],weight=v,proxy_index=j,proxy=None if j is None else records[j],
        correspondence='absent' if i==19 else 'older Train1400' if full else 'RGB ECDet in P13E2' if i==25 else 'historical counterpart',
        extra_role={16:'credit',17:'credit',21:'supplement70',22:'supplement90'}.get(i)))
save('production.json',dict(anchor=P.read(prod/'online.json')['results'][1],streams=members,head=p['head'],
    IRX_H600_separate=dict(path='runs/research/irx-r12-20261213a/train/final_export/final_ema_h600_raw_top300.json',
        sha256='537443f994342e54f44e391e373c24bfd90bcdfe6d3e97ae30b917d902202fec',
        evidence='SSH sha256sum only, never spliced into HG1',
        fixed_S0=P.read(prod.parent/'summary.json')['P13E2'])))
def old(commit,path):
    return json.loads(subprocess.check_output(['git','show',commit+':'+path]))
geo=old('3ad2afa966380712e3008c8bb0040f05fe223b6b','research/geo_expert_oracle/evidence/P13E2.json')
rf=old('38be73e30f6de12e4cc73c7642ef33f3089f1e63','research/rf_night/evidence/score-recovery-result.json')
save('prior.json',dict(geo={k:geo[k] for k in ('ref_sha','trace','rows')},
     RF2=dict(all_ap=rf['all_ap'],g=rf['g']['mAP12'],verdict=rf['verdict'])))
