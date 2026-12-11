"""Read completed A trace only: paired WBF changes and novelty relative to input plus final coordinates."""
import json,time
from pathlib import Path
O=Path('/home/luqie/projects/mmd/runs/ops/frozen-inference-20261211');start=time.process_time()
rows=[json.loads(x) for x in (O/'A/gt-stages.jsonl').read_text().splitlines()];out={}
for t in (.9,.95):
    ss=['input','wbf','pre200','pool','ranked','nms','final']
    r={'novel_relative_original_input_and_final':0,'novel_retention':dict.fromkeys(ss,0),'paired_old_WBF_lost':0,'paired_new_WBF_gained':0}
    for x in rows:
        a=x['original'];b=x['hflip'];novel=x['flip_input']>=t and a['input']<t and a['final']<t
        r['novel_relative_original_input_and_final']+=int(novel)
        for k in ss:r['novel_retention'][k]+=int(novel and b[k]>=t)
        r['paired_old_WBF_lost']+=int(a['wbf']>=t and b['wbf']<t)
        r['paired_new_WBF_gained']+=int(a['wbf']<t and b['wbf']>=t)
    out[str(t)]=r
out['cpu_s']=time.process_time()-start
(O/'A/paired-stage-detail.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
