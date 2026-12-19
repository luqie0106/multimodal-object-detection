"""Tiny synthetic end-to-end R16 scope using actual frozen TX serializers."""
import gzip,json,math,tempfile
from collections import Counter
from pathlib import Path

from e05_competition_eval import Box,score_competition
from fusion import tail
from r24_data import write_predictions
from sealed import atomic

a=Box(0,(.50,.50,.10,.10),.96)
same=Box(0,(.50,.50,.10,.10),.85)
u=Box(0,(.90,.90,.08,.08),.90)
d=Box(1,(.05,.07,.10,.10),.75)
c=Counter();out,origin=tail([a],{12:[same,u],13:[d],14:[]},c)
assert origin==[(0,0),(12,1),(13,0)],origin
assert c['changed_images']==1 and c['total_accepted_new']==2 and c['slot12_rejected_duplicate_against_original']==1
assert json.loads(json.dumps(['fixture',origin],allow_nan=False))==['fixture',[[0,0],[12,1],[13,0]]]
with tempfile.TemporaryDirectory() as w:
 p=Path(w);write_predictions(p/'pred.gz',{'fixture':out})
 with gzip.open(p/'pred.gz','rt') as f:z=json.load(f)
 assert len(z['fixture'])==3
 ap=score_competition({'fixture':[a]},{'fixture':out})
 atomic(p/'strict.json',{'event':dict(c),'metrics':ap})
 restored=json.loads((p/'strict.json').read_bytes())
 assert restored['metrics']==ap and restored['event']==dict(c)
 assert math.isclose(ap['mAP50-95'],100/(101*12),rel_tol=1e-14),ap['mAP50-95']
print('PASS actual R16 tail->lineage JSON->prediction gzip->strict metric/count JSON on synthetic clipped donor; no assets read; AP=',ap['mAP50-95'])
