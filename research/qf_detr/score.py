"""Lock-consistent score; no recalibration, rescoring searches, or GPU."""
import os
from pathlib import Path
import sys
from qf import ROOT,J,annotation,sha,read,write
sys.path.insert(0,str(ROOT))
from e05_competition_eval import Box,score_competition
assert os.environ['CUDA_VISIBLE_DEVICES']==''
v,frames=annotation()
sealed=read(J/'native-receipt.json')
out=J/'predictions.json.gz'
assert sealed['images']==600 and sha(out)==sealed['candidate_sha256']
rows=read(out);assert set(rows)==set(frames)
ids={f['id']:k for k,f in frames.items()}
gt={k:[] for k in frames}
for a in v['annotations']:
    k=ids[a['image_id']]; f=frames[k]; x,y,w,h=map(float,a['bbox'])
    gt[k].append(Box(int(a['category_id']),((x+w/2)/f['width'],(y+h/2)/f['height'],w/f['width'],h/f['height'])))
results={}
for i,name in enumerate(('native','wbf_query','raw_query')):
    p={k:[Box(int(r[0]),tuple(r[1:5]),float(r[-1])) for r in rr[i]] for k,rr in rows.items()}
    assert all(len(items)<=100 for items in p.values())
    results[name]=score_competition(gt,p)
base=results['native']['mAP50-95']
write(J/'report.json',dict(scope='Locked H600; no fit or Test1000',arms=results,
      main_delta_pp={k:100*(v['mAP50-95']-base) for k,v in results.items()},native_primary='NMS70 Top100, all arms'))
