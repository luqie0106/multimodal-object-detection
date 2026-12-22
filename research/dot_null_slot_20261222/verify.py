"""Independent readback: checksums, checkpoint continuity, score arithmetic, winner receipts. No fusion/evaluation."""
import sys,os,json,hashlib,gzip,math
from pathlib import Path
from collections import Counter
import numpy as np
H=Path.home();root=H/'projects/mmd/runs/research';o=H/'.local/share/mmd-q-ssd-20261221/dot-null-slot-20261222';base=root/'dot62-h2x-depth-ordinal-p1-20261221a/score'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
s=read(o/'result.json');q=read(o/'before-labels.json');assert sha(o/'before-labels.json')==s['blind_seal']
r=read(base/'complete.json');out={}
ledger=root/'dot62-blank-search-20261221/mature-ledger.json'
assert sha(ledger)=='e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6'
lab=read(ledger);cls=np.array([v['c'] for v in lab]);assert len(cls)==4028
for p in ('P2E2','P13E2'):
 z=q['predictions'][p];st=[];count=0;n=0;rows=0;sc=s['pools'][p]
 for f,label in sorted(z['batches'].items()):
  t=o/'private'/f;ss=read(t.with_suffix('.sha'));assert sha(t)==ss['sha256']==label
  assert ss['script_sha256']==sha(o/'replay.py');chunk=read(t)
  assert chunk['maxdiff']<=1e-10 and len(chunk['batch'])==20
  st.extend(i for i,_ in chunk['batch']);count+=chunk['exact'];rows+=sum(len(b) for _,b in chunk['batch']);n+=1
 assert len(st)==len(set(st))==600 and n==30 and count==z['exact_A_images']
 assert z['slot_weights']['null']==z['slot_weights']['A']+[2.0] and z['null_native_rows']==0
 b=base/f'{p}-E10.npz';assert sha(b)==r['pinned_asset_arrays'][b.name];a=o/'private'/f'{p}-null-scores.npz'
 with np.load(a,allow_pickle=False) as e,np.load(b,allow_pickle=False) as v:
  assert e['stems'].tolist()==v['stems'].tolist()==st
  assert e['winners'].shape==(4028,10) and e['per_class'].shape==(12,10)
  assert abs(e['per_class'].mean()-sc['null_mAP_pct'])<1e-9 and abs(v['per_class'].mean()-sc['baseline_mAP_pct'])<1e-9
  assert abs(sum(sc['per_class_delta_pp'].values())/12-sc['delta_pp'])<1e-9
  x,y=e['winners']>=0,v['winners']>=0
  assert ((x&~y).sum(0)==sc['TP_gain']).all() and ((~x&y).sum(0)==sc['TP_loss']).all()
  assert np.array_equal(np.asarray([v[p]['wins'] for v in lab],dtype=bool),y)
  by_class={c:{'gained':(x[cls==c]&~y[cls==c]).sum(0).tolist(),'lost':(~x[cls==c]&y[cls==c]).sum(0).tolist()} for c in s['classes']}
  out[p]={'TP_by_class_and_iou':by_class,'batches':n,'unique_images':len(set(st)),'A_bitwise_exact_images':count,'null_final_rows':rows,'gt_by_threshold':list(x.shape),'class_by_threshold':list(e['per_class'].shape),'score_npz_sha256':sha(a),'archived_baseline_npz_sha256':sha(b),'E05_class_average_and_TP_check':'PASS'}
print(json.dumps({'result_sha256':sha(o/'result.json'),'blind_seal_sha256':sha(o/'before-labels.json'),'independent_process':'PASS','pools':out},ensure_ascii=False,indent=2))
