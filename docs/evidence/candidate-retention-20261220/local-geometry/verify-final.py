"""Independent read-only comparison of the three existing sealed scoreboard arrays."""
import csv,hashlib,io,json,sys
from pathlib import Path
import numpy as np
X=Path('runs/research')
A=X/'astra-fusion-round3-a-20261219a-r1'
M=X/'astra-r7-yolo26m-paired-e20-e40-mature-a-s0-20261220a'
F=X/'astra-one-local-A-geometry-protection-h600-20261220a/formal'
def pin(p,h):
 assert p.is_file() and not p.is_symlink()
 b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==h,p;return b
def read(p,h):return json.loads(pin(p,h))
def npz(p,h):
 pin(p,h)
 with np.load(p,allow_pickle=False) as n:return {k:n[k] for k in n.files}
m=read(M/'complete.json','2b84877d66ce9fddad03d6746a4c68294ba30cab93a6c5ff5cacf8aa996cf311')
f=read(F/'complete.json',sys.argv[1])
assert f['outcome']=='ONE_CORRECTED_A_WBF_LOCAL_GEOMETRY_H600_S0'
assert f['gpu'] is f['test1000'] is f['production'] is f['new_realcredit'] is False
assert f['frozen_pre_nms_membership'] and f['source_scores_unchanged']
b=read(F/'before-labels.json',f['finalized_labels_only_after_seal'])
assert b['labels_read'] is False and b['formal_uses_all_600_in_frozen_order']
for n,h in b['hashes'].items():pin(F/n,h)
A_H={'P13E2':'bef9ea7f82af5c50ad1a2e30e10ed0b1cd837a30c073805bf71b015291d994cd','P2E2':'a471bfec85dddadcd447ff63d56962e891352be110ac2434679a4dca09be9d95'}
out={}
for p,ah in A_H.items():
 assert b['stats'][p]['exact_A_and_exact_T_frames']==600
 s=f['results'][p]
 a=npz(A/f'{p}-paired.npz',ah)
 t=npz(M/f'{p}-stock_e40.npz',m['paired_assets'][f'{p}-stock_e40.npz'])
 q=npz(F/f'{p}-protection-paired.npz',s['paired_sha256'])
 n=a['stems'];assert len(n)==len(set(n))==600 and np.array_equal(n,t['stems']) and np.array_equal(n,q['stems'])
 assert a['ap'].shape==q['ap'].shape==(606,12) and t['ap'].shape==(608,12)
 x,y,z=[d['winners']>=0 for d in (a,t,q)]
 keys={
 'recovered_A_correct_previously_lost': x&~y&z,
 'harmed_T_correct':y&~z,
 'harmed_T_and_A_correct':x&y&~z,
 'T_new_vs_A_retained':~x&y&z,
 'T_new_vs_A_lost':~x&y&~z,
 'extra_new_versus_both':~x&~y&z,
 }
 for k,v in keys.items():assert v.sum(0).tolist()==s['retention_by_iou'][k],(p,k)
 entries=list(csv.DictReader(io.StringIO(pin(F/f'{p}-per-gt-change.csv',s['per_gt_csv_sha256']).decode())))
 coordinates=np.argwhere((x!=y)|(y!=z))
 assert len(entries)==len(coordinates)
 stock_new={k:np.zeros(10,dtype=int) for k in ('retained','lost')}
 for e,(j,k) in zip(entries,coordinates):
  assert abs(float(e['iou'])-(.50+.05*k))<1e-12
  assert [int(e[v]) for v in ('A_winner_row','T_winner_row','P_winner_row')]==[v['winners'][j,k] for v in (a,t,q)]
  if int(e['stock_independent_input_geometry']):
   assert int(e['stock_Top300_support'])==1
   if not x[j,k] and y[j,k]:stock_new['retained' if z[j,k] else 'lost'][k]+=1
 for label,arr in stock_new.items():
  assert arr.tolist()==s['retention_by_iou']['independent_stock_geometry_T_new_'+label]
 d=q['ap']-t['ap'][:606]
 assert float(d[0,0])==s['vs_T']['delta_pp']
 assert np.array_equal(np.quantile(d[1:601,0],[.025,.975]),s['vs_T']['CI95_pp'])
 assert (y&~z).sum(0).tolist()==s['vs_T']['lost_GT'] and (~y&z).sum(0).tolist()==s['vs_T']['new_GT']
 out[p]={"A_mAP":float(a['ap'][0,0]),"T_mAP":float(t['ap'][0,0]),"G_mAP":float(q['ap'][0,0]),"delta_vs_T_pp":float(d[0,0]),"T_new_vs_A_iou75":int((~x&y)[:,5].sum()),"metrics_iou75":{k:int(v[:,5].sum()) for k,v in keys.items()},"no_A_and_T_hit_lost_all_ious":not keys["harmed_T_and_A_correct"].any(),"all_T_loss_is_T_new_vs_A":np.array_equal(keys["harmed_T_correct"],keys["T_new_vs_A_lost"]),"strict_stock_input_supported_T_new_all_ious":{k:v.tolist() for k,v in stock_new.items()},"s0_compare_unchanged_arrays":True}
print(json.dumps({"final_receipt_sha256":sys.argv[1],"verified_both_pools":out},indent=2))
