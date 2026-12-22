"""No recompute. Compact validated evidence for the private research branch after scores finish."""
import hashlib,json,statistics,sys
from pathlib import Path
home=Path.home(); root=home/'.local/share/mmd-q-ssd-20261221/truncation-1222/solo'
job=root/'formal-v4'; train=job/'train'; regs=['F12','O','S','T'];pools=['P2E2','P13E2']
def rd(p):return json.loads(p.read_bytes())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()
state=rd(job/'r5-complete.json');assert state['images']==600 and state['receipt_sha256']==sha(job/'out/export-complete.json')
d=rd(train/'training-complete.json');cp=rd(train/'step-0700.json');assert d['cursor']==cp['cursor']==1400 and d['updates']==cp['updates']==700
run={};progress=[json.loads(x) for x in (train/'train-progress.jsonl').read_text().splitlines()]
assert [r['step'] for r in progress]==list(range(1,701))
run['native_checkpoint_sha']=cp['sha256'];run['max_reserved_B']=max(r['reserved'] for r in progress);run['mean_training_step_s']=statistics.mean(r['seconds'] for r in progress)
for stage in ('train','export'):
 jr=rd(job/'r5'/(stage+'.result.json'));tim=[(k,v) for k,v in jr.items() if isinstance(v,(float,int)) and ('time' in k or k in ('started','ended','finished','duration','elapsed'))];run[stage+'_clock']=dict(tim)
rows={};attr=rd(root/'matched-target-attribution.json');pair=rd(root/'paired-official.json')
for arm in regs:
 c=root/('mature-'+arm);z=rd(c/'complete.json');assert z['official_12class'] and z['seal']==sha(c/'before-labels.json');r=z['results']; ent={'single_pct':100*r['native_single']['mAP50-95'],'formal_score_sha':sha(c/'complete.json'),'pools':{}}
 for pool in pools:
  ap=r[pool]['A'];emp=r[pool]['empty_slot'];ent['pools'][pool]=dict(actual_pct=ap['append_pct'][0],delta_vs_A=ap['append_pct'][0]-ap['baseline_pct'][0] if 'baseline_pct' in ap else None,delta_vs_A_new145=ap['new145_pp'],classes_vs_A=ap['class_pp'],gained_vs_A=ap['gained'],lost_vs_A=ap['lost'],score_sha=sha(c/(pool+'-scores.npz')),fused_predictions_sha=sha(c/(pool+'-noGT.json.gz')),empty_slot=emp,strict_by_stage=attr[arm][pool]);ent['pools'][pool]['reported_paired_A']=ap
 rows[arm]=ent
out=root/'final-aggregate.json'
if out.exists():sys.exit(0)
with out.open('x') as f:json.dump(dict(run=run,arms=rows,matched_pairs=pair,matched_target_attribution=attr),f,allow_nan=False,indent=1)
