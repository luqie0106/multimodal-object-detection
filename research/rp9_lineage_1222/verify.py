"""Independent source/aggregate cross-read; no labels, model, training or GPU."""
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]);r=json.loads((p/'audit.json').read_bytes());m=json.loads((p/'probe.json').read_bytes())
assert r['GT']==5296 and len(r['classes'])==12 and len(set(r['classes']))==12 and abs(r['native_AP_pct']-15.306194045487324)<1e-9
assert list(m['class_names'])==r['classes'] and m['implementation']==r['hashes']['rp9.py'] and m['class_head_sha']==r['hashes']['adapt_cls.pth'] and m['weight_sha']==r['hashes']['rp9.pth']
for t,d in r['opportunities'].items():
 for k,cell in d.items():
  for n,x in cell.items():assert len(x['class'])==12 and sum(x['class'])==x['GT'] and x['scenes']<=x['GT']
  assert cell['rp_neither_O_nor_C']['GT']+cell['shared_with_O_or_C']['GT']==cell['rp']['GT']
 for n,x in d['all'].items():assert sum(d[u][n]['GT'] for u in ['strict_absent','geometry_present_class_absent','already_same'])==x['GT']
assert len(m['rows'])==4
for s in m['rows']:
 assert s['archive_rows']==s['current_rows'] and s['matched_same_class']['0.5']==s['archive_rows'] and s['matched_same_class']['0.95']<=s['archive_rows']
exact95=sum(s['matched_same_class']['0.95'] for s in m['rows']);total=sum(s['archive_rows'] for s in m['rows']);assert exact95==367 and total==368
h=lambda n:hashlib.sha256((p/n).read_bytes()).hexdigest()
print(json.dumps(dict(outcome='B700_ARRAYS_PASS_CPU_NOT_BIT_EQUIVALENT',cpu_native_geometric_matches_95=exact95,cpu_archive_rows=total,arm_count=1,real_images_cpu=4,scenes_b700=r['B700_scenes'],all_GTs=r['GT'],per_threshold_closures=True,probe_sha=h('probe.json'),audit_sha=h('audit.json')),indent=2))
