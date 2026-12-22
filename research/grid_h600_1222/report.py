"""Summarize published E05 H600 result; no raw detections or annotation."""
import json,sys
q=json.load(open(sys.argv[1])); print(q['input_stats']);c=q['class_order']
for p in ('P2E2','P13E2'):
 print(p)
 for k in ('A','NULL','O','T','S'):
  v=q['absolute'][p+'-'+k];print(k,*(round(v[u][0],6) for u in ['pct','novel_pct']),[(i,round(v['pct'][j],5)) for i,j in zip(['AP50','AP75','AP85','AP90','AP95'],[1,6,8,9,10])])
 for x in ['T-A','T-NULL','T-O','T-S','O-NULL','S-NULL']:
  v=q['contrasts'][p][x];w=q['witness'][p][x]
  print(x,v['delta_pp'][0],v['novel_pp'][0],v['paired_scene_ci95_pp'],v['gained'],v['lost'],[r['n'] for r in w['strict_native_and_final']],sorted([(k,round(a,5)) for k,a in zip(c,v['per_class_pp'])],key=lambda a:-a[1])[:5])
for x in ('T-A','T-NULL','T-O','T-S'):
 print(x,{k:[r['n'] for r in z] for k,z in q['both_pools'][x].items()})
 for k,z in q['both_pools'][x].items():
  if 'strict' in k:print(' details',[(i,v) for i,v in zip(q['by_iou'],z) if v['n']])
print(q['resources'],q['seal'])
