import json,numpy as np
from pathlib import Path
from collections import Counter
p=Path(__file__).parent
a=json.loads((p/'audit.json').read_text())
gt=np.load(p/'gt_identity.npz',allow_pickle=False)
stems=np.array(gt['key'])[:,0];gc=gt['category']; xy=gt['xyxy']
best=lambda q,k:np.median([v[k] for v in q])
pct=lambda q,k:[round(float(v),5) for v in np.quantile([v[k] for v in q],[.1,.5,.9])]
def iou(row):
    cx,cy,w,h=row['xywh']
    return np.asarray([cx-w/2,cy-h/2,cx+w/2,cy+h/2])
def lookup(g,s):
    repeat=np.flatnonzero((stems==g)&(gc==s['cls']))
    x=iou(s); y=xy[repeat]
    q=np.maximum(0,np.minimum(x[2:],y[:,2:])-np.maximum(x[:2],y[:,:2])).prod(1)
    return max(q/(np.prod(x[2:]-x[:2])+np.prod(y[:,2:]-y[:,:2],axis=1)-q),default=0.)
def witness_flips(v,s,exclude):
    common=np.ones(2,bool)
    if exclude:common=np.array([k not in v['members']+s['members'] for k in ['R6','R7']])
    return np.asarray(v['witness95_total'])[common].sum()>np.asarray(s['witness95_total'])[common].sum()
for pool in ('P2E2','P13E2'):
  wf=np.load(p/(pool+'-Flat.npz'))['winners']
  print(pool, 'images',a['images'][pool])
  for mod in ('C4','XFinal'):
    for t in (8,9):
      sel=[e for e in a['events'] if (e['pool'],e['key'],e['ti'],e['stage'])==(pool,mod,t,'nms')]
      qa=[(e,z) for e in sel for z in e['pairs']]
      cc=Counter((r['victim']['kind'],r['suppressor']['kind']) for e,r in qa)
      c4geo=Counter({'v_c4_exact':sum(r['victim']['c4_bypass_exact'] for e,r in qa),
                     's_c4_member':sum('C4' in r['suppressor']['members'] for e,r in qa),
                     's_x_member':sum('XFinal' in r['suppressor']['members'] for e,r in qa),
                     'v_x_exact':sum('XFinal' in r['victim']['source_exact'] for e,r in qa),
                     's_top100':sum(r['suppressor']['seat'] is not None for e,r in qa),
                     's_formal_at_t':sum(r['suppressor']['formal_gt'] is not None for e,r in qa),
                     's_formal_at_.5':sum(r['suppressor']['seat'] is not None and bool(np.any(wf[stems==e['stem'],0]==r['suppressor']['seat'])) for e,r in qa),
                     's_uncovered_at_.5':sum(lookup(e['stem'],r['suppressor'])<.5 for e,r in qa),
                     's_eligible_other_t':sum(r['sup_other_eligible_any'] for e,r in qa),
                     'v_credit_gt_sup':sum(r['victim']['credit']>r['suppressor']['credit'] for e,r in qa),
                     'v_p_gt_sup':sum(r['victim']['p']>r['suppressor']['p'] for e,r in qa),
                     'v_witness95_gt_sup':sum(witness_flips(r['victim'],r['suppressor'],False) for e,r in qa),
                     'v_extra_witness95_gt_sup':sum(witness_flips(r['victim'],r['suppressor'],True) for e,r in qa)})
      print(mod,t,'events',len(sel),'pairs',len(qa),'stage pairs',cc)
      print('cat_GT',Counter(e['cls'] for e in sel))
      print(dict(c4geo))
      print('mutual',pct([q for e,q in qa],'mutual'))
      for k in ('p','credit','s0','gt_iou'):
        print(k,'V',pct([q['victim'] for e,q in qa],k),'S',pct([q['suppressor'] for e,q in qa],k))
  U=[r for r in a['control_rows'] if r['pool']==pool and r['ti']==9 and r['victim']['c4_bypass_exact']]
  print('C4 exact victim risk',Counter(r['typ'] for r in U))
  for tag,data in [('all',U),('same', [r for r in U if r['victim']['kind']=='C4' and r['suppressor']['kind']=='WBF' and 'C4' in r['suppressor']['members']])]:
    print(tag,'credit',Counter((r['typ'],'flip' if r['victim']['credit']>r['suppressor']['credit'] else 'keep') for r in data))
    print(tag,'witness',Counter((r['typ'],'flip' if witness_flips(r['victim'],r['suppressor'],True) else 'keep') for r in data))
    harms=[(r['victim']['gt_iou']-r['suppressor']['gt_iou'],r['victim']['credit']-r['suppressor']['credit'],r['mutual']) for r in data if r['typ']=='suppressor_only' and r['victim']['credit']>r['suppressor']['credit']]
    print(tag,'harm example dIoU,dCredit,mutual',max(harms, default='none',key=lambda v:v[1]))
print('resources',a['cpu_s'],a['wall_s'])
