"""Aggregate private row/GT stage evidence without repeating any replay or evaluation."""
import os,sys,collections,statistics
from pathlib import Path
H=Path.home();V=H/'.local/share/mmd-q-ssd-20261221';D=V/'astra-grid-florence-lineage-1222';sys.path.insert(0,str(V/'dot-pose-final-1222'));from freeze import load,sha,save
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('/envs/fusion/bin/python')
term=load(D/'trace-terminal.json');assert sha(D/'trace.py')==term['source'] and sha(D/'events.private.json.gz')==term['events_sha'] and sha(D/'parity.private.json')==term['parity_sha'] and sha(D/'census.json')==term['census_sha']
events=load(D/'events.private.json.gz');par=load(D/'parity.private.json');cen=load(D/'census.json')
assert len(events)==term['rows'] and len(par)==term['parity_total'] and sum(par.values())==term['parity_pass']
levels={'source_floor':0,'source_invalid_after_clip':0,'clipped_and_wbf_below_target':1,'wbf_geometry_lost':1,'wbf_box_invalid':2,'wbf_score_floor':2,'pre200_exclusion':3,'same_geometry_pool_dedup':3,'nms90_exclusion':4,'post_credit_score_floor':5,'top100_exclusion':5,'final_geometry_without_same_gt_match':6,'actual_same_gt_tp':7}
def section(xs):
 gt=collections.defaultdict(list)
 for x in xs:gt[x['gidx']].append(x)
 grouped=collections.Counter();raw=collections.Counter(x['T']['phase'] for x in xs);control=collections.Counter();cases=collections.defaultdict(list);ranks=collections.defaultdict(list)
 for i,rows in gt.items():
  reached=[q['T']['phase'] for q in rows];b=max(reached,key=lambda r:levels.get(r,-1))
  st='unknown_unresolved_parallel_path' if levels.get(b,-1)<7 and any(y.startswith('unknown') for y in reached) else b
  grouped[st]+=1;cases[st].append(rows[0])
 for r in xs:
  t=r['T'];o=r.get('O');hi=r.get('O_same_row_iou',-1)>=r['tau']
  if 'before_credit_rank' in t:
   ranks[t["phase"]].append(t["post_credit_rank"])
  if o:
   g='both_over_native' if hi else 'only_T_over_native'
   control[g]+=1
   for arm,v in [('T',t),('O',o)]:control[g+'|'+arm+'|'+v['phase']]+=1
   if all('wbf_iou' in a for a in [o,t]):
    ct=t['wbf_iou']>=r['tau'];co=o['wbf_iou']>=r['tau'];control[g+'|wbf_pass_T'+str(int(ct))+'_O'+str(int(co))]+=1
   tf=t['phase']=='actual_same_gt_tp';of=o['phase']=='actual_same_gt_tp'
   control[g+'|cluster_final_win_T'+str(int(tf))+'_O'+str(int(of))]+=1
 return {'subject_GT_opportunities':len(gt),'source_row_opportunities':len(xs),'GT_max_proven_stage':dict(grouped),'primary_row_first_loss':dict(raw),'truth_states_new145':{k:sum(x['new145'] for x in c) for k,c in cases.items()},'GT_states_scenes':{k:len({x['scene'] for x in c}) for k,c in cases.items()},'GT_states_classes':{k:dict(collections.Counter(str(x['c']) for x in c)) for k,c in cases.items()},'grid_same_input_index_counterfactual':dict(control),'post_credit_rank_by_row_stage':{k:{'count':len(v),'range':[min(v),max(v)],'median':statistics.median(v)} for k,v in ranks.items()}}
out={}
for p in ['P2E2','P13E2']:
 for alg in ['Grid','Florence']:
  rs=[x for x in events if x['p']==p and x['alg']==alg]
  for t in [.75,.8,.85,.9,.95]:
   out[f'{p}|{alg}|{t}']=section([x for x in rs if x['tau']==t])
  out[f'{p}|{alg}|AGG_GT_X_THRESHOLD']=section([{**x,'gidx':(x['gidx'],x['tau'])} for x in rs])
save(D/'result-r2.json',{'summarizer_sha':sha(Path(__file__)),'terminal':sha(D/'trace-terminal.json'),'aggregate_scope':'Fixed high-IoU geometry first-loss census only; official scores unchanged; do not add threshold counts into distinct targets','parity':dict(passed=term['parity_pass'],total=term['parity_total']),'trace_cpu_s':term['cpu_s'],'trace_wall_s':term['wall_s'],'trace_peak_KiB':term['rss_KiB'],'upstream':cen,'results':out})
print(sha(D/'result-r2.json'),flush=True)
