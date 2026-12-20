"""Bounded retention/actual winner audit; no new detector outputs, scores or policy."""
import argparse,csv,fcntl,gzip,hashlib,importlib.util,json,math,os,statistics,sys,time
from pathlib import Path
R=Path.home()/'projects/mmd'; X=R/'runs/research'
Y=X/'astra-round7-yolo26m-p2-stock-e40-20261220a'
N=Y/'r7-paired-cpu-native-20261220a'
A=X/'astra-fusion-round3-a-20261219a-r1'
P=X/'astra-r7-yolo26m-paired-e20-e40-mature-a-s0-20261220a'
F=X/'astra-r7-yolo26m-same-slot-equal-joint-20261220a'
OUT=X/'astra-r7-yolo26m-retention-winner-diagnostic-20261220a'
OWNER='Sentinel_b9208ca60c8881918c8694c8d7b2c38c'
TH=.75;COL=5
APP=('p2_e40','stock_e40')
EXTRA=('replace_p2_e40','replace_stock_e40','joint_e40')
NATIVE={'p2_e40':'b1450a96e98b1474ee7b6c67ed4e8d97bdd27629540877c2b329824dcc6a9259','stock_e40':'735a8f02db4ea8dc79ca7647fcf08cfc9ed2533312ef7ed19507c792361354be'}
P_HASH='2b84877d66ce9fddad03d6746a4c68294ba30cab93a6c5ff5cacf8aa996cf311'
NC_HASH='671ab38004bd8481b2b5fba8d459dfabc9b6ba5f95eccbf011f5d87b8ea58af6'
Q=A.with_name(A.name+'-source')/'run_a.py'
G_SHA='3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d'
D_SHA='28af2194e8ac9171b8c2eac0cbd2aeb5442cb3280ea3662f7a4ea9656bf74188'
POOLS={'P13E2':'1423133c99465cf625584b01b1697a1a32b86ecd3f6b70f3dc484519c93593d9','P2E2':'2100a414d08200248ec9b4729560d95888b452b35d60f45e5eaeeb3592f9cef5'}
def need(v,msg):
 if not v:raise RuntimeError(msg)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for q in iter(lambda:f.read(2**20),b''):h.update(q)
 return h.hexdigest()
def pin(p,h):
 need(p.is_file() and not p.is_symlink() and sha(p)==h,'source sha '+str(p));return p
def read(p):return json.loads(p.read_bytes())
def gz(p):
 with gzip.open(p,'rt') as f:return json.load(f)
def emit(p,write):
 tmp=p.with_name('.'+p.name+'.pending')
 with tmp.open('x',newline='') as f:write(f);f.flush();os.fsync(f.fileno())
 os.link(tmp,p);tmp.unlink()
 return sha(p)
def ecsv(p,fields,rows):
 def write(f):
  w=csv.DictWriter(f,fieldnames=fields,lineterminator=chr(10));w.writeheader();w.writerows(rows)
 return emit(p,write)
def ejson(p,z):return emit(p,lambda f:f.write(json.dumps(z,ensure_ascii=False,sort_keys=True,allow_nan=False)+chr(10)))
def box(E,v):return E.Box(int(v[0]),tuple(v[1:5]),v[5] if len(v)>5 else 1.)
def run(authority,out):
 start=time.monotonic()
 need(authority==OWNER and out==OUT and not out.exists() and Path.cwd()==R,'exact authorized fresh output')
 need(os.getenv('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==1 and Path(sys.executable).resolve().is_relative_to(Path.home()/'miniconda3/envs/fusion'),'fusion single CPU no GPU')
 import numpy as np
 sys.path.insert(0,str(R))
 import e05_competition_eval as E
 pin(Path(E.__file__),'22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2')
 need(E.IOU_THRESHOLDS[COL]==TH,'wrong exact .75 E05 threshold')
 old=read(pin(P/'complete.json',P_HASH));n=read(pin(N/'complete.json',NC_HASH))
 fuel=read(F/'complete.json')
 need(fuel['outcome']=='COMPLETE_YOLO_TRUE_SAME_SLOT_AND_EQUAL_WEIGHT_JOINT_H600_DUAL' and fuel['previous_complete_sha256']==P_HASH and fuel['gpu_seconds']==0,'only admitted pre-produced follow manifests')
 npin=read(pin(N/'pre-label-seal.json',n['pre_label_seal_sha256']))
 pseal=read(pin(P/'pre-label-seal.json',old['pre_label_sha256']))
 fseal=read(pin(F/'pre-label-seal.json',fuel['exact_prelabel_sha256']))
 need(npin['labels_read'] is False and pseal['labels_read'] is False and fseal['labels_read'] is False,'candidate pre-label sealed scope')
 masks=pin(N/'gt-mask.npz',n['gt_mask_sha256'])
 out.mkdir(mode=0o700)
 # All candidate/winner paths are fixed before opening immutable truth; no learning or policy choosing.
 source={k:pin(Y/'h600'/k.split('_')[0]/'e40/candidates.jsonl.gz',z) for k,z in NATIVE.items()}
 gt={s:[box(E,r) for r in v] for s,v in gz(pin(R/'runs/val/mmd-r9b/joint-v1/truth.json.gz',G_SHA))['truth'].items()}
 dims=read(pin(R/'runs/val/mmd-r9b/joint-v1/dimensions.json',D_SHA))
 with np.load(masks,allow_pickle=False) as m:
  stems=m['stems'].tolist();ix=m['gt_index'].tolist();cl=m['class_id'].tolist();sz=m['small_letterbox_equiv_1024'].tolist()
  keys=list(zip(stems,ix));nmask={k:{t:m[k+'_'+t][:,COL].tolist() for t in ('proposal','top100','matched')} for k in APP}
 need(len(keys)==len(set(keys))==4028 and set(stems)==set(gt)==set(dims) and sum(sz)==1365,'matrix/GT manifest')
 need(all(gt[s][i].category==c for (s,i),c in zip(keys,cl)),'exact class/GT id axis')
 small=[j for j,f in enumerate(sz) if f];snapshot={};nrows=[];ncrows=[]
 for k,p in source.items():
  with gzip.open(p,'rt') as f:bank={Path(x['image']).stem:x['rows'] for x in map(json.loads,f)}
  need(set(bank)==set(gt),'original detector stems')
  byimg={}
  for s,targets in gt.items():
   pred=E.top_predictions([box(E,r) for r in bank[s]])
   need(pred==[box(E,r) for r in bank[s][:100]],'global stable E05 Top100 detector order')
   choices={};won={};claim={}
   for rank,b0 in enumerate(pred,1):
    c=sorted([(i0,E.iou(b0.xyxy,g0.xyxy)) for i0,g0 in enumerate(targets) if g0.category==b0.category],key=lambda z:-z[1])
    for i0,v0 in c:
     if v0<TH:break
     choices.setdefault(i0,[]).append((rank,b0.confidence,v0))
    for i0,v0 in c:
     if v0<TH:break
     if i0 not in won:
      won[i0]=rank;claim[rank]=i0;break
   byimg[s]=(choices,won,claim)
  need(all((i in byimg[s][1])==nmask[k]['matched'][j] for j,(s,i) in enumerate(keys)),'native actual E05 one-to-one ledger parity for all 4028')
  countp=count100=0; ranks=[]; gaps=[];ties=0;competition=0
  for j in small:
   s,i=keys[j];g=gt[s][i];stream=[box(E,r) for r in bank[s]]
   need(stream[:100]==E.top_predictions(stream),'original native score ranking not stable')
   mask=[(jj+1,w,E.iou(g.xyxy,w.xyxy)) for jj,w in enumerate(stream) if w.category==g.category]
   good=[z for z in mask if z[2]>=TH];rank=good[0][0] if good else None;kept=bool(rank and rank<=100)
   need(bool(good)==nmask[k]['proposal'][j] and kept==nmask[k]['top100'][j],'sealed proposal coverage parity')
   countp+=bool(good);count100+=kept
   if kept and not nmask[k]['matched'][j]:
    choices,won,claim=byimg[s];competition+=1
    for jj,conf,ov in choices[i]:
     poss=claim.get(jj)
     need(poss is not None and poss!=i,'native eligible ignored target must lose candidate to another true claimant')
     ncrows.append(dict(arm=k,stem=s,gt_index=i,gt_class=E.CLASSES[g.category],correct_class_rank=jj,score=conf,iou_to_target=ov,
                        actual_claimant_gt_index=poss,iou_to_actual_claimant=E.iou(stream[jj-1].xyxy,gt[s][poss].xyxy)))
   if not rank or kept:continue
   w=good[0][1];gwh=dims[s]
   hi=sum(z.confidence>w.confidence for z in stream[:100])
   eq=sum(z.confidence==w.confidence for z in stream[:100]);need(hi+eq==100,'rank loss proof')
   cls100=sum(z.category==g.category for z in stream[:100])
   wronggeo=sum(z.category!=g.category and E.iou(g.xyxy,z.xyxy)>=TH for z in stream[:100])
   cutoff=stream[99].confidence;delta=cutoff-w.confidence
   ranks.append(rank);gaps.append(delta);ties+=eq>0
   other='stock_e40' if k=='p2_e40' else 'p2_e40'
   nrows.append(dict(arm=k,stem=s,gt_index=i,gt_class=E.CLASSES[g.category],gt_side_1024=1024*math.sqrt(g.xywh[2]*g.xywh[3]*gwh[0]*gwh[1])/max(gwh),
                    earliest_correct_class_IoU75_raw_rank=rank,earliest_candidate_score=w.confidence,earliest_candidate_iou=good[0][2],
                    correct_class_qualified_rows_below_cap=len(good),best_correct_class_iou=max(z[2] for z in good),
                    global_rank100_score=cutoff,cutoff_minus_qualifying_score=delta,prefix_strictly_higher_score=hi,prefix_tied_score=eq,
                    prefix_same_class_nonqualifying=cls100,prefix_other_class=100-cls100,prefix_other_class_geometry_iou75=wronggeo,
                    other_arm_has_raw=nmask[other]['proposal'][j],other_arm_has_top100=nmask[other]['top100'][j]))
  snapshot[k]=dict(raw_small_coverage=countp,top100_small_coverage=count100,geometry_coverage_lost_count=len(ranks),
                   rank_min=min(ranks),rank_median=statistics.median(ranks),rank_max=max(ranks),near_ties_count=ties,
                   score_gap_median=statistics.median(gaps),official_top100_matched_small=sum(nmask[k]['matched'][j] for j in small),
                   retained_top100_geometry_but_greedy_competition_small_GT=competition)
 need((snapshot['p2_e40']['raw_small_coverage'],snapshot['stock_e40']['raw_small_coverage'],snapshot['p2_e40']['top100_small_coverage'],snapshot['stock_e40']['top100_small_coverage'])==(664,647,594,616),'independent published direction')
 def rows_winners(pool,k):
  if k=='A':
   bank=gz(pin(A/f'{pool}-noGT.json.gz',POOLS[pool]))
   p=pin(P/f'{pool}-A.npz',old['paired_assets'][f'{pool}-A.npz'])
  else:
   d,proof,rc=(P,pseal['predictions'],old) if k in APP else (F,fseal['outputs'],fuel)
   fn=f'{pool}-{k}-noGT.json.gz'
   bank=gz(pin(d/fn,proof[fn]))
   p=pin(d/f'{pool}-{k}.npz',rc['paired_assets'][f'{pool}-{k}.npz'])
  with np.load(p,allow_pickle=False) as z:
   order=z['stems'].tolist(); w=z['winners'][:,COL].tolist()
  axis=[(s,i) for s in order for i in range(len(gt[s]))]
  need(len(order)==600 and set(bank)==set(stems)==set(order) and set(axis)==set(keys) and len(w)==len(keys),'same exact score ledger')
  y=dict(zip(axis,w));per={}
  for (s,i),idx0 in y.items():
   if idx0>=0:
    need(idx0 not in per.setdefault(s,{}),'two winners with same stored row')
    per[s][idx0]=i
  return bank,y,per
 def detail(bank,s,idx0,g):
  if idx0<0:return {}
  data=bank[s];b=box(E,data[idx0]);arr=sorted(range(len(data)),key=lambda j:-data[j][5]);v=E.iou(b.xyxy,g.xyxy)
  need(b.category==g.category and v>=TH,'stored actual E05 rank/geometry parity')
  return {'stored_ordinal_1based':idx0+1,'official_global_rank_1based':arr.index(idx0)+1,'score':b.confidence,'iou':v}
 def absence(bank,rev,s,i,g,old):
  d=bank[s];x=[box(E,v) for v in d]
  qualify=[j for j,b in enumerate(x) if b.category==g.category and E.iou(b.xyxy,g.xyxy)>=TH]
  identical=[j+1 for j,z in enumerate(d) if z==old]
  samegeom=[j+1 for j,z in enumerate(d) if z[:5]==old[:5]]
  grabbed=[rev.get(s,{}).get(j) for j in qualify]
  need(all(k is not None and k!=i for k in grabbed),'qualifying S0 rows must have been assigned elsewhere when this GT lost')
  mechanism=('same_box_retained_but_claimed_by_other_gt' if samegeom else 'other_qualifying_box_claimed_by_other_gt') if qualify else 'no_qualifying_final_S0__internal_first_loss_unobserved'
  return mechanism,qualify,grabbed,identical,samegeom
 sw=[];summary={}
 for pool in POOLS:
  Arows,Aw,Ar=rows_winners(pool,'A')
  for role in (*APP,*EXTRA):
   B,Bw,Br=rows_winners(pool,role)
   ctr={event:{} for event in ('new','lost')}
   for (s,i),j in sorted(Aw.items()):
    v=Bw[s,i]
    if (j<0)==(v<0):continue
    g=gt[s][i];gtid=(s,i)
    event='lost' if j>=0 else 'new'
    ar=detail(Arows,s,j,g);br=detail(B,s,v,g)
    if event=='lost': absence_name,ql,gi,ir,gr=absence(B,Br,s,i,g,Arows[s][j])
    else: absence_name,ql,gi,ir,gr=absence(Arows,Ar,s,i,g,B[s][v])
    sw.append(dict(pool=pool,role=role,event=event,stem=s,gt_index=i,gt_class=E.CLASSES[g.category],
                   a_stored_ordinal=ar.get('stored_ordinal_1based'),a_score_rank=ar.get('official_global_rank_1based'),
                   a_score=ar.get('score'),a_iou=ar.get('iou'),treatment_stored_ordinal=br.get('stored_ordinal_1based'),
                   treatment_score_rank=br.get('official_global_rank_1based'),treatment_score=br.get('score'),treatment_iou=br.get('iou'),
                   absent_side='treatment' if event=='lost' else 'A',first_observable_reason=absence_name,
                   absent_side_qualifying_ordinals=';'.join(str(z+1) for z in ql),
                   absent_side_assigned_other_GT_indices=';'.join(map(str,gi)),
                   absent_side_exact_row_ordinals=';'.join(map(str,ir)),
                   absent_side_exact_class_geometry_ordinals=';'.join(map(str,gr))))
    d=ctr[event];d[absence_name]=d.get(absence_name,0)+1
   result=old['official'][pool][role]['vs_A'] if role in APP else fuel['official'][pool]['measured'][role]['vs_A']
   need(sum(ctr['new'].values())==result['gained'][COL] and sum(ctr['lost'].values())==result['lost'][COL],'ledger published delta parity')
   summary[pool+'/'+role]=ctr
 need(nrows and sw and ncrows,'no diagnostic rows')
 artifacts={'native_small_below_rank100.csv':ecsv(out/'native_small_below_rank100.csv',list(nrows[0]),nrows),'mature_winner_changes_iou075.csv':ecsv(out/'mature_winner_changes_iou075.csv',list(sw[0]),sw),
     'native_small_match_competition.csv':ecsv(out/'native_small_match_competition.csv',list(ncrows[0]),ncrows)}
 ejson(out/'complete.json',dict(outcome='COMPLETE_YOLO_RETENTION_AND_OBSERVABLE_WINNER_LINEAGE',authorized=authority,gpu_seconds=0,test1000=False,training=False,policy_tested=False,production=False,
     small_letterbox_equiv_gt=1365,fixed_iou=TH,native=snapshot,s0_winner_change=summary,artifacts=artifacts,
     native_parent_sha=NC_HASH,first_S0_parent_sha=P_HASH,follow_parent_sha=sha(F/'complete.json'),
     exact_diagnostic_source_sha256=sha(Path(__file__)), execution='low-priority immutable read audit; private output only; no shared replay caches',
     scope='rank within raw native Top300 and actual greedy E05 winner ordinals of final mature S0; internal WBF, RealCredit, NMS first-loss not identifiable from final predictions',wall_seconds=time.monotonic()-start))
def main():
 a=argparse.ArgumentParser();a.add_argument('--authority');a.add_argument('--output',type=Path,required=True);q=a.parse_args()
 o=q.output.resolve()
 need(os.environ.get('SCOPED_DIAG_LIGHT')=='1' and os.environ.get('PYTHONDONTWRITEBYTECODE')=='1' and sys.dont_write_bytecode and o==OUT,'light readonly environment and exact output')
 cpus=os.sched_getaffinity(0);need(len(cpus)==1 and next(iter(cpus))!=6,'must not operate on active DLA CPU6')
 group=Path(f'/sys/devices/system/cpu/cpu{next(iter(cpus))}/topology/thread_siblings_list').read_text().strip()
 def ints(x):
  for part in x.split(','):
   a,_,b=part.partition('-')
   yield from range(int(a),int(b or a)+1)
 need(6 not in set(ints(group)),'no physical sibling overlap with CPU6')
 def inside(p):return isinstance(p,(str,bytes,os.PathLike)) and Path(os.fsdecode(p)).resolve().is_relative_to(o)
 def audit(event,args):
  if event in ('subprocess.Popen','os.system','os.posix_spawn','socket.connect'):raise PermissionError('read-only offline analysis')
  if event=='open' and isinstance(args[2],int) and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND) and not inside(args[0]):
   raise PermissionError('write outside private diagnostic output')
  if event in ('os.rename','os.link') and not all(inside(p) for p in args[:2]):raise PermissionError('destination is not private')
  if event in ('os.remove','os.mkdir','os.rmdir') and not inside(args[0]):raise PermissionError('mutation outside private diagnostic output')
 sys.addaudithook(audit)
 run(q.authority,o)
if __name__=='__main__':main()
