from box import *
os.chdir(R); sys.path.insert(0,str(R));import e05_competition_eval as E
z=load(D/'blind-b-class-seal.json');assert z['boxes_sha']==sha(D/'blind-b-boxes.json.gz');banks=load(D/'blind-b-boxes.json.gz');P=arrays('B');G=gt('B');c=cmod();old={k:c.load(k) for k in 'FRD'};old['F']=old['F']['rows']
cfg={r['file']:r['scene'] for r in roster('B')};oldov={};ranges={};GT={};elig={}
for fn in banks:
 labels=G[fn];bb=np.asarray([t[1:] for t in labels],float).reshape(-1,4);cl=np.asarray([t[0] for t in labels]);ss=np.vstack([v[Path(fn).stem] for v in old.values()]);ss=ss[(ss[:,3]>0)&(ss[:,4]>0)];ix=c.iou(bb,c.xy(ss[:,1:5]));oldov[fn]=ix.max(1);elig[fn]=np.flatnonzero(cl==0)
 GT[fn]=[E.Box(k,((x+X)/2,(y+Y)/2,X-x,Y-y)) for k,x,y,X,Y in labels];p=P[fn]['xy'];arms={'T':p,'S':(p*np.array([-1,1])+[1,0])};ranges[fn]={}
 for arm,pt in arms.items():
  hit=[]
  for i in elig[fn]:
   b=bb[i];uv=(pt-b[:2])/(b[2:]-b[:2]);hit.append(bool(((uv[:,0]>=0)&(uv[:,0]<=1)&(uv[:,1]>=0)&(uv[:,1]<=.5)).any()))
  ranges[fn][arm]=np.asarray(hit,bool)
fr={a:{'any_visible_person':0,'upper_half_hit_gt':0,'strict50_old_missing_person':0,'strict50_upper_half_hit':0,'strict50_hit_scenes':set()} for a in 'TS'}
for fn in banks:
 for arm in fr:
  ids=elig[fn];missing=oldov[fn][ids]<.5;hit=ranges[fn][arm];rr=fr[arm];rr['any_visible_person']+=len(ids);rr['upper_half_hit_gt']+=int(hit.sum());rr['strict50_old_missing_person']+=int(missing.sum());rr['strict50_upper_half_hit']+=int((hit&missing).sum())
  if (hit&missing).any():rr['strict50_hit_scenes'].add(cfg[fn])
for rr in fr.values():rr['strict50_hit_scenes']=len(rr['strict50_hit_scenes'])
scores={};sets={};th=[float(t) for t in E.IOU_THRESHOLDS]
for a in 'FTS':
 Dets={fn:[E.Box(0,((x+X)/2,(y+Y)/2,X-x,Y-y),conf) for _,conf,x,y,X,Y in rows[a]] for fn,rows in banks.items()};ap=E.score_competition(GT,Dets);levels=[];sets[a]=[]
 for t in th:
  yes=set()
  for fn,pp in Dets.items():
   used=set()
   for b in E.top_predictions(pp):
    options=[(E.iou(b.xyxy,GT[fn][i].xyxy),-i) for i in elig[fn] if i not in used]
    if options:
     ov,mi=max(options)
     if ov>=t:used.add(-mi)
   yes|={(fn,int(i)) for i in used}
  strict=[(f,i) for f,i in yes if oldov[f][i]<t];levels.append({'tp':len(yes),'strict':len(strict),'n_strict_scenes':len({cfg[f] for f,i in strict}),'unmatched':sum(map(len,Dets.values()))-len(yes)});sets[a].append(yes)
 scores[a]={'person_ap_pct':float(ap['per_class']['person']['AP50-95']*100),'all12_mAP_pct':float(ap['mAP50-95']*100),'rows':sum(map(len,Dets.values())),'levels':levels}
save(D/'result.json',{'scope':'B96 unique scenes; not H600 or mature pools','iou':th,'fit':load(D/'fit.json'),'point_support':fr,'arm':scores,'T_F_gainloss':[[len(x-y),len(y-x)] for x,y in zip(sets['T'],sets['F'])],'T_S_gainloss':[[len(x-y),len(y-x)] for x,y in zip(sets['T'],sets['S'])],'B':sha(D/'blind-b-class-seal.json')});print('P2P scores sealed',flush=True)
