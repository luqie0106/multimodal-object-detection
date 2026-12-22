"""Immutable H600 blind fixed additions. Candidate row GT is never read to select inputs/parameters."""
import os,sys,time,tempfile,fcntl,resource,gzip,json
from pathlib import Path
from h600_native import ROOT,D,H,OUT,END,ID,sha,pub,read,inputs
assert Path.cwd()==ROOT and Path(sys.executable)==H/'miniconda3/envs/fusion/bin/python' and os.getenv('CUDA_VISIBLE_DEVICES')==''
RR=ROOT/'runs/research';P=RR/'dot62-v8-initpair-20261221a';P1=RR/'dot62-h2x-depth-ordinal-p1-20261221a/score';S=D/'score';S.mkdir(exist_ok=True);(S/'native-replay').mkdir(exist_ok=True)
start=time.monotonic()
sys.path.insert(0,str(P));import score_pair as R
N=R.need;R.pin(P/'score_pair.py','6121ec3bc64e1363914b0412393fb01bf7b01dd65328b6055f374f3cd6313d9f')
def run():
 assert read(OUT/'independent-native.json')['gpu'] is False
 z=read(OUT/'h600-complete.json');assert z['outcome']==END and z['labels_read'] is False and z['training'] is False and sha(OUT/'independent-native.json')==z['native_readback_sha256']
 # CERTIFIED READ-ONLY SCORE: all 6 heavy replays already completed under actual global lock.
 # No O/M/CORE/BF/LF import; no composition/NMS/overlays/writes to shared paths.
 sys.path.insert(0,str(ROOT));import numpy as np;import e05_competition_eval as E
 R.pin(ROOT/'e05_competition_eval.py','22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2')
 seal=read(R.pin(S/'before-labels.json','b1ad2e67b01ada8349e650c515ea391dd826a5cda6bedddfdb3937e539ed0cd7'))
 assert seal['labels_read'] is False and seal['banks']==z['native_sha256']
 files=seal['files'];tags=('V','C','VR');assert set(files)=={p+'-'+k+'-noGT.json.gz' for p in ('single',*R.P) for k in tags}
 for f,h in files.items():R.pin(S/f,h)
 with np.load(R.pin(S/'single-V.npz','bd3d6a20d39cbd7d927a27b5220c18079095d9f5edf54acb0dcbca366197109a'),allow_pickle=False) as x:stems=x['stems'].tolist()
 assert len(stems)==600 and set(stems)=={Path(n).stem for n in inputs()[0]};bank={}
 for k in tags:
  x=read(R.pin(OUT/(k+'.json.gz'),z['native_sha256'][k]));assert set(x)==set(stems);bank[k]={s:[E.Box(int(t[0]),tuple(t[1:5]),float(t[5])) for t in ts] for s,ts in x.items()}
 EA=R.mod(R.pin(RR/'e4-independent-set-20261219a-r2/source/e4_assets.py','4cef65d4c5d34270ddc2af7c3b1251e5fff5ec7bd0b4f004d265f78fb9f035ff'),'visdrone_ea')
 BA=R.mod(R.pin(RR/'astra-fusion-round3-b1-20261219a-source/b1.py','d637feab87546d53d85e8675ef9c1684f1afbe21e1695292d8cc03eada335c4f'),'visdrone_ba')
 spec,ro=EA.canonical();assert set(ro)==set(stems);group,novel=EA.subgroup_inputs(spec,stems);gt=BA.truth_from_spec(EA,spec,stems,E);w,n=BA.get_weights(E,np,group,stems,novel,gt)
 assert sum(map(len,gt.values()))==4028 and len(novel)==145
 def beat():return {'wall':time.monotonic()-start,'cpu':time.process_time(),'rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 oldl=R.rd(R.pin(RR/'dot62-blank-search-20261221/mature-ledger.json','e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6'));assert [(d['s'],d['i']) for d in oldl]==[(s,i) for s in stems for i in range(len(gt[s]))]
 assert all(v['c']==E.CLASSES[gt[v['s']][v['i']].category] and np.allclose(v['bbox'],gt[v['s']][v['i']].xywh,rtol=0,atol=1e-12) for v in oldl)
 saved=R.rd(R.pin(P1/'complete.json','57c5ef13772c3e115b3068a7ee2d846e0d726420ac3189644997cf42f0180f02'))
 null={'P2E2':'b7e1239fdc20af0ade1016c44a904e9f14e6e6375cf28cc0b84fae5c1e30f0d5','P13E2':'9fdd4cb537ee05e1e18dc38ada083347597f96c80b96c67d4045271387a5be23'}
 def arrays(f):
  with np.load(f,allow_pickle=False) as g:
   assert g['stems'].tolist()==stems;return {k:g[k] for k in ('ap','per_class','winners')}
 def official(p,k):
  f=S/f'{p}-{k}.npz';a=f'{p}-{k}-noGT.json.gz'
  if not f.exists():
   res=BA.assess(E,np,gt,read(R.pin(S/a,files[a])),stems,w,n,beat,official=True);tmp=f.with_suffix('.partial')
   with tmp.open('wb') as fp:np.savez_compressed(fp,stems=stems,**{k:res[k] for k in ('ap','per_class','winners')});fp.flush();os.fsync(fp.fileno())
   tmp.replace(f)
  return arrays(f)
 cats=np.array([x.category for s in stems for x in gt[s]]); scene=np.array([str(group[s][0]) for s in stems for x in gt[s]])
 def cnt(m):return {'gt':int(m.sum()),'scenes':len(set(scene[m])),'per_class':np.bincount(cats[m],minlength=12).tolist()}
 thresh=np.array(E.IOU_THRESHOLDS); geo={k:np.asarray([max((E.iou(g.xyxy,x.xyxy) for x in bank[k][s] if x.category==g.category),default=0.) for s in stems for g in gt[s]])[:,None]>=thresh[None,:] for k in tags}
 out={};gs={};chains={}
 for p in ('single',*R.P):
  t={k:official(p,k) for k in tags};zout={};out[p]=zout;gs[p]={}
  if p!='single':
   fn=p+'-E10.npz';t['A']=arrays(R.pin(P1/fn,saved['pinned_asset_arrays'][fn]));t['null']=arrays(R.pin(D.parent/'dot-null-slot-20261222/private'/(p+'-null-scores.npz'),null[p]))
   assert np.array_equal(t['A']['winners']>=0,np.asarray([v[p]['wins'] for v in oldl],bool))
  zout['mAP_pct']={k:float(v['ap'][0,0]) for k,v in t.items()}
  for k,j in [('V','C'),('V','VR'),('VR','C')]+([] if p=='single' else [(y,x) for y in tags for x in ('A','null')]):
   v,u=t[k],t[j];gain=(v['winners']>=0)&(u['winners']<0);loss=(v['winners']<0)&(u['winners']>=0)
   gkey=f'{k}-{j}';gs[p][gkey]=gain;ds=dict(delta_pp=float(v['ap'][0,0]-u['ap'][0,0]),delta_novel_pp=float(v['ap'][606,0]-u['ap'][606,0]),class_delta=(v['per_class']-u['per_class']).mean(1).tolist(),tp_gain=[cnt(q) for q in gain.T],tp_loss=[cnt(q) for q in loss.T]);zout[gkey]=ds
   if p!='single' and j=='A':
    mx=np.array([r[p]['any'] for r in oldl])[:,None]; ex=geo[k]&(mx<thresh[None,:]);ds['raw_exclusive_any']=[cnt(q) for q in ex.T];ds['exclusive_also_realized']=[cnt(q) for q in (ex&gain).T];ds['strict_missing_also_realized']=[cnt(q) for q in (geo[k]&(mx<.5)&gain).T]
  if p!='single':
   anygeo=np.array([x[p]['any'] for x in oldl])[:,None];same=np.array([x[p]['same'] for x in oldl])[:,None];small=np.array([float(x['size1024']) for x in oldl])[:,None]<=32
   chains[p]={}
   for name,old in [('any_missing_t',anygeo<thresh),('any_missing_fixed050',anygeo<.5),('any_missing_fixed050_small32',(anygeo<.5)&small),('class_missing_despite_geometry',(anygeo>=thresh)&(same<thresh))]:
    vraw=old&geo['V'];ex=vraw&~geo['C'];wv=(t['V']['winners']>=0);wa=(t['A']['winners']>=0);wc=(t['C']['winners']>=0);wn=(t['null']['winners']>=0)
    masks={'eligible':np.broadcast_to(old,wa.shape),'V_raw':vraw,'V_only_raw_vs_C':ex,'V_only_realized_vs_A':ex&wv&~wa,'V_only_realized_vs_A_not_C_or_null':ex&wv&~wa&~wc&~wn,'V_loss_vs_A':np.broadcast_to(old,wa.shape)&wa&~wv}
    chains[p][name]={k:[cnt(q) for q in ar.T] for k,ar in masks.items()}
  print(p,'official score',zout['mAP_pct'],flush=True)
 both={y:[cnt(q) for q in (gs['P2E2'][y]&gs['P13E2'][y]).T] for y in gs['P2E2']}
 assert 'torch' not in sys.modules;pub(S/'result.json',{'classes':list(E.CLASSES),'iou':list(E.IOU_THRESHOLDS),'results':out,'same_gt_new_both_pools':both,'conditional_conversion':chains,'new_scenes':145,'samples':600,'ground_truth':4028,'blind_seal':sha(S/'before-labels.json'),'cpu_cost':beat(),'assets':{f.name:sha(f) for f in S.glob('*.npz')}})
if __name__=='__main__':run()
