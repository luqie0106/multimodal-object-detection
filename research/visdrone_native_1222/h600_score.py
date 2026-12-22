"""Immutable H600 blind fixed additions. Candidate row GT is never read to select inputs/parameters."""
import os,sys,time,tempfile,fcntl,resource,gzip,json
from pathlib import Path
from h600_native import ROOT,D,H,OUT,END,ID,sha,pub,read,inputs
assert Path.cwd()==ROOT and Path(sys.executable)==H/'miniconda3/envs/fusion/bin/python' and os.getenv('CUDA_VISIBLE_DEVICES')==''
RR=ROOT/'runs/research';P=RR/'dot62-v8-initpair-20261221a';P1=RR/'dot62-h2x-depth-ordinal-p1-20261221a/score';S=D/'score';S.mkdir(exist_ok=True);(S/'native-replay').mkdir(exist_ok=True)
LOCK=open(ROOT/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock','rb');fcntl.flock(LOCK,fcntl.LOCK_EX)
start=time.monotonic()
sys.path.insert(0,str(P));import score_pair as R
N=R.need;R.pin(P/'score_pair.py','6121ec3bc64e1363914b0412393fb01bf7b01dd65328b6055f374f3cd6313d9f')
def run():
 assert read(OUT/'independent-native.json')['gpu'] is False
 z=read(OUT/'h600-complete.json');assert z['outcome']==END and z['labels_read'] is False and z['training'] is False and sha(OUT/'independent-native.json')==z['native_readback_sha256']
 M=R.mod(R.pin(R.AS/'run_a.py','3cd89c4903d8913085bd51a3536c1acbd333911ea7490a941a48628e75740367'),'visdrone_A')
 permit=R.rd(R.pin(R.AS/'permit.json','ad49ce803d4d650c6b7c9fa79d1ea62c312a8f8f50f09ca52f19c51d4857b449'))
 v=R.pin(R.AS/'compat.json',permit['compat_sha256']);view=Path(tempfile.mkdtemp(dir=S));(view/'compat').mkdir();(view/'compat.json').write_bytes(v.read_bytes())
 for name,info in R.rd(v)['objects'].items():
  src=R.AS/'compat'/name;assert src.is_symlink() and src.resolve()==Path(info['origin']);(view/'compat'/name).symlink_to(src.resolve())
 M.THIS=view;M.select_overlay(permit)
 for p,h in M.SOURCE_PINS.items():R.pin(p,h)
 sys.path[:0]=[str(ROOT),str(M.LB)];import numpy as np;import e05_competition_eval as E
 O=R.mod(M.CORE,'visdrone_core');LF=R.mod(M.LB/'e6_mature_replay.py','e6_mature_replay');BF=R.mod(M.LB/'lb_frozen_mature_replay.py','lb_frozen_mature_replay')
 l,_=LF.bank(O);b=BF.swb(O);ix=O.labels.index('C3');stems=O.stems
 raw=R.gz(R.pin(M.H2/'h600/native.json.gz',M.SOURCE_PINS[M.H2/'h600/native.json.gz']));h2=O.E.unpack({s:raw[s]['id']+raw[s]['hflip'] for s in stems});del raw
 h2={s:O.nms([y for y in xx if y.confidence>=.001],.70) for s,xx in h2.items()}
 tags=('V','C','VR');bank={};files={};asts=[Path(s).stem for s in inputs()[0]];assert set(asts)==set(stems)
 for k in tags:
  zz=read(R.pin(OUT/(k+'.json.gz'),z['native_sha256'][k]));assert set(zz)==set(stems);bank[k]=O.E.unpack(zz)
 def row(bs):return [[v.category,*v.xywh,v.confidence] for v in bs]
 for p in R.P:
  O.switch(p);known=R.gz(R.pin(R.A/f'{p}-noGT.json.gz',R.P[p]))
  def chunk(s):q=[v[s] for _,v,_ in O.streams]+[l[s],b[s]];q[ix]=h2[s];return q
  with BF.append(O,np,2):
   assert len(O.ww)==27 and O.ww[ix]==4
   for s in stems[:4]:assert row(O.compose(chunk(s),s,'REF')['REF'])==known[s]
  with BF.append(O,np,3):
   assert len(O.ww)==28 and O.ww[-1]==2
   for k in tags:
    full={}
    for i in range(0,600,50):
     names=stems[i:i+50];f=S/'native-replay'/f'{p}-{k}-{i:03}.json.gz'
     if not f.exists():pub(f,{s:row(O.compose(chunk(s)+[bank[k][s]],s,'REF')['REF']) for s in names})
     got=read(f);assert list(got)==names and all(len(v)<=100 for v in got.values());full.update(got)
    f=S/f'{p}-{k}-noGT.json.gz';pub(f,full);files[f.name]=sha(f);print(p,k,'blind replay sealed',flush=True)
 for k in tags:
  f=S/f'single-{k}-noGT.json.gz';pub(f,{s:row(E.top_predictions(bank[k][s])) for s in stems});files[f.name]=sha(f)
 pub(S/'before-labels.json',dict(banks=z['native_sha256'],files=files,labels_read=False))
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
