"""CPU only: fixed 27-stream mature H600 with independent native x2 addition; blind before scoring."""
import os,sys,time,tempfile,fcntl,resource,hashlib
from pathlib import Path
H=Path.home();R=H/'projects/mmd';RR=R/'runs/research';NV=H/'.local/share/mmd-q-ssd-20261221';D=NV/'truncation-1222/freeanchor';import argparse,json,gzip; arg=argparse.ArgumentParser();arg.add_argument('arm',choices=['F12','O','S','T']);arg.add_argument('exports',type=Path);zarg=arg.parse_args(); tag=zarg.arm; out=D/('mature-'+tag);out.mkdir(exist_ok=True)
assert Path.cwd()==R and Path(sys.executable)==H/'miniconda3/envs/fusion/bin/python' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
os.environ['NUMBA_CACHE_DIR']=str(out/'numba');sys.path.insert(0,str(RR/'dot62-v8-initpair-20261221a'));import score_pair as A
need=A.need; pin=A.pin; pin(RR/'dot62-v8-initpair-20261221a/score_pair.py','6121ec3bc64e1363914b0412393fb01bf7b01dd65328b6055f374f3cd6313d9f')
clk=time.monotonic()
def beat():
 z=resource.getrusage(resource.RUSAGE_SELF);return dict(cpu=z.ru_utime+z.ru_stime,wall=time.monotonic()-clk,RSS_KiB=z.ru_maxrss)
def guard(event,args):
 if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and 'test1000' in os.fsdecode(args[0]).lower():raise PermissionError('out of scope')
sys.addaudithook(guard)
def run():
 lock=open(R/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock','rb');fcntl.flock(lock,fcntl.LOCK_EX)
 M=A.mod(pin(A.AS/'run_a.py','3cd89c4903d8913085bd51a3536c1acbd333911ea7490a941a48628e75740367'),'mature_const')
 permit=A.rd(pin(A.AS/'permit.json','ad49ce803d4d650c6b7c9fa79d1ea62c312a8f8f50f09ca52f19c51d4857b449'));v=pin(A.AS/'compat.json',permit['compat_sha256']);view=Path(tempfile.mkdtemp(dir=out));(view/'compat').mkdir();(view/'compat.json').write_bytes(v.read_bytes())
 for name,info in A.rd(v)['objects'].items():
  p=A.AS/'compat'/name;assert p.is_symlink() and p.resolve()==Path(info['origin']);(view/'compat'/name).symlink_to(p.resolve())
 M.THIS=view;M.select_overlay(permit)
 for p,h in M.SOURCE_PINS.items():pin(p,h)
 sys.path[:0]=[str(R),str(M.LB)];import numpy as np;import e05_competition_eval as E
 O=A.mod(M.CORE,'cas_core');LF=A.mod(M.LB/'e6_mature_replay.py','e6_mature_replay');BF=A.mod(M.LB/'lb_frozen_mature_replay.py','lb_frozen_mature_replay');ll,_=LF.bank(O);bb=BF.swb(O);ix=O.labels.index('C3');ss=O.stems
 # Every native bank was frozen before labels. Retain complete source hash list.
 done=json.loads((zarg.exports/'export-complete.json').read_text());assert done['images']==600
 bank={}; hh={};same={s:[] for s in ss}; valid_siblings=list(('F12','O','S','T')[:('F12','O','S','T').index(tag)])
 for stem in ss:
  p=zarg.exports/(stem+'.json.gz');hh[stem]=A.sha(p);z=json.loads(gzip.decompress(p.read_bytes()));w,hgt=z['size'];assert z['stem']==stem and z['checkpoint_sha']==done['checkpoint']
  same[stem]=[k for k in valid_siblings if z['arms'][k]==z['arms'][tag]]
  bank[stem]=[E.Box(int(c),((x+xx)/(2*w),(y+yy)/(2*hgt),(xx-x)/w,(yy-y)/hgt),float(v)) for c,v,x,y,xx,yy in z['arms'][tag]]
 h=hashlib.sha256(json.dumps(hh,sort_keys=True).encode()).hexdigest()
 hrs=A.gz(pin(M.H2/'h600/native.json.gz',M.SOURCE_PINS[M.H2/'h600/native.json.gz']))
 h2={s:O.nms([x for x in r if x.confidence>=.001],.7) for s,r in O.E.unpack({s:hrs[s]['id']+hrs[s]['hflip'] for s in ss}).items()};del hrs
 hashes={};par={};srcsha=A.sha(Path(__file__))
 def tojson(row):return [[b.category,*b.xywh,b.confidence] for b in row]
 for pool in A.P:
  O.switch(pool);known=A.gz(pin(A.A/(pool+'-noGT.json.gz'),A.P[pool]));par[pool]=0
  def slot(s):
   chunks=[v[s] for _,v,_ in O.streams]+[ll[s],bb[s]];chunks[ix]=h2[s];return chunks
  # No oversized duplicate canonical recomposition: confirm 4 images and pinned complete baseline.
  with BF.append(O,np,2):
   assert len(O.ww)==27 and O.ww[ix]==4
   for s in ss[:4]:
    x=tojson(O.compose(slot(s),s,'REF')['REF']);assert np.allclose(x,known[s],rtol=0,atol=1e-10);par[pool]+=1
  rows={}; prior={}
  for k in valid_siblings:
   pp=D/('mature-'+k)
   if not (pp/'complete.json').exists():continue
   qc=A.rd(pp/'complete.json');seal=A.rd(pin(pp/'before-labels.json',qc['seal']))
   if not (seal['pin']==h and seal['baseline']==A.P and seal['append_weight']==2 and seal['inputs_blind']):raise ValueError('sibling identities differ')
   prior[k]=A.gz(pin(pp/(pool+'-noGT.json.gz'),seal['hashes'][pool]))
  with BF.append(O,np,3):
   assert len(O.ww)==28 and O.ww[-1]==2
   for i in range(0,len(ss),20):
    fp=out/f'{pool}-{i:03}.json.gz';proof=fp.with_suffix('.seal')
    if not proof.exists():
     assert not fp.exists();po={s:(prior[next(k for k in same[s] if k in prior)][s] if any(k in prior for k in same[s]) else tojson(O.compose([*slot(s),bank[s]],s,'REF')['REF'])) for s in ss[i:i+20]};d=A.emit(fp,po);A.emit(proof,dict(sha=d,code=srcsha))
    z=A.rd(proof);assert z['code']==srcsha;rows.update(A.gz(pin(fp,z['sha'])))
    if (i+20)%100==0:print(pool,len(rows),beat(),flush=True)
  assert set(rows)==set(ss);f=out/(pool+'-noGT.json.gz')
  if not f.exists():A.emit(f,rows)
  assert A.gz(f)==rows;hashes[pool]=A.sha(f)
 if not (out/'before-labels.json').exists():A.emit(out/'before-labels.json',dict(hashes=hashes,pin=h,baseline=A.P,parity=par,append_weight=2,source_nms="original CornerNet classwise soft NMS",no_extra_nms=True,inputs_blind=True))
 assert A.rd(out/'before-labels.json')['hashes']==hashes
 # No held-out labels were used to generate any pool candidates.
 EA=A.mod(pin(RR/'e4-independent-set-20261219a-r2/source/e4_assets.py','4cef65d4c5d34270ddc2af7c3b1251e5fff5ec7bd0b4f004d265f78fb9f035ff'),'caea')
 BA=A.mod(pin(RR/'astra-fusion-round3-b1-20261219a-source/b1.py','d637feab87546d53d85e8675ef9c1684f1afbe21e1695292d8cc03eada335c4f'),'caba')
 spec,cs=EA.canonical();group,new=EA.subgroup_inputs(spec,ss);gt=BA.truth_from_spec(EA,spec,ss,E);w,n=BA.get_weights(E,np,group,ss,new,gt)
 assert set(ss)==set(cs) and len(new)==145 and sum(map(len,gt.values()))==4028
 ledger=A.rd(pin(RR/'dot62-blank-search-20261221/mature-ledger.json','e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6'));assert [(o['s'],o['i']) for o in ledger]==[(s,i) for s in ss for i in range(len(gt[s]))]
 base=RR/'dot62-h2x-depth-ordinal-p1-20261221a/score';ids=A.rd(pin(base/'complete.json','57c5ef13772c3e115b3068a7ee2d846e0d726420ac3189644997cf42f0180f02'))
 nh={'P13E2':'9fdd4cb537ee05e1e18dc38ada083347597f96c80b96c67d4045271387a5be23','P2E2':'b7e1239fdc20af0ade1016c44a904e9f14e6e6375cf28cc0b84fae5c1e30f0d5'}
 def read(z):
  with np.load(z,allow_pickle=False) as hh:
   assert hh['stems'].tolist()==ss;return {q:hh[q] for q in ('ap','winners','per_class')}
 outscore={};sn=np.array([max((E.iou(b.xyxy,q.xyxy) for b in bank[s] if b.category==q.category),default=0) for s in ss for q in gt[s]])
 for pool in A.P:
  f=pool+'-E10.npz';ref=read(pin(base/f,ids['pinned_asset_arrays'][f]));null=read(pin(NV/'dot-null-slot-20261222/private'/(pool+'-null-scores.npz'),nh[pool]))
  full=out/(pool+'-scores.npz')
  if not full.exists():
   pa=BA.assess(E,np,gt,A.gz(pin(out/(pool+'-noGT.json.gz'),hashes[pool])),ss,w,n,beat,official=True)
   tmp=full.with_suffix('.pending');fd=tmp.open('xb')
   with fd:np.savez_compressed(fd,stems=ss,**{q:pa[q] for q in ('ap','winners','per_class')});fd.flush();os.fsync(fd.fileno())
   os.link(tmp,full);tmp.unlink()
  k=read(full);c={}
  for key,origin in [('A',ref),('empty_slot',null)]:
   diff=A.paired(np,origin,k);diff['new145_pp']=float(k['ap'][606,0]-origin['ap'][606,0]);diff['class_pp']=dict(zip(E.CLASSES,(k['per_class']-origin['per_class']).mean(1).tolist()));c[key]=diff
  c['strict_TP_net_per_iou']={}
  for j,t in enumerate(E.IOU_THRESHOLDS):
   geom=(np.array([r[pool]['any'] for r in ledger])<t)&(sn>=t);g=(ref['winners'][:,j]<0)&(k['winners'][:,j]>=0);gl=(null['winners'][:,j]<0)&(k['winners'][:,j]>=0)
   c['strict_TP_net_per_iou'][str(t)]=dict(native_eligible=int(geom.sum()),converted_gain_vs_A=int((geom&g).sum()),converted_gain_vs_empty=int((geom&gl).sum()))
  outscore[pool]=c
 outscore['native_single']=E.score_competition(gt,bank);assert 'torch' not in sys.modules;A.emit(out/'complete.json',dict(results=outscore,seal=A.sha(out/'before-labels.json'),resources=beat(),official_12class=True,runs=0,gpu=False))
if __name__=='__main__':run()
