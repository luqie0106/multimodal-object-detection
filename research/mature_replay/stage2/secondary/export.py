"""H600 image-held-out inference only; production-compatible raw top 300, no labels passed to detector."""
import gzip, hashlib, importlib.util, json, os, sys, time, copy
from pathlib import Path
ROOT=Path.cwd().resolve()
R=ROOT/'runs/research'
BASE=R/'c3r-20261214a'
CF=R/'r26-a-cfmrc-20261216'
DCR=R/'mcf-dcr-20261216a'
CM=R/'cmga-r-20261217a'
GR=R/'native-g-paired-20261216a'
QR=R/'native-q-20261216a'
ENGINE=R/'ecdet_x_migration_20261209/source-guarded-04/ecdetseg'
IRX=R/'irx-r12-20261213a/source/research/ecdet_long_20261211'
ST=Path(__file__).resolve().parents[1]
META=ST/'secondary/H600-images.json'
ID=ST/'secondary/H600-identity.json'
FASHA='4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'
REALSHA='eb86b37d3658dd851cca74b49766bfc8531434c8d0d08c1933e18e90197ec6de'
UP=ENGINE/'engine/edgecrafter'
CFG=BASE/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml'
HVAL=ROOT/'runs/data/mmd-r11-coco/val.json'
HMAN=ROOT/'.e02-split/multimodal_val_30.txt'
IDENT={
 HVAL:'0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d',
 HMAN:'eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa',
 BASE/'A.json':'69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665',
 CF/'A350dp.json':'8eef6b72df4c9beaefcb0749db8efa445f34ebb51b193b03a13043674a0032fc',
 ROOT/'runs/val/mmd-r4a-scene-reviewed.json':'2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2',
}
READONLY={
 CFG:'463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0',
 UP/'decoder.py':'78e196166407f6cd5086913291d8c7533c420a6eae1252bf038ef6fa1b170eef',
 UP/'utils.py':'aaffe0ef73e9f335b77b6d5ccf3d5f06975b657551563de39dc9cfb797168929',
 CF/'cf.py':'40b1becce587339d5afe39143e3f5595e017363835ac60a9c8c7bf8b5e6b6939',
 DCR/'source/train.py':'9ff41d3845c193293e37fc6187f26934d409c9cc05b590721bf8ea2fd7ea2429',
 CM/'source/cmga.py':'57d16ac5ea83d2bc1615f41a9dc12a3707d275ff6c53163a4c2c141fce0a47f1',
 QR/'src-v2/export.py':'912bd985f7cbca28e575c3bb2b9782a99d76af9f6f50e97245b056dd6c507f5a',
 GR/'source/export.py':'5d0bcb4e1147ff94f6d901d653941cf3658f2a4adffbbec28fb322ff9550dc64',
}
SOURCES={
 'dcr-v':[DCR/'source/train.py',CF/'cf.py'],
 'dcr-base':[CF/'cf.py'],
 'cmga-i':[CM/'source/cmga.py',CF/'cf.py'],
 'cmga-r':[CM/'source/cmga.py',CF/'cf.py'],
 'cmga-c':[CM/'source/cmga.py',CF/'cf.py'],
 'q':[QR/'src-v2/export.py'],
 'g':[GR/'source/export.py'],
 'g-c':[GR/'source/export.py'],
}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''): h.update(b)
 return h.hexdigest()
def check(p,h):
 u=sha(p);assert u==h,(str(p),u,h)
 return u
def j(p):return json.loads(p.read_text())
def write(p,d):
 t=p.with_name(p.name+'.part')
 with t.open('x') as f:json.dump(d,f,indent=2,allow_nan=False)
 t.rename(p)
def mod(name,p):
 spec=importlib.util.spec_from_file_location(name,p)
 m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
 return m
def setup():
 for p,x in IDENT.items():check(p,x)
 val=j(HVAL)
 frames=val['images']
 stems={Path(x['file_name']).stem for x in frames}
 assert stems=={Path(s.strip().replace(chr(92),'/')).stem for s in HMAN.read_text().splitlines() if s.strip()}
 assert len(stems)==len(frames)==600 and len({x['id'] for x in frames})==600
 a={Path(x['file_name']).stem for x in j(BASE/'A.json')['images']}
 a3={Path(x['file_name']).stem for x in j(CF/'A350dp.json')['images']}
 assert len(a)==700 and len(a3)==337 and a3<=a and not stems&a
 g=j(ROOT/'runs/val/mmd-r4a-scene-reviewed.json')['scene_groups']
 assert (a|stems)<=set(g)
 tr={g[k] for k in a}; ts={g[k] for k in stems}
 write(META,dict(images=frames,categories=val['categories'],annotations=[]))
 out=dict(metadata_sha256=sha(META),split='H600',images=600,training_stems_overlap=0,
    training_scene_keys_overlap=len(tr&ts),training_scene_keys_total=len(tr),test_scene_keys_total=len(ts),
    A350dp_is_subset_A700=True,scene_note='image-held-out only; reviewed scene-group IDs overlap',
    signature={str(p.relative_to(ROOT)):h for p,h in IDENT.items()})
 write(ID,out); print(json.dumps(out),flush=True)
def run(arm):
 import numpy as np
 import torch
 from collections import Counter
 begin=time.monotonic()
 check(META,j(ID)['metadata_sha256'])
 provenance={str(CFG.relative_to(ROOT)):check(CFG,READONLY[CFG])}
 for p in [UP/'decoder.py',UP/'utils.py',*SOURCES[arm]]:
  provenance[str(p.relative_to(ROOT))]=check(p,READONLY[p])
 source_ids=[p for p in SOURCES[arm]]
 # Same import paths as the original CF, Q and G entrypoints. Never call their training drivers.
 sys.path[:0]=[str(ENGINE),str(IRX),str(BASE/'formal'),str(ROOT)]
 from engine.core import YAMLConfig
 from ecdet_adapter import native_to_rows
 paired=arm.startswith(('dcr','cmga'))
 if paired:
  import irx_data
  import ctypes
  lib=ctypes.CDLL('libcuda.so.1')
  assert lib.cuInit(0)==0
  lib.cuDevicePrimaryCtxSetFlags_v2(0,4)
 torch.set_num_threads(1 if paired else 2)
 torch.set_num_interop_threads(1)
 assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported() and '5050' in torch.cuda.get_device_name(0)
 cap=4.5 if arm.startswith('dcr') else 6.5 if arm.startswith('g') else 5.5
 torch.cuda.set_per_process_memory_fraction(cap*2**30/torch.cuda.get_device_properties(0).total_memory)
 cfg=YAMLConfig(str(CFG),device='cuda',resume=None,tuning=None)
 native=cfg.model
 base=BASE/'fa/final.pth'
 checkpoints=dict(F_A=check(base,FASHA))
 a=torch.load(base,map_location='cpu',weights_only=False,mmap=True)
 assert a['last_epoch']==49 and a['ema']['updates']==17500
 native.load_state_dict(a['ema']['module'],strict=True)
 del a
 native.requires_grad_(False)
 names={'dcr-base':'DCR-REAL-A','dcr-v':'DCR-V','cmga-i':'CMGA-I','cmga-r':'CMGA-R',
        'cmga-c':'CMGA-C','g':'G','g-c':'G-C'}
 post=cfg.postprocessor.eval().cuda()
 assert post.num_classes==12 and post.num_top_queries==300 and post.use_focal_loss and not post.remap_mscoco_category
 prefix=None; orig_expect=None; gcheck=None
 if arm.startswith('dcr'):
  sys.path.insert(0,str(CF));import cf
  path=CF/'realA.pth'
  checkpoints['REAL-A']=check(path,REALSHA)
  target=cf.Wrapped(native.cuda(),False)
  payload=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
  assert payload['arm']=='realA' and payload['FA']==FASHA and payload['epoch']==30 and payload['ema']['updates']==5040
  target.branch.load_state_dict(payload['ema']['module'],strict=True);del payload
  which='REAL-A'
  if arm=='dcr-v':
   # train.py binds ARM from argv at import. Import the original definition, not prep_run().
   sys.argv[1]='V'
   src=mod('dcr_frozen',DCR/'source/train.py')
   ck=DCR/'V/final-ema.pth';hist=j(DCR/'V/train.json')
   assert hist['updates']==hist['ema']==700
   checkpoints['V']=check(ck,hist['sha'])
   assert checkpoints['V']==j(DCR/'V/complete.json')['checkpoint_sha']
   adapter=src.Residual(target.branch.stem.proj.out_channels,'V').cuda().eval()
   payload=torch.load(ck,map_location='cpu',weights_only=False)
   assert payload['arm']=='V' and payload['base']==FASHA and payload['ir']==REALSHA and payload['ema']['updates']==700
   adapter.load_state_dict(payload['ema']['module'],strict=True);del payload
   target.branch.stem.register_forward_hook(lambda _m,_i,z:adapter(z))
   which='V'
 elif arm.startswith('cmga'):
  k=arm[-1].upper()
  src=mod('cmga_frozen',CM/'source/cmga.py')
  from irx_data import IMAGENET_MEAN, IMAGENET_STD
  black=-torch.tensor(IMAGENET_MEAN)/torch.tensor(IMAGENET_STD)
  target=src.FrozenECDet(native,k,black).cuda()
  ck=CM/k/'final-ema.pth';hist=j(CM/k/'train.json')
  assert hist['updates']==hist['ema']==700
  checkpoints[k]=check(ck,hist['sha'])
  assert checkpoints[k]==j(CM/k/(k+'-complete.json'))['checkpoint_sha']
  payload=torch.load(ck,map_location='cpu',weights_only=False)
  assert payload['arm']==k and payload['base']==FASHA and payload['ema']['updates']==700
  target.adapter.load_state_dict(payload['ema']['module'],strict=True);del payload
  which=k
 elif arm=='q':
  src=mod('q_frozen',QR/'src-v2/export.py')
  from engine.edgecrafter import decoder as ops
  assert Path(ops.__file__).resolve()==(UP/'decoder.py').resolve()
  target=native.cuda().eval()
  prefix=src.SharedPrefix(target,ops)
  fref=BASE/'fa/final_export/final_ema_h600_raw_top300.json'
  checkpoints['F_A-cache']=check(fref,'2e76ec8d3921dbb2cc74e712e51bd972d8898f2de7ff2db27113c52bd7e10db8')
  orig_expect=j(fref)['rows']
  which='F_A'
 else:
  k='G' if arm=='g' else 'C'
  src=mod('g_frozen',GR/'source/export.py')
  ck=GR/k/'final.pth';hist=j(GR/k/'train.json')
  assert hist['updates']==hist['ema_updates']==700
  checkpoints[k]=check(ck,hist['final_checkpoint_sha'])
  assert checkpoints[k]==j(GR/k/'native.json')['checkpoint_sha']
  payload=torch.load(ck,map_location='cpu',weights_only=False)
  assert payload['last_epoch']==49 and payload['updates']==payload['ema']['updates']==700
  native.load_state_dict(payload['ema']['module'],strict=True);del payload
  target=native.cuda()
  which=k
 target.eval().requires_grad_(False)
 dcfg=cfg.yaml_cfg['val_dataloader']
 ds=dcfg['dataset']
 assert [t['type'] for t in ds['transforms']['ops']]==['Resize','ConvertPILImage','Normalize']
 assert tuple(ds['transforms']['ops'][0]['size'])==(1024,1024)
 imgfolder=ROOT/'datasets/Train2000/visible'
 ds.update(ann_file=str(META),img_folder=str(imgfolder))
 if paired:
  ds.update(type='CocoDetectionRGBIR',ir_folder=str(imgfolder.parent/'infrared'))
  ds['transforms']['ops'].append({'type':'StackIR'})
 dcfg['num_workers']=0 if paired else 2
 loader=cfg.val_dataloader
 frames=j(META)['images'];byid={r['id']:r for r in frames}
 assert set(loader.dataset.ids)==set(byid) and len(loader)==600
 if prefix is not None: assert set(orig_expect)=={Path(f['file_name']).stem for f in frames}
 banks={k:{} for k in (('Q','Q-minus') if arm=='q' else (names[arm],))}
 stats=Counter()
 t32=time.monotonic()
 qdetails=[]
 with torch.inference_mode():
  for n,(x,tt) in enumerate(loader,1):
   f=byid[int(tt[0]['image_id'].item())];w,h=f['width'],f['height']
   assert tuple(tt[0]['orig_size'].tolist())==(w,h) and tuple(x.shape)==(1,6 if paired else 3,1024,1024)
   name=Path(f['file_name']).stem
   with torch.autocast('cuda',dtype=torch.bfloat16):
    if prefix is not None:
     _,zs,_,mov=prefix.native_and_arms(x.cuda(),n,qdetails)
    else:ret=target(x.cuda())
   if prefix is not None:
    a=[src.post_rows(z,post,w,h,native_to_rows,n<=32)[0] for z in zs]
    o=np.asarray(orig_expect[name]);t=a[0]
    assert o.shape==t.shape and np.array_equal(o[:,0],t[:,0]),('F_A identity',n)
    drift=float(np.abs(o-t).max(initial=0))
    assert drift<=2*np.finfo(np.float32).eps,('F_A native parity',n,drift)
    stats['native_max_abs']=max(stats['native_max_abs'],drift)
    mm=mov[:, :, 0].float().cpu().numpy()
    assert np.isfinite(mm).all()
    stats['Q_moves']+=int((mm[0]>0).sum());stats['Q_minus_moves']+=int((mm[1]>0).sum())
    for (k,v),r in zip(banks.items(),a[1:]):
     assert name not in v;v[name]=r.tolist()
   else:
    if arm in ('g','g-c'):
     rows=src.post_rows(ret,post,w,h,native_to_rows,n<=32)[0].tolist()
    else:
     pred={k:ret[k].float() for k in ('pred_logits','pred_boxes')}
     assert all(x.isfinite().all() for x in pred.values())
     rows=[r for r in native_to_rows(post(pred,x.new_tensor([[w,h]],dtype=torch.float32))[0],w,h) if r[5]>=.001]
    v=banks[names[arm]];assert name not in v;v[name]=rows
   assert torch.cuda.max_memory_reserved()<=cap*2**30
   if n==32:
    v=time.monotonic()-t32
    print(arm,'FIRST32',v,'extrapolation_s',v*(600/32)*1.2,'reserved',torch.cuda.max_memory_reserved(),flush=True)
    if prefix is not None:assert stats['Q_moves']>0 and stats['Q_minus_moves']>0
   if n%200==0:print(arm,'forward',n,flush=True)
 assert all(len(v)==600 for v in banks.values())
 for k,v in banks.items():
  d=ST/'exports'/k;d.mkdir(parents=True)
  p=d/'native.json.gz';tmp=d/'native.json.gz.part'
  with gzip.open(tmp,'xt',compresslevel=1) as fp:json.dump(v,fp,separators=(',',':'),allow_nan=False)
  tmp.rename(p)
  receipt=dict(arm=k,checkpoint_role=which,checkpoint_sha256=checkpoints[which],checkpoint_lineage=checkpoints,
   H600=j(ID),no_test1000=True,no_training=True,images=600,rows=sum(map(len,v.values())),
   columns=['category','cx','cy','w','h','score'],class_id='zero-based',input=[1024,1024],
   precision='BF16 forward; FP32 logits, boxes and original clipped native postprocessing',
   raw=True,no_nms=True,score_floor=(.001 if paired else None),raw_sha256=sha(p),sha256=sha(p),
   peak_reserved_bytes=torch.cuda.max_memory_reserved(),seconds=time.monotonic()-begin,
   upstream_sha256=provenance,entry_sha256=sha(Path(__file__)),**stats)
  write(d/'native.meta.json',receipt)
  print(k,'sealed',receipt['rows'],receipt['sha256'],flush=True)
if __name__=='__main__':
 assert len(sys.argv)==2
 if sys.argv[1]=='setup':setup()
 else:run(sys.argv[1])

