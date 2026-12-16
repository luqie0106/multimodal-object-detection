"""One CPU preflight: seal historical C4 genealogy and official RGB identity."""
import os
from pathlib import Path
from sealed import *

PINS={
 'historical_combine':(AGE/'gpu.py','7f404c1a07181a37d2f3af66c11b10841097a2ef39c09ee03419b2b50fdfacac'),
 'historical_coefficient':(AGE/'coefficients.py','306514d37f00f1ae67ecb5b9f632782bfcfbb88c8431315b18fd338f9f9c6c17'),
 'historical_aligned_export':(AGE/'aligned/export.json','eb987e4fed0640ac8c3eb24949e8f1cfda0884869087aedbfcffa07c18e2bef1'),
 'historical_export_source':(ROOT/'runs/ops/frozen-inference-20261211/source/frozen_export.py','490f80128930a65bc0b89a7b741234e627fdaf780f9b096b3f625343e43564e4'),
 'C4_config':(C4_CONFIG,'326e0cb7df6681793b999a47211ff915eb7a5a757f491bbc13a8f2e8040eb11d'),
 'C4_native':(ROOT/'research/r43_production/native_runtime.py','007175240c0d2949bc8a9450002f6ced6f0a960212ead71a886bd04b06a746d7'),
 'C4_workspace_manifest':(C4_FREEZE,'073b254455c2257a7fc01489ee2ab0286fb8083fe2079eea317592a606a53851'),
 'C4_100_complete':(C4_OLD100/'complete.json','61cb8affd0c725f0c92709ea7ee0a9ff426eacfdc4dd7f1e89f22f35c4d4e447'),
 'C4_120_complete':(C4_OLD120/'complete.json','4ae844bfa1a31e29f6d4e1a7ac5551d6b69dc8f0f7bfc27c2a87653211794e3c'),
 'C4_100_epochs':(C4_OLD100/'epochs.jsonl','2f8235847c88b71f8cdb46d93842fb8c0b43f2731c3d3fec9a93a2efbb3347a4'),
 'C4_120_epochs':(C4_OLD120/'epochs.jsonl','49beec31ad97494a3ca181d293eb40adab3a570af25e663c11091473a47fc65e'),
 'C4_100_checkpoint':(C4_OLD100/'epoch100.pth',E100),
 'C4_120_checkpoint':(C4_OLD120/'epoch120.pth',E120),
 'official_manifest':(TEST_ID,CONTRACTS['identity_sha']),
 'common_dimensions':(ROOT/'runs/production/full-inference-20261213a/ECDetFull/report.json',CONTRACTS['dimensions_sha']),
}

def verify():
 assert os.environ['CUDA_VISIBLE_DEVICES']==''
 verified={}
 for key,(path,h) in PINS.items():
  assert len(h)==64 and path.is_file()
  s=stamp(path); assert sha(path)==h and stamp(path)==s,key
  verified[key]=dict(path=str(path),sha256=h,stat=s)
 early,late,hist=[read(PINS[k][0]) for k in ('C4_100_complete','C4_120_complete','historical_aligned_export')]
 assert (early['checkpoint_sha256'],early['checkpoint_epoch'],early['ema_updates'],early['training_images'])==(E100,100,8786,1400)
 assert (late['checkpoint_sha256'],late['checkpoint_epoch'],late['ema_updates'],late['training_images'])==(E120,120,10546,1400)
 assert late['scheduler']['schedule']['parent_sha256']==E100
 assert late['telemetry']['continuation_successful_updates']==1760 and early['scheduler']['last_iter']==69999 and late['scheduler']['last_iter']==83999
 e=[json.loads(s) for k in ('C4_100_epochs','C4_120_epochs') for s in PINS[k][0].read_text().splitlines()]
 assert [x['epoch'] for x in e]==list(range(1,121)) and e[99]['ema_updates']==8786 and e[119]['ema_updates']==10546
 assert all(a['ema_updates']<b['ema_updates'] for a,b in zip(e,e[1:]))
 assert hist['beta']==BETA and hist['epoch']==120 and hist['earlier']==str(PINS['C4_100_checkpoint'][0]) and hist['checkpoint']==str(PINS['C4_120_checkpoint'][0])
 f=read(C4_FREEZE); assert f['config_sha256']==verified['C4_config']['sha256'] and len(f['source_files'])==98
 for n,h in f['source_files'].items():
  p=SOURCE_C4/n
  assert p.is_file() and p.resolve().is_relative_to(SOURCE_C4.resolve()) and sha(p)==h,n
 c=read(C4_CONFIG)
 assert c['eval_spatial_size']==[1024,1024] and c['num_classes']==12 and c['model']=='DEIM'
 assert c['DEIM']==dict(backbone='HGNetv2',encoder='HybridEncoder',decoder='DFINETransformer')
 assert c['HGNetv2']['name']=='B5' and not c['HGNetv2']['pretrained']
 m=read(TEST_ID); dims=read(PINS['common_dimensions'][0])['dimensions']
 vis=(TEST/'visible').resolve(strict=True);assert vis.parent==TEST.resolve(strict=True) and vis.name=='visible'
 images={}
 for name in m['official_visible_ids']:
  n=Path(name);p=TEST/n
  assert n.parts==('visible',n.name) and name==f'visible/{n.name}'
  assert p.resolve(strict=True).parent==vis and not p.is_symlink() and p.is_file()
  s=stamp(p);r=m['files'][name]
  assert s[2]==r['bytes'] and sha(p)==r['sha256'] and stamp(p)==s
  assert n.stem not in images and len(dims[n.stem])==2 and min(dims[n.stem])>0
  images[n.stem]=dict(name=name,wh=dims[n.stem],stat=s)
 assert len(images)==1000 and set(dims)==set(images)
 atomic(RUN/'age_preflight.json',dict(assets=verified,source_files=98,weights=[E100,E120],beta=BETA,
        successful_updates=[8786,10546],images=images,lineage=(100,120),labels_read=False,exit_code=0))
 print('C4 same trajectory, 2 checkpoint SHA, 98 source files, and 1000 RGB bytes verified',flush=True)

if __name__=='__main__':verify()
