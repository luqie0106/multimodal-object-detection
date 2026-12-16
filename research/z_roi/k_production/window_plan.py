"""After exact anchor only: reproduce frozen K router on the already sealed mature RGB rows."""
import importlib.util,os,sys
from pathlib import Path

from sealed import *
sys.path.insert(0,str(ROOT))
from r15_score import read as download
from r38_r39_evaluate import unpack
from r9_cpu.d2_rt_duplicates_lib import nms
from e05_competition_eval import top_predictions,valid_box


def run():
 assert os.environ['CUDA_VISIBLE_DEVICES']==''
 p=read(RUN/'anchor_fusion.json');g=read(RUN/'anchor.json')
 assert p['original_s0_exact_images']==1000 and p['anchor_sha']==ANCHOR and g['anchor_exact'] and g['anchor_sha256']==ANCHOR
 q=verify_donor()
 identity=read(TEST_ID)
 files=identity['files'];ids=identity['official_visible_ids'];names={Path(x).stem:x for x in ids}
 assert len(names)==len(ids)==1000 and set(ids)<=set(files)
 ref=ROOT/'runs/production/full-inference-20261213a/ECDetFull/report.json'
 # Source of the existing common original image dimensions only, never the Full detector predictions.
 assert sha(ref)==CONTRACTS['dimensions_sha']
 dims=read(ref)['dimensions'];assert set(dims)==set(names)==set(q['dimensions'])
 assert dims==q['dimensions']
 ip=FWD/'common.py'
 assert sha(ip)==read(FWD/'ready.json')['files_sha256']['common.py']
 spec=importlib.util.spec_from_file_location('frozen_k_common',ip)
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 b=unpack(download(CACHE/'candidates.json.gz'))
 assert set(b)==set(names) and sum(map(len,b.values()))==299978
 routed=0; plan={};stamps={}
 for stem,name in names.items():
  f=TEST/name
  # IDs in the unchanged official manifest are canonical visible/<basename>, not bare names.
  n=Path(name); v=(TEST/'visible').resolve(strict=True)
  assert n.parts==('visible',n.name) and name==f'visible/{n.name}'
  assert v.parent==TEST.resolve(strict=True) and v.name=='visible'
  assert f.resolve(strict=True).parent==v and not f.is_symlink() and f.is_file()
  st=stamp(f);assert st[2]==files[name]['bytes'] and sha(f)==files[name]['sha256'] and st==stamp(f),name
  stamps[stem]=st
  rows=b[stem];assert all(map(valid_box,rows))
  iy={id(r):i for i,r in enumerate(rows)}
  stable=top_predictions(nms([r for r in rows if r.confidence>=.001],.7))
  z=min((r for r in stable if r.confidence>=.05 and 16<=1024*max(r.xywh[2:])<=128),
        key=lambda r:(-r.confidence,iy[id(r)]),default=None)
  wh=dims[stem]
  if z is None: plan[stem]=None
  else:
   routed+=1;plan[stem]=dict(anchor_raw_row=iy[id(z)],window=m.windows(*wh,z.xywh)['K'])
 assert 0<routed<=1000
 atomic(RUN/'windows.json',dict(frames=plan,routed=routed,dimensions=dims,official_names=names,files_verified=stamps,
         full_parent_forwards=0,candidate_sha=DONOR['candidate_sha256'],checkpoint_sha=DONOR['checkpoint_sha256']))
 print('ROUTED',routed,flush=True)


if __name__=='__main__':run()
