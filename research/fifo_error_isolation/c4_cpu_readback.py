"""Short TX read-only prep check using actual C4 metadata and archived rows. No export/score."""
from itertools import islice
import hashlib,io,gzip,json,math,os,pickletools,sys,zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.metadata import version

ROOT=Path.home()/'projects/mmd'
C4=ROOT/'runs/research/c4-e25-e50-history-20261218a'
Q=ROOT/'runs/ops/training-queue/deploy-fault-isolation-20261219'
sys.path[:0]=[str(C4),str(ROOT)]
from frozen import BASE,IN,TRAIN,CHRON,PINS,check,rd
from research.r43_production.native_runtime import native_rows
sys.path.insert(0,str(BASE))
from s0_core import stream_mapping
sys.path.insert(0,str(Q))
from outcome import assess

assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
assert version('torch')=='2.7.1+cu128' and version('torchvision')=='0.22.1+cu128'
report=IN/'endpoint/report.json';bank=IN/'endpoint/candidates.json.gz';check(report,'bank_report');check(bank,'bank')
r=rd(report)
assert r['split']=='H600' and r['images']==600 and r['checkpoint_sha256']==PINS['100']
assert len(r['classes'])==12 and r['candidate_contract']['topk']==300 and r['candidate_contract']['precision']=='FP32'
assert not r['candidate_contract']['nms'] and len(r['export_identity']['images'])==600
assert r['candidate_contract']['coordinates']=='clipped-original-normalized-cxcywh'
vals=[json.loads(x) for x in (IN/'train/epochs.jsonl').read_text().splitlines()]
epochs={}
for e in (25,50):
 p=TRAIN/f'epoch{e:03d}.pth';t=p.stat()
 assert t.st_size==1003827690 and vals[e-1]['ema_updates']==CHRON[e]
 # Read only PyTorch archive metadata, not checkpoint tensor bodies/unpickler.
 with zipfile.ZipFile(p) as z:
  a=[i for i in z.infolist() if i.filename.endswith('/data.pkl')]
  assert len(a)==1 and a[0].file_size<16<<20
  top=set(v for op,v,_ in pickletools.genops(z.read(a[0])) if op.name in ('SHORT_BINUNICODE','BINUNICODE','UNICODE'))
  assert {'model','optimizer','ema','last_epoch','module','updates'}<=top
 epochs[e]=dict(archive_bytes=t.st_size,raw_and_ema=True,updates=CHRON[e],
                checkpoint_previously_sealed_sha256=PINS[str(e)],this_test_tensor_body_not_read=True)
sl=dict(islice(stream_mapping(bank),8))
assert len(sl)==8
maximum=0.;rows=0
new={}
for s,v in sl.items():
 w,h=r['dimensions'][s]
 post=dict(boxes=[],labels=[],scores=[])
 for c,x,y,ww,hh,score in v:
  assert type(c) is int and c in range(12)
  assert all(type(val) is float and 0<=val<=1 and math.isfinite(val) for val in (x,y,ww,hh,score))
  post['boxes'].append([(x-ww/2)*w,(y-hh/2)*h,(x+ww/2)*w,(y+hh/2)*h])
  post['labels'].append(c);post['scores'].append(score)
 v2=native_rows(post,w,h)
 assert len(v2)==len(v)<=300
 assert [(b[0],b[5]) for b in v2]==[(b[0],b[5]) for b in v]
 maximum=max(maximum,max(abs(x-y) for a,b in zip(v,v2) for x,y in zip(a[1:5],b[1:5])))
 new[s]=v2;rows+=len(v2)
assert maximum<1e-12 # format semantics only; not the approved GPU witness/tolerance
with TemporaryDirectory(prefix='c4-metadata-cpu-readback-') as d:
 d=Path(d);pending=d/'candidate.pending.gz';sealed=d/'candidate.json.gz'
 with gzip.open(pending,'wt',compresslevel=1) as f:json.dump(new,f,separators=(',',':'),allow_nan=False)
 os.link(pending,sealed);pending.unlink()
 assert dict(stream_mapping(sealed))==new and list(dict(stream_mapping(sealed)))==list(new)
 h=hashlib.sha256(sealed.read_bytes()).hexdigest()
 out=dict(frozen_endpoint_fixture_sha=h,bytes=sealed.stat().st_size,actual_prior_reference_rows=rows,
          selected_archived_E100_images=8,maximum_roundtrip_coordinate_gap=maximum)
assert assess(dict(outcome='ENGINEERING_STOP',exit=0),transport=0)=='ENGINEERING_FAILURE'
assert assess(dict(outcome='SEALED_C4_TWO',exit=0),transport=0)=='COMPLETED'
raw=rd(Q.parent/'state.json');old=raw['tasks'][169];assert old['spec']['id']=='c4-e25-e50-history-20261218a' and old['status']=='queued'
print(json.dumps(dict(status='C4_SHORT_CPU_METADATA_AND_REAL_SERIALIZATION_PASS_NOT_GPU_ADMISSION',
    queue_position=170,queue_status=old['status'],epochs=epochs,fixture=out,
    torch=version('torch'),torchvision=version('torchvision'),
    user_progress_not_touched=True,no_GPU=True,no_score=True),indent=2,allow_nan=False))
