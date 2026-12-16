import gc
import hashlib
import importlib.metadata
import json
import math
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT=Path.cwd()
stem='003299'
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(ROOT/'runs/research/p-hard-20261216a-pickle-resume/source'))
import score as v
from e05_competition_eval import Box
c,s=v.c,v.s
assert v.c.sha(v.CBASE/'native.json.gz')==v.CREF['native.json.gz']
assert v.c.sha(v.OLD/'base.pkl')=='3087f9271087fb563f889b8d971fdf484acf441b9d319fc7b16e77ab2223c046'
assert v.c.sha(c.B)==v.BSHA
canon=c.read(c.B)
image=next(x for x in canon['images'] if Path(x['file_name']).stem==stem)
order=[Path(x['file_name']).stem for x in canon['images']]
import gzip
with gzip.open(v.CBASE/'native.json.gz','rt') as f:
    doc=json.load(f)
assert doc['stems']==order
i=order.index(stem)
src=doc['raw'][i]; flat=doc['flat'][i]
del doc,canon
out=v.read_sealed_c()
ref=dict(outputs=out['C']['preds']['pool'][stem],
         single=out['C']['preds']['single'][stem],
         origin=out['C']['origins'][stem])
schema={key:dict(dtype=str(x.dtype),shape=x.shape, order=('F' if x.flags.f_contiguous and not x.flags.c_contiguous else 'C'),
                 sha256=hashlib.sha256(x.tobytes(order='A')).hexdigest()) for key,x in out['C']['score'].items()}
del out;gc.collect()
with (v.OLD/'base.pkl').open('rb') as f:
    bank,_,_=pickle.load(f)
streams=(v.nms(v.tagged(src,'C')),bank['R0'][stem],bank['D'][stem])
view=SimpleNamespace(c=SimpleNamespace(trace=lambda per,ww:c.trace(per,ww,verify=False)),top_predictions=v.top_predictions)
new,traced,_=s.pool(view,streams)
labels=['category','x_center','y_center','width','height','confidence']
def arr(b): return (int(b.category),*[float(a) for a in b.xywh],float(b.confidence))
rec=[]
for rank,(newbox,oldbox) in enumerate(zip(new,ref['outputs'])):
    if newbox==oldbox:
        continue
    a,b=arr(newbox),arr(oldbox)
    diff=[dict(field=k,actual=x,expected=y,difference=x-y,
               actual_hex=float(x).hex(),expected_hex=float(y).hex(),
               delta_in_expected_f64_ulp=((x-y)/math.ulp(y) if y!=0 else None))
          for k,x,y in zip(labels,a,b) if x!=y]
    sig=s.sig(traced[rank])
    rr=ref['origin'][rank]
    rec.append(dict(rank0=rank,rank1=rank+1,actual=list(a),expected=list(b),diff=diff,
                    identity_equal=(sig==rr),actual_lineage=sig,expected_lineage=rr,
                    members=[dict(source=int(k),vote=float(q),raw=arr(z),ids=ids) for k,q,z,ids in traced[rank]]))
def file(p): return dict(path=str(p),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
sig0=[s.sig(x) for x in traced]
comparison=dict(stem=stem,source_sha256=v.CREF['native.json.gz'],C_pickle_sha256=v.CREF['score-internal.pkl'],
                canonical_index0=i,image_id=image['id'],dimensions=[image['width'],image['height']],
                runtime=dict(python=sys.executable,numpy=importlib.metadata.version('numpy'),
                             ensemble_boxes=importlib.metadata.version('ensemble-boxes'),
                             wbf=file(c.W.__file__),trace=file(c.__file__),s_pool=file(s.__file__)),
                scope='exactly one B700 stem / no E05 AP / no GPU',
                old_C_cache_arrays=schema,input_lengths=[len(src),len(flat),*(len(st) for st in streams)],
                native_single_exact=(v.top_predictions(v.only(streams[0]))==ref['single']),
                predicted_counts=[len(new),len(ref['outputs'])],pool_exact=(new==ref['outputs']),
                categories_equal=([x.category for x in new]==[x.category for x in ref['outputs']]),
                lineage_equal=(sig0==ref['origin']),lineage_sets_equal=(set(sig0)==set(ref['origin'])),
                order_diff_pairs=[j for j,(l,r) in enumerate(zip(sig0,ref['origin'])) if l!=r],
                different_rows=len(rec),first_difference=rec[0] if rec else None,
                complete_diffs=rec)
print(json.dumps(comparison,ensure_ascii=False,allow_nan=False,indent=2))
