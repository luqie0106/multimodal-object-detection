"""Two immutable B700 native forward streams, plus 8-image C700 parity."""
import gzip
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from common import OLD, FIRST, JOB, PARENTS, ASSETS, BUDGET, checked, identity, sha, read, write, import_old

now = time.monotonic
limit = float(os.environ['CNEAR_GPU_DEADLINE'])
start = now()
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
assert torch.cuda.device_count() == 1 and '5050' in torch.cuda.get_device_name(0)
torch.cuda.set_per_process_memory_fraction(BUDGET['reserved']/torch.cuda.get_device_properties(0).total_memory)
api = import_old('export')
import quality
from engine.edgecrafter import decoder as ops
for path,dig in ((api.UP/'engine/edgecrafter/decoder.py',api.DEC),(api.UP/'engine/edgecrafter/utils.py',api.UTIL),
                 (api.FA/'src/quality.py',api.READER),
                 (api.FA/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml',api.CFG)):
    checked(path,dig)
assert Path(ops.__file__).resolve() == (api.UP/'engine/edgecrafter/decoder.py').resolve()
proof = read(FIRST/'identities.json')
cfg = quality.cfg()
model = cfg.model.requires_grad_(False).eval().cuda()
post = cfg.postprocessor.eval().cuda()
assert post.num_classes == 12 and post.num_top_queries == 300 and post.use_focal_loss and not post.remap_mscoco_category
assert model.decoder.decoder.eval_idx == 3 and model.decoder.query_select_method == 'default' and not model.decoder.learn_query_content

def model_load(arm):
    p = OLD/'C'/PARENTS[arm][0]
    s = proof['parent_stat'][arm]
    assert identity(p) == tuple(s), p
    data = torch.load(p, map_location='cpu', weights_only=False, mmap=True)
    model.load_state_dict(data['ema']['module'], strict=True)
    assert identity(p) == tuple(s)
    del data

ctx = {}
select = model.decoder._select_topk
def track(M,p,anc,n):
    ret = select(M,p,anc,n)
    ids = p.max(-1).values.topk(n,dim=-1).indices
    assert ids.shape == (1,300)
    if ctx['cert']:
        assert len(ids[0].unique()) == 300 and torch.equal(M[:,ids[0]],ret[0])
    ctx['grid'] = ids[0].cpu().numpy()
    return ret
model.decoder._select_topk = track

images = OLD/'B-images.json'
checked(images, ASSETS['B-images.json'])
metadata = read(images)
assert not metadata['annotations']
frames = metadata['images']
assert len(frames) == len({v['id'] for v in frames}) == 700
ds = cfg.yaml_cfg['val_dataloader']['dataset']
assert [t['type'] for t in ds['transforms']['ops']] == ['Resize','ConvertPILImage','Normalize']
assert tuple(ds['transforms']['ops'][0]['size']) == (1024,1024)
ds['ann_file'] = str(images)
native_val = cfg.val_dataloader
ix = {k:i for i,k in enumerate(native_val.dataset.ids)}
assert set(ix) == {v['id'] for v in frames}
loader = torch.utils.data.DataLoader(
    torch.utils.data.Subset(native_val.dataset,[ix[z['id']] for z in frames]),
    batch_size=1, shuffle=False, num_workers=2, collate_fn=native_val.collate_fn)
name = lambda v: Path(v['file_name']).stem
assert len({name(v) for v in frames}) == 700
checked(OLD/'C/native.json.gz', ASSETS['C/native.json.gz'])
checked(OLD/'C/queries.npz', ASSETS['C/queries.npz'])
with gzip.open(OLD/'C/native.json.gz','rt') as h:
    old = json.load(h)
with np.load(OLD/'C/queries.npz',allow_pickle=False) as q:
    old_grid = q['grid'][:8]
assert old['stems'] == [name(v) for v in frames]

def forward(x,frame,i):
    w,h = frame['width'],frame['height']
    ctx['cert'] = i<=32
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pred = model(x)
    r,flat,_ = api.post_rows(pred,post,w,h,quality.native_to_rows,i<=32)
    assert now()<limit-1 and torch.cuda.max_memory_reserved()<=BUDGET['reserved']
    return r,flat,ctx['grid'].copy()

with torch.inference_mode():
    model_load('C700')
    for arm in ('C350','MID'):
        out = JOB/arm
        out.mkdir()
        stems,rows,flat,grid,prefix = [],[],[],[],[]
        if arm == 'MID':
            model_load('C700')
            delta = FIRST/'midpoint-encoder.pt'
            checked(delta, proof['midpoint_sha'])
            state = model.state_dict()
            update = torch.load(delta,map_location='cpu',weights_only=True)
            assert len(update) == 222 and all(k.startswith('encoder.') for k in update)
            for k,v in update.items():
                assert v.dtype == state[k].dtype and v.shape == state[k].shape
                state[k].copy_(v)
            del state,update
        t8=None
        for i,(x,tt) in enumerate(loader,1):
            frame = frames[i-1]
            assert int(tt[0]['image_id']) == frame['id']
            assert tuple(tt[0]['orig_size'].tolist()) == (frame['width'],frame['height'])
            assert x.shape == (1,3,1024,1024)
            x=x.cuda()
            if arm == 'C350' and i<=8:
                r,f,g = forward(x,frame,i)
                assert np.array_equal(r,np.asarray(old['raw'][i-1])) and f.tolist()==old['flat'][i-1]
                assert np.array_equal(g,old_grid[i-1]), ('C700 parity',i)
                prefix.append((x,frame,i))
                if i<8: continue
                model_load('C350')
                bunch=prefix
            else:
                bunch=[(x,frame,i)]
            for v,m,j in bunch:
                r,f,g = forward(v,m,j)
                stems.append(name(m)); rows.append(r.tolist()); flat.append(f.tolist()); grid.append(g)
            if i==8:
                prefix=[]; t8=now()
                if arm=='C350': del old,old_grid
            if i==32:
                todo=(700-32)+(700 if arm=='C350' else 0)
                projected=(now()-t8)/24*1.2*todo+(18 if arm=='C350' else 9)
                remaining=limit-now()
                write(out/'admission.json',dict(images=32, remaining_s=remaining, projected_s=projected,
                      reserved=torch.cuda.max_memory_reserved(), passed=projected<remaining))
                assert projected<remaining, 'steady throughput exceeds remaining GPU budget'
        assert stems == [name(v) for v in frames]
        gz = out/'native.json.gz'
        with gzip.open(gz,'wt',compresslevel=1) as fp:
            json.dump(dict(stems=stems,raw=rows,flat=flat),fp,allow_nan=False,separators=(',',':'))
        np.savez(out/'grid.npz',grid=np.stack(grid))
        write(out/'export.json',dict(images=700, native_sha=sha(gz), grid_sha=sha(out/'grid.npz'),
             seconds=now()-start,reserved_bytes=torch.cuda.max_memory_reserved()))
