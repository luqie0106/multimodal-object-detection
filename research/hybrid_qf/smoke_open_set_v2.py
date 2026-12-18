"""Single-thread synthetic engineering witness; no experiment datasets."""
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import torch

from open_set_v2 import Bank, OpenSet, Source, bind_selected, export, pack, training_loss
from der_set.setfusion import pair_iou

torch.manual_seed(372)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
t0 = time.perf_counter()
cpu0 = time.process_time()


def bank(source, rows, query=None):
    rows = torch.as_tensor(rows, dtype=torch.float64)
    rid = torch.arange(len(rows), dtype=torch.long)
    qi = (rid.clone() if source != Source.REF else torch.full_like(rid,-1)) if query is None else torch.tensor(query)
    f = None if source >= Source.REF else torch.randn(len(rows),256)
    return Bank(source, rows, rid, qi, f)


def row(x,y,w=.25,h=.2,s=.65,c=0):
    return [c,x,y,w,h,s]


d = bank(Source.D,[row(.400,.45,s=.30),row(.387,.45,s=.95),row(.400,.45,s=.25,c=1)],[0,1,0])
e = bank(Source.E,[row(.431,.45,s=.43),row(.446,.45,s=.91)])
r = bank(Source.R,[row(.397,.45,s=.58),row(.433,.45,s=.60)])
orig = bank(Source.REF,[row(.740,.75,w=.09,h=.09,s=.97)])
x = pack([d,e,r,orig])
assert x["group"][0]==x["group"][2] and not x["visible"][-1]
model = OpenSet()
gt = torch.tensor([[.402,.45,.25,.2],[.432,.45,.25,.2]])
cs = torch.zeros(len(gt),dtype=torch.long)
optim = torch.optim.AdamW(model.parameters(),lr=.001)
out = model(x)
stats = training_loss(out,gt,cs)
stats["loss"].backward()
gn = {n:float(dict(model.named_parameters())[n].grad.norm()) for n in
      ["delta.weight","q_native.weight","q_generated.weight","duplicate.0.weight",
       "class_head.weight","project.0.weight","project.1.weight","project.2.weight"]}
assert all(v>0 for v in gn.values()), gn
assert stats["match"]==2 and stats["credible"] > 2
assert stats["same"]>0 and stats["different"]>0 and stats["rank_hard"]>0, stats
bp = model.delta.weight.detach().clone()
optim.step()
assert not torch.equal(bp,model.delta.weight)
assert (out["quality"][:,1:] <= out["quality"][:,:-1]).all()

# Integrity: check exact same-pass query/class crosswalk and reject altered rows.
bs = bind_selected(Source.D,d.rows,torch.tensor([0,12,1]),d.rows[:,1:5],d.rows[:,5],d.feature,classes=12)
assert torch.equal(bs.query_id,torch.tensor([0,1,0]))
try:
    bind_selected(Source.D,d.rows,torch.tensor([0,12,1]),d.rows[:,1:5],d.rows[:,5]+1e-5,d.feature,classes=12)
    raise AssertionError("accepted wrong-pass score")
except ValueError:
    pass
for side in (Source.GD,Source.RES1280,Source.B2):
    side_b = bank(side,[row(.65,.60)])
    try:
        pack([d,side_b])
        raise AssertionError("activated unapproved side type")
    except ValueError:
        pass
    check = pack([d,side_b],allow_future=True)
    assert not check["visible"][-1] and not check["feature"][-1].any()

# Surgical assembly witness, distinct from actual optimized predictions.
with torch.no_grad():
    o = model(x)
    n = len(x["rows"])
    o["logits"].fill_(-8.)
    o["logits"][:,0] = 1.
    o["logits"][:,12] = -8.
    o["logits"][0,0] = 0.
    o["logits"][0,12] = .25 # even lower than bg logit; best localization
    o["quality"].fill_(-8.)
    o["quality"][0] = 5.
    o["quality"][1] = -1.
    o["quality"][3] = 2.
    o["quality"][4] = -.5
    o["link"].fill_(-9.)
    pair = (o["u"]==0)&(o["v"]==1)
    assert pair.sum()==1
    o["link"][pair] = 9. # a modeled duplicate, not suppressed by fixed IoU
    # A second hypothesis from E's second seed actually wins with a distinct box.
    loc = ((o["seed"]==4)&(o["kind"]==1)).nonzero().item()
    o["exact"][loc] = torch.tensor([.70,.48,.10,.11],dtype=torch.float64)
    o["quality"][loc] = 3.
    # Lower q for the competing high confidence REF.
    base = orig.rows
    ry, log = export(o,base)
    assert log["learned_duplicate"]==1 and log["same_group"]>=1
    assert {0,3}.issubset(log["selected"].tolist()) and 1 not in log["selected"].tolist()
    assert 0 < pair_iou(o["exact"][[0]].float(),o["exact"][[3]].float())[0].item()-.70
    assert loc in log["selected"].tolist() and 4 not in log["selected"].tolist()
    for k,nn in enumerate(log["selected"].tolist()):
        if nn < n:
            assert torch.equal(ry[k,1:5].view(torch.int64),x["rows"][nn,1:5].view(torch.int64))
    off, receipt = export(None,base,enabled=False)
    assert off is base and receipt["passthrough"]

# 100 filled seats and a rank-1 reference can be displaced by a non-reference row.
with torch.no_grad():
    box_grid = [row(.04+.09*(i%10),.04+.09*(i//10),.025,.025,.99-i*.003) for i in range(100)]
    many_ref = bank(Source.REF,box_grid)
    extra = bank(Source.D,[row(.98,.98,.025,.025,.001)])
    sx = pack([extra,many_ref])
    s = model(sx)
    s["logits"].fill_(-9.)
    s["logits"][:,0] = 5.
    s["logits"][0,0] = 0.
    s["logits"][0,12] = .25
    s["quality"].fill_(0.)
    s["quality"][1] = -9. # remove top old REF despite its native rank
    s["quality"][-1] = -9.
    s["quality"][0] = 8. # quality offsets its low class response
    s["link"].fill_(-9.)
    full, act = export(s,many_ref.rows)
    assert len(full)==100 and 0 in act["selected"].tolist() and 1 not in act["selected"].tolist()
    assert torch.equal(full[torch.where(act["selected"]==0)[0][0],1:5].view(torch.int64),extra.rows[0,1:5].view(torch.int64))

# Worst-size synthetic tensor shape, one true backward on it, no image model.
with torch.no_grad():
    coords = [row(.025+.94*(i%30)/29,.025+.94*(i//30)/9,.025,.025,.3+i*.0005) for i in range(300)]
    cap = pack([bank(Source.D,coords),bank(Source.E,coords),bank(Source.R,coords),many_ref])
t1 = time.perf_counter()
model.zero_grad(set_to_none=True)
stress = model(cap)
stress_stats = training_loss(stress,gt,cs)
stress_stats["loss"].backward()
assert len(stress["exact"])==1900 and stress["u"].numel() <= 1900*4*8
rout, rout_log = export(stress,many_ref.rows)
assert len(rout)<=100 and torch.isfinite(rout).all()
ratio = (1<<20) if sys.platform=="darwin" else 1024
print(json.dumps(dict(
    synthetic_cpu=True, real_images=0, scientific_ap=None, gpu_s=0, torch=torch.__version__,
    changes_native_baseline=False, small_matches=stats["match"], credible=stats["credible"],
    similar=stats["same"],distinct=stats["different"],rank_pairs=stats["rank_pairs"],
    high_score_low_quality_pairs=stats["rank_hard"],grad_norms=gn,
    native_bitwise=True, off_identical=True, same_seed_rejections=log["same_group"],
    learned_duplicate_rejections=log["learned_duplicate"], near_true_iou=float(pair_iou(o["exact"][[0]].float(),o["exact"][[3]].float())[0].item()),
    new_box_wins=True,top_old_ref_displaced=True,seats=100,
    lower_class_than_background_can_win=True,future_types_geometry_only=True, max_seeds=len(cap["rows"]),max_hypotheses=len(stress["exact"]),sparse_edges=len(stress["u"]),
    wall_s=time.perf_counter()-t0, cpu_s=time.process_time()-cpu0,
    stress_wall_s=time.perf_counter()-t1,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/ratio,
    source_sha256=hashlib.sha256(Path(__file__).with_name("open_set_v2.py").read_bytes()).hexdigest(),
),indent=2))
