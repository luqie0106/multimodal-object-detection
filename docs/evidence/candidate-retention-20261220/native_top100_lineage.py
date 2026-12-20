"""Read-only family audit; no training, labels used only after all candidate and baseline seals verify."""
from pathlib import Path
from collections import Counter
import hashlib,json,gzip,itertools,sys,csv
import numpy as np
X=Path("runs/research"); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def pin(p,h):
    assert p.is_file() and not p.is_symlink() and sha(p)==h,p
    return p
def rd(p):return json.loads(p.read_text())
def gz(p):
    with gzip.open(p,"rt") as f:return json.load(f)
arms={}; ev={}
Y=X/"astra-round7-yolo26m-p2-stock-e40-20261220a/h600/p2/e40"
s=rd(Y/"receipt.json"); f=pin(Y/"candidates.jsonl.gz","b1450a96e98b1474ee7b6c67ed4e8d97bdd27629540877c2b329824dcc6a9259")
assert s["candidate_sha256"]==sha(f) and not s["read_labels"] and s["image_count"]==600
with gzip.open(f,"rt") as fp:
    arms["YOLO_P2_E40"]={Path(z["image"]).stem:z["rows"] for z in map(json.loads,fp)}
ev["YOLO_P2_E40"]=(str(f),sha(f))
P=X/"astra-r7-gap-p3-paired-20261220a-temp-off-r1/export"
s=rd(pin(P/"complete.json","2149032041de07a2845f0f2ee62c8e3250041d4e957cacef32de24f74a7f04b5"))
f=pin(P/"HARD.json.gz",s["branches"]["HARD"])
arms["P3_HARD"]={k:[r for q in ("id","hflip") for r in v[q]["rows"]] for k,v in gz(f).items()}
ev["P3_HARD"]=(str(f),sha(f))
G=X/"astra-r7-guided-c2-paired-20261220a-temp-off-r2/candidate-export"
f=pin(G/"complete.json","bbb3684dcb6d4e069c5a7ea4928e5b167baffeabfa44191a39e4135e8c861c7a")
s=rd(f); b={}
for q in s["chunks"]:
    z=rd(pin(G/q["receipt"],q["sha256"]))
    with gzip.open(pin(G/z["bank"],z["sha256"]),"rt") as fp:
        for r in map(json.loads,fp):
            assert r["stem"] not in b
            b[r["stem"]]=[u["row"] for u in r["arms"]["hard"]["native"]]
arms["GUIDED_HARD"]=b; ev["GUIDED_HARD"]=(str(f),sha(f))
D=X/"astra-r7-dla-s4-lp8-paired-20261220a-temp-off-r1/candidate-export"
f=pin(D/"complete.json","94a79ccc78fd6105fca93f16eaf7be08e5cf585bc50747e22afff878dfe486cb")
s=rd(f); b={}
for q in s["chunks"]:
    file=q["file"]
    r=rd(pin(D/file.replace(".json.gz",".seal.json"),q["seal_sha256"]))
    for z in gz(pin(D/file,r["chunk_sha256"])):
        assert z["stem"] not in b
        rows=z["arms"]["native_S4"]["project_native"]
        assert all(len(u)==9 and u[2]==u[3] and int(u[3])==u[3] for u in rows), "source/export class parity"
        # 9 fields: level,cell,source_cls,export_cls,cx,cy,w,h,score. First field is not class.
        b[z["stem"]]=[[u[3],*u[4:9]] for u in rows]
arms["DLA_NATIVE_S4"]=b;ev["DLA_NATIVE_S4"]=(str(f),sha(f))
base={}; A=X/"astra-fusion-round3-a-20261219a-r1"
for pool,h in (("P13E2","bef9ea7f82af5c50ad1a2e30e10ed0b1cd837a30c073805bf71b015291d994cd"),("P2E2","a471bfec85dddadcd447ff63d56962e891352be110ac2434679a4dca09be9d95")):
    with np.load(pin(A/(pool+"-paired.npz"),h),allow_pickle=False) as a:
        order=a["stems"].tolist()
        if base: assert stems==order
        stems=order
        assert len(stems)==len(set(stems))==600
        base[pool]=a["winners"]>=0
        assert base[pool].shape==(4028,10)
        assert all(set(z)==set(stems) for z in arms.values())
truth=gz(pin(Path("runs/val/mmd-r9b/joint-v1/truth.json.gz"),"3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d"))["truth"]
assert set(truth)==set(stems) and sum(map(len,truth.values()))==4028
from statistics import median
if len(sys.argv)!=2:
    raise SystemExit("usage: native_top100_lineage.py NEW_OUTPUT_DIR")
out=Path(sys.argv[1]);out.mkdir()
names=list(arms)
DIMS=Path("runs/val/mmd-r9b/joint-v1/dimensions.json")
dims=rd(pin(DIMS,"28af2194e8ac9171b8c2eac0cbd2aeb5442cb3280ea3662f7a4ea9656bf74188"))
assert set(dims)==set(stems)
assert all(len(v)>=2 and min(v[:2])>0 for v in dims.values())

def ious(gt,b):
    t=np.asarray(gt,dtype=float).reshape(-1,6); q=np.asarray(b,dtype=float).reshape(-1,6)
    if not len(q):
        return np.zeros((len(t),0))
    p=np.c_[t[:,1:3]-t[:,3:5]/2,t[:,1:3]+t[:,3:5]/2]
    r=np.c_[q[:,1:3]-q[:,3:5]/2,q[:,1:3]+q[:,3:5]/2]
    n=np.maximum(0,np.minimum(p[:,None,2:],r[None,:,2:])-np.maximum(p[:,None,:2],r[None,:,:2])).prod(2)
    d=(p[:,2:]-p[:,:2]).prod(1)[:,None]+(r[:,2:]-r[:,:2]).prod(1)[None,:]-n
    return np.where(t[:,0,None]==q[None,:,0],np.divide(n,d,out=np.zeros_like(n),where=d>0),0.)
def table(name,rows):
    assert rows
    with (out/name).open("x",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n"); w.writeheader();w.writerows(rows)
route_events=[];gt_events=[];off=0
for s in stems:
    gt=truth[s]
    W,H=dims[s][:2]
    rr={}
    for k,arm in arms.items():
        src=arm[s]
        assert all(len(r)==6 and int(r[0])==r[0] and 0<=int(r[0])<12 and all(np.isfinite(r)) and r[3]>0 and r[4]>0 for r in src)
        rows=sorted((r for r in src if r[5]>=.001),key=lambda r:-r[5]) # stable, no source tie reorder
        ii=ious(gt,rows)
        rr[k]=(rows,ii)
    for j,g in enumerate(gt):
        raw=[];kept=[];detail=[]
        for k,(rows,ii) in rr.items():
            q=ii[j]
            r=np.flatnonzero(q>=.75)
            if not r.size:
                continue
            a=int(r[0]);qmax=int(np.argmax(q))
            k100=min(len(q),100)
            cap=rows[k100-1][5]
            raw.append(k)
            if a<100:
                kept.append(k)
            before=[l for l in rows[:min(a,100)]]
            same=sum(int(l[0])==int(g[0]) for l in before)
            detail.append(dict(route=k,first_eligible_rank=a+1,first_eligible_score=rows[a][5],first_eligible_iou=q[a],
               best_native_rank=qmax+1,best_native_iou=q[qmax],best_top100_same_class_iou=q[:k100].max(),
               same_class_in_front_up_to_100=same,other_class_in_front_up_to_100=len(before)-same,
               cap_score=cap,cutoff_tie=int(rows[a][5]==cap),gap_eligible_to_cap=cap-rows[a][5],n_full=len(rows),
               n_qualifying=int(r.size),n_qualifying_top100=int((r<100).sum())))
        if not raw:
            continue
        miss13=not bool(base["P13E2"][off+j,5]);miss2=not bool(base["P2E2"][off+j,5])
        if not (miss13 and miss2):
            continue
        gt_id=f"H600-{off+j:04d}"  # blinded deterministic index; no stem or boxes in deliverable
        a=g[3]*g[4]*W*H
        scale_bin="small" if a<32**2 else "medium" if a<96**2 else "large"
        lsmall=int(1024*np.sqrt(a)/max(W,H)<32)
        state="lost_at_top100_all_four" if not kept else "still_covered_after_top100"
        gt_events.append(dict(gt_id=gt_id,gt_class=int(g[0]),area_bin=scale_bin,letterbox_lt32=lsmall,
             full_cover_routes=";".join(raw),top100_cover_routes=";".join(kept) or "none",
             n_full_cover_routes=len(raw),n_top100_cover_routes=len(kept),first_observed_unions_loss_or_survival=state))
        for d in detail:
            route_events.append({**gt_events[-1],**d})
    off+=len(gt)
assert off==4028
lost=[r for r in gt_events if r["n_top100_cover_routes"]==0]
live=[r for r in gt_events if r["n_top100_cover_routes"]>0]
assert len(lost)+len(live)==len(gt_events)
assert all(r["first_eligible_rank"]>100 and r["n_qualifying_top100"]==0 and r["best_top100_same_class_iou"]<.75 for r in route_events if r["gt_id"] in {g["gt_id"] for g in lost})
table("gt-iou75-native-top100.csv",gt_events)
table("route-iou75-native-top100.csv",route_events)
stats=[
    dict(scope="all_four_union",group="all",union_full=len(gt_events),union_top100=len(live),union_loss=len(lost)),
]
for k in sorted({r["gt_class"] for r in gt_events}):
    full=sum(r["gt_class"]==k for r in gt_events); loss=sum(r["gt_class"]==k for r in lost)
    stats.append(dict(scope="by_class",group=k,union_full=full,union_top100=full-loss,union_loss=loss))
for k in ("small","medium","large"):
    full=sum(r["area_bin"]==k for r in gt_events);loss=sum(r["area_bin"]==k for r in lost)
    stats.append(dict(scope="by_original_area",group=k,union_full=full,union_top100=full-loss,union_loss=loss))
for k in (0,1):
    full=sum(r["letterbox_lt32"]==k for r in gt_events);loss=sum(r["letterbox_lt32"]==k for r in lost)
    stats.append(dict(scope="by_letterbox_small",group=k,union_full=full,union_top100=full-loss,union_loss=loss))
for k in (1,2,3,4):
    full=sum(r["n_full_cover_routes"]==k for r in gt_events);loss=sum(r["n_full_cover_routes"]==k for r in lost)
    stats.append(dict(scope="by_number_of_native_routes",group=k,union_full=full,union_top100=full-loss,union_loss=loss))
table("union-iou75-native-top100-summary.csv",stats)
summary=[]
for k in names:
    full=[r for r in route_events if r["route"]==k]
    kept=[r for r in full if r["n_qualifying_top100"]>0]
    lostroute=[r for r in full if r["n_qualifying_top100"]==0]
    lostall=[r for r in lostroute if r["n_top100_cover_routes"]==0]
    summary.append(dict(route=k,native_gt=len(full),top100_gt=len(kept),lost_route_gt=len(lostroute),
                        rescued_by_other_top100=len(lostroute)-len(lostall),part_of_union_loss_gt=len(lostall),
                        median_first_rank_lost=median([r["first_eligible_rank"] for r in lostall]) if lostall else "NA",
                        median_same_class_ahead_lost=median([r["same_class_in_front_up_to_100"] for r in lostall]) if lostall else "NA",
                        tied_at_cap_union_lost=sum(r["cutoff_tie"] for r in lostall)))
table("route-iou75-native-top100-summary.csv",summary)
print(json.dumps({"gt":len(gt_events),"lost":len(lost),"still":len(live),"route_summary":summary,"pins":ev},ensure_ascii=False))
