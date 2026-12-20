"""Join immutable official S0 winners, E05 rows and the four-native .75 ledger. No rescoring or policy."""
from pathlib import Path
from collections import Counter
import sys,csv,gzip,json,hashlib
import numpy as np
root=Path.cwd();sys.path.insert(0,str(root))
import e05_competition_eval as E
X=Path("runs/research")
A=X/"astra-fusion-round3-a-20261219a-r1"
Y=X/"astra-r7-yolo26m-paired-e20-e40-mature-a-s0-20261220a"
G=X/"astra-r7-guided-c2-cpu-score-20261220a"
def pin(p,h):
    assert p.is_file() and not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==h,p
    return p
def read(p,h):return json.loads(pin(p,h).read_bytes())
def gz(p,h):
    with gzip.open(pin(p,h),"rt") as f:return json.load(f)
def box(r): return E.Box(int(r[0]),tuple(r[1:5]),r[5])
def iou(a,b):return E.iou(a.xyxy,b.xyxy)
pin(Path(E.__file__),"22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2")
assert E.IOU_THRESHOLDS[5]==.75
out=Path(sys.argv[1]);before=out/"gt-iou75-native-top100.csv"
with before.open() as f:
    chosen={r["gt_id"]:r for r in csv.DictReader(f)}
assert len(chosen)==315
yr=read(Y/"complete.json","2b84877d66ce9fddad03d6746a4c68294ba30cab93a6c5ff5cacf8aa996cf311")
yb=read(Y/"pre-label-seal.json",yr["pre_label_sha256"])
gr=read(G/"complete.json","f7f81f8c4347ff146ce76b921b6ae8a7ff23ee55ab817ca615f5c8cd38bb929c")
gb=read(G/"before-labels.json","02c3401038a160ebfc5a0d00290d9165419dd41b5f3a0082f77a4528b77720cc")
assert yb["labels_read"] is False and yr["append_weight"]==gr["append_weight"]==gb["append_weight"]==2
raw=gz(Path("runs/val/mmd-r9b/joint-v1/truth.json.gz"),"3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d")["truth"]
truth={s:tuple(map(box,v)) for s,v in raw.items()}
refs={
    "P13E2":("1423133c99465cf625584b01b1697a1a32b86ecd3f6b70f3dc484519c93593d9",
             "bef9ea7f82af5c50ad1a2e30e10ed0b1cd837a30c073805bf71b015291d994cd"),
    "P2E2":("2100a414d08200248ec9b4729560d95888b452b35d60f45e5eaeeb3592f9cef5",
             "a471bfec85dddadcd447ff63d56962e891352be110ac2434679a4dca09be9d95")}
def ledger(p,h):
    with np.load(pin(p,h),allow_pickle=False) as z:
        s=z["stems"].tolist();w=z["winners"]
        assert len(s)==len(set(s))==600 and set(s)==set(truth) and w.shape==(4028,10)
        return s,w[:,5].astype(int)
def classify(rr,g,w,other):
    q=[j for j,r in enumerate(rr) if r.category==g.category and iou(r,g)>=.75]
    if not q:
        return ("no_qualifying_final_S0",0,0,0)
    assert all(j in w for j in q),"eligible S0 row not assigned, .75 greedy invariant"
    same=sum(rr[j].xywh==other.xywh for j in q)
    return ("exact_previous_geometry_claimed_other_GT" if same else "other_qualifying_geometry_claimed_other_GT",
            len(q),len({w[j] for j in q}),same)
def write(fn,rows):
    assert rows
    with (out/fn).open("x",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator="\n");writer.writeheader();writer.writerows(rows)
summ=[];detail=[];cross=[];all_follow={}
for pool,(bp,bh) in refs.items():
    ss,a=ledger(A/f"{pool}-paired.npz",bh)
    ar=gz(A/f"{pool}-noGT.json.gz",bp)
    assert ss==list(ar)
    for d,rec in [(G,gr),(Y,yr)]:
        f=f"{pool}-A.npz";order,aa=ledger(d/f,rec["paired_assets"][f])
        assert ss==order and np.array_equal(a,aa)
    specs={}
    for n in ("p2_e40","stock_e40"):
        f=f"{pool}-{n}"
        specs["YOLO_"+n.upper()]=(Y/(f+"-noGT.json.gz"),yb["predictions"][f+"-noGT.json.gz"],Y/(f+".npz"),yr["paired_assets"][f+".npz"])
    f=f"{pool}-hard"
    specs["GUIDED_HARD"]=(G/(f+"-noGT.json.gz"),gb["assets"][f+"-noGT.json.gz"],G/(f+".npz"),gr["paired_assets"][f+".npz"])
    for k,spec in specs.items():
        p,ph,e,eh=spec
        br=gz(p,ph);order,b=ledger(e,eh);assert order==ss and set(br)==set(ar)
        ct=Counter(); off=0
        for s in ss:
            av=list(map(box,ar[s]));bv=list(map(box,br[s])); tg=truth[s]
            assert len(av)<=100 and len(bv)<=100
            x=a[off:off+len(tg)];y=b[off:off+len(tg)]
            ax={j:i for i,j in enumerate(x) if j>=0};bx={j:i for i,j in enumerate(y) if j>=0}
            assert len(ax)==sum(x>=0) and len(bx)==sum(y>=0)
            for i,g in enumerate(tg):
                gt_id=f"H600-{off+i:04d}"
                c=chosen.get(gt_id)
                for q,pred in ((x[i],av),(y[i],bv)):
                    if q>=0:assert pred[q].category==g.category and iou(pred[q],g)>=.75
                if c:
                    assert x[i]<0 and int(c["gt_class"])==g.category
                    if y[i]>=0: cross.append(dict(pool=pool,route=k,gt_id=gt_id,top100_union_state=c["first_observed_unions_loss_or_survival"],
                        route_native_covers=int(k in c["full_cover_routes"].split(";")) if k!="YOLO_STOCK_E40" else "NA",
                        route_top100_covers=int(k in c["top100_cover_routes"].split(";")) if k!="YOLO_STOCK_E40" else "NA",
                        final_winner_score=bv[y[i]].confidence,final_winner_iou=iou(bv[y[i]],g)))
                    ct["native_universe_final_new"]+=int(y[i]>=0)
                    ct["native_universe_lost_all_top100_but_final_new"]+=int(y[i]>=0 and int(c["n_top100_cover_routes"])==0)
                if (x[i]>=0)==(y[i]>=0):continue
                if x[i]>=0:
                    ev="lost";other=av[x[i]];why,n,ng,same=classify(bv,g,bx,other)
                else:
                    ev="gained";other=bv[y[i]];why,n,ng,same=classify(av,g,ax,other)
                ct[(ev,why)]+=1;ct[ev]+=1
                detail.append(dict(pool=pool,route=k,gt_id=gt_id,gt_class=g.category,event=ev,
                   observable_at_final_s0=why,n_qualifying_in_absent_arm=n,other_gt_claimants_in_absent_arm=ng,
                   same_geometry_claimants=same,winning_score=other.confidence,winning_iou=iou(other,g),
                   all_native_universe=int(c is not None)))
            off+=len(tg)
        assert off==4028
        iv_expected=yr["official"][pool].get(k.removeprefix("YOLO_").lower(),{}).get("vs_A",{}) if k.startswith("YOLO_") else {}
        if iv_expected:assert ct["gained"]==iv_expected["gained"][5] and ct["lost"]==iv_expected["lost"][5]
        summ.append(dict(pool=pool,route=k,gt_gained=ct["gained"],gt_lost=ct["lost"],
           gained_A_no_s0_geometry=ct[("gained","no_qualifying_final_S0")],gained_A_match_competition=ct["gained"]-ct[("gained","no_qualifying_final_S0")],
           lost_new_no_s0_geometry=ct[("lost","no_qualifying_final_S0")],lost_new_match_competition=ct["lost"]-ct[("lost","no_qualifying_final_S0")],
           gained_in_native_315=ct["native_universe_final_new"],from_four_native_missed_by_top100_103=ct["native_universe_lost_all_top100_but_final_new"]))
write("observed-s0-unchanged-family-rules.csv",summ)
write("observed-s0-winner-events-iou75.csv",detail)
write("iou75-315-native-universe-true-novelty-overlay.csv",cross)
print(json.dumps(summ,ensure_ascii=False))
