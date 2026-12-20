"""Join sealed Guided-C2 ingress existence to exact official winners. Not source lineage or causal attribution."""
import csv,gzip,hashlib,json,sys
from pathlib import Path
import numpy as np
X=Path("runs/research")
G=X/"astra-r7-guided-c2-paired-20261220a-temp-off-r2/candidate-export"
E=X/"astra-r7-guided-c2-cpu-score-20261220a"
O=X/"astra-fusion-round3-a-20261219a-r1"
def pin(p,h):
    assert p.is_file() and not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==h,p
    return p
def read(p):return json.loads(p.read_text())
g=read(pin(G/"complete.json","bbb3684dcb6d4e069c5a7ea4928e5b167baffeabfa44191a39e4135e8c861c7a"))
e=read(pin(E/"complete.json","f7f81f8c4347ff146ce76b921b6ae8a7ff23ee55ab817ca615f5c8cd38bb929c"))
assert e["outcome"]=="COMPLETE_GUIDED_C2_H600_CPU_SCORE" and e["append_weight"]==2 and not e["test1000"]
arms={}
for n in g["chunks"]:
    q=read(pin(G/n["receipt"],n["sha256"]))
    with gzip.open(pin(G/q["bank"],q["sha256"]),"rt") as fp:
        for row in map(json.loads,fp):
            assert row["stem"] not in arms
            arms[row["stem"]]=row["arms"]
assert len(arms)==600
led={}
for n,h in e["paired_assets"].items():
    with np.load(pin(E/n,h),allow_pickle=False) as z:
        stems=z["stems"].tolist()
        assert set(stems)==set(arms) and len(stems)==600 and z["winners"].shape==(4028,10)
        led[n]=stems,z["winners"]>=0
for p,h in {"P13E2":"bef9ea7f82af5c50ad1a2e30e10ed0b1cd837a30c073805bf71b015291d994cd","P2E2":"a471bfec85dddadcd447ff63d56962e891352be110ac2434679a4dca09be9d95"}.items():
    with np.load(pin(O/f"{p}-paired.npz",h),allow_pickle=False) as z:
        assert z["stems"].tolist()==stems and np.array_equal(z["winners"]>=0,led[p+"-A.npz"][1])
truth_path=pin(Path("runs/val/mmd-r9b/joint-v1/truth.json.gz"),"3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d")
with gzip.open(truth_path,"rt") as fp:gt=json.load(fp)["truth"]
assert set(gt)==set(arms) and sum(map(len,gt.values()))==4028
def xy(a):
    z=np.asarray(a,dtype=float).reshape(-1,6)
    return z[:,0],np.c_[z[:,1:3]-z[:,3:5]/2,z[:,1:3]+z[:,3:5]/2]
def v(t,r):
    c,a=xy(t);d,b=xy(r)
    if not len(d):return np.zeros(len(c))
    i=np.maximum(0.,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(-1)
    u=(a[:,2:]-a[:,:2]).prod(-1)[:,None]+(b[:,2:]-b[:,:2]).prod(-1)[None,:]-i
    return np.where(c[:,None]==d[None,:],np.divide(i,u,out=np.zeros_like(i),where=u>0),0.).max(1)
t=np.arange(50,100,5)/100
marks={(arm,s):np.concatenate([v(gt[k],[r["row"] for r in arms[k][arm][s]]) for k in stems])[:,None]>=t
       for arm in ("generic","hard") for s in ("raw","native")}
w=csv.writer(sys.stdout, lineterminator="\n")
w.writerow(["pool","arm","iou","A_missed_gt","native_geometry_covers_A_miss","native_exclusive_over_other_arm_on_A_misses","official_new_gt","official_lost_gt","official_new_which_also_had_arm_native_geometry","official_new_which_also_had_only_this_arm_native_geometry","raw_covers_A_miss","raw_covered_but_outside_native"])
for pn in ("P13E2","P2E2"):
    old=led[pn+"-A.npz"][1]
    for arm,other in (("generic","hard"),("hard","generic")):
        new=led[pn+"-"+arm+".npz"][1]
        n=marks[arm,"native"] & ~old
        raw=marks[arm,"raw"] & ~old
        x=n&~marks[other,"native"]
        m=new&~old
        for j,iou in enumerate(t):
            w.writerow([pn,arm,f"{iou:.2f}",int((~old[:,j]).sum()),int(n[:,j].sum()),int(x[:,j].sum()),int(m[:,j].sum()),int((old[:,j]&~new[:,j]).sum()),int((m[:,j]&n[:,j]).sum()),int((m[:,j]&x[:,j]).sum()),int(raw[:,j].sum()),int((raw[:,j]&~n[:,j]).sum())])
