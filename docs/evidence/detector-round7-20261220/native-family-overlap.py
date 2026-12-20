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
        b[z["stem"]]=[[u[0],*u[4:9]] for u in z["arms"]["native_S4"]["project_native"]]
arms["DLA_NATIVE_S4"]=b;ev["DLA_NATIVE_S4"]=(str(f),sha(f))
base={}; A=X/"astra-fusion-round3-a-20261219a-r1"
for pool,h in (("P13E2","bef9ea7f82af5c50ad1a2e30e10ed0b1cd837a30c073805bf71b015291d994cd"),("P2E2","a471bfec85dddadcd447ff63d56962e891352be110ac2434679a4dca09be9d95")):
    with np.load(pin(A/(pool+"-paired.npz"),h),allow_pickle=False) as a:
        stems=a["stems"].tolist()
        assert len(stems)==len(set(stems))==600
        base[pool]=a["winners"]>=0
        assert base[pool].shape==(4028,10)
        assert all(set(z)==set(stems) for z in arms.values())
truth=gz(pin(Path("runs/val/mmd-r9b/joint-v1/truth.json.gz"),"3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d"))["truth"]
assert set(truth)==set(stems) and sum(map(len,truth.values()))==4028
def xy(a):
    x=np.asarray(a,dtype="d").reshape(-1,6)
    return x[:,0],np.c_[x[:,1:3]-x[:,3:5]/2,x[:,1:3]+x[:,3:5]/2]
def maxi(t,b):
    n,p=xy(t); m,q=xy(b)
    if not len(m):return np.zeros(len(n))
    x=np.maximum(0,np.minimum(p[:,None,2:],q[None,:,2:])-np.maximum(p[:,None,:2],q[None,:,:2])).prod(-1)
    u=(p[:,2:]-p[:,:2]).prod(1)[:,None]+(q[:,2:]-q[:,:2]).prod(1)[None,:]-x
    return np.where(n[:,None]==m[None,:],np.divide(x,u,out=np.zeros_like(x),where=u>0),0).max(1)
th=np.arange(50,100,5,dtype="d")/100
print("pins and candidate seals verified; no new evaluation mAP",file=sys.stderr)
w=csv.writer(sys.stdout, lineterminator="\n")
w.writerow(["candidate_export_scope","baseline_winners_removed","iou","comparison","route","other_route","baseline_missed_gt","covered_base_miss_gt","exclusive_among_four_gt","pair_shared_gt","pair_union_gt"])
for cap in (100,None):
    m={}
    for k,v in arms.items():
        y=[]
        for z in stems:
            us=v[z]
            assert all(len(q)==6 and int(q[0])==q[0] and 0<=int(q[0])<12 and q[3]>0 and q[4]>0 for q in us)
            b=[q for q in us if q[5]>=.001]
            if cap is not None:b=sorted(b,key=lambda q:-q[5])[:cap]
            y.extend(maxi(truth[z],b).tolist())
        m[k]=np.asarray(y)[:,None]>=th
        print(cap,k,int(m[k][:,0].sum()),file=sys.stderr)
    for k,covered in (*base.items(),("BOTH_A_MISSED",base["P13E2"]|base["P2E2"])):
        n={arm:x&~covered for arm,x in m.items()}
        for i,t in enumerate(th):
            b=int((~covered[:,i]).sum())
            for source,x in n.items():
                others=np.stack([r[:,i] for key,r in n.items() if key!=source]).any(0)
                w.writerow([cap or "all",k,f"{t:.2f}","family",source,"",b,int(x[:,i].sum()),int((x[:,i]&~others).sum()),"",""])
            for (source,x),(other,y) in itertools.combinations(n.items(),2):
                w.writerow([cap or "all",k,f"{t:.2f}","pair",source,other,b,"","",int((x[:,i]&y[:,i]).sum()),int((x[:,i]|y[:,i]).sum())])
            w.writerow([cap or "all",k,f"{t:.2f}","union_of_four","","",b,int(np.stack([x[:,i] for x in n.values()]).any(0).sum()),"","",""])
print(json.dumps(ev,sort_keys=True),file=sys.stderr)
