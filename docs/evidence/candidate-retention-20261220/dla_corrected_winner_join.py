"""Match corrected DLA official S0 winner IDs to exact A and corrected native cover. Read-only; no new scoring."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np

if len(sys.argv)!=4:raise SystemExit("usage: SCRIPT independent_receipt_SHA corrected_native_csv new_summary_csv")
receipt,native_csv,out=sys.argv[1:]
X=Path("runs/research")
A=X/"astra-fusion-round3-a-20261219a-r1"
D=X/"astra-r7-hqa-dla-cpu-20261220a/dla-corrected-dual"
PIN={
"P13E2":"bef9ea7f82af5c50ad1a2e30e10ed0b1cd837a30c073805bf71b015291d994cd",
"P2E2":"a471bfec85dddadcd447ff63d56962e891352be110ac2434679a4dca09be9d95"}
def read(p,h):
 b=p.read_bytes()
 assert hashlib.sha256(b).hexdigest()==h,p
 return b
def led(p,h):
 read(p,h)
 with np.load(p,allow_pickle=False) as q:
    n=q["stems"].tolist();w=q["winners"]
    assert len(n)==len(set(n))==600 and w.shape==(4028,10)
    return n,w>=0,np.asarray(q["ap"])
d=json.loads(read(D/"complete.json",receipt))
assert d["outcome"]=="DLA_CORRECT_COL3_EXACT_A_X2_S0_E05" and d["gpu"]==False and d["Test1000"]==False and d["production"]==False
ps=json.loads(read(D/"predictions-before-labels.json",d["predictions_seal"]))
assert ps["h600_labels_read"] is False
with open(native_csv,newline="") as f:rr=list(csv.DictReader(f))
assert len(rr)==315
native=np.zeros(4028,bool);lost=np.zeros(4028,bool)
for r in rr:
 i=int(r["gt_id"].split("-")[-1]);native[i]=True;lost[i]=(r["n_top100_cover_routes"]=="0")
assert int(native.sum())==315 and int(lost.sum())==103
with open(out,"x",newline="") as f:
 w=csv.writer(f,lineterminator="\n")
 w.writerow(['pool','arm','mAP_pct','delta_vs_A_pp','iou075_gained','iou075_lost','iou075_gained_in_native_315','iou075_gained_in_native_top100_absent_103','receipt_sha256'])
 for pool,ah in PIN.items():
    az,am,ap=led(A/f"{pool}-paired.npz",ah)
    for arm in ("native_S4","LP8"):
      z=d["results"][pool][arm]
      p,pm,pp=led(D/f"{pool}-{arm}-paired.npz",z["paired_asset_sha256"])
      assert az==p and am.shape==pm.shape
      n=pm[:,5]&~am[:,5]; u=am[:,5]&~pm[:,5]
      w.writerow([pool,arm,format(pp[0,0],".12f"),format(pp[0,0]-ap[0,0],".12f"),int(n.sum()),int(u.sum()),int((n&native).sum()),int((n&lost).sum()),receipt])
