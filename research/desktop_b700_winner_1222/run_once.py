"""Run the exact unchanged Desktop Group-5 script once and analyze frozen UAV outputs."""
import collections,hashlib,json,os,runpy,sys
from pathlib import Path
p=Path(__file__).with_name("MMD_B700.py")
patch=p.read_bytes()
assert hashlib.sha256(patch).hexdigest()=="4c77b9a3faa3c63bbaf6d46b12aa6cb2e3634df7fc439fe4b27b9e191943790a"
assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
root=Path(sys.argv[1]).resolve(strict=True);sys.argv=[str(p),str(root)]
r=runpy.run_path(str(p),run_name="__main__")
E=r["E"]; frozen=r["sealed"];gt=r["gt"];scene=r["scene"]
uav=E.CLASSES.index("uav")
by_scene=collections.Counter(scene[s] for s,v in gt.items() for b in v if b.category==uav)
assert sum(by_scene.values())==71 and len(by_scene)==6
ogt={s:[b for b in v if b.category==uav] for s,v in gt.items()}
op={a:{s:[b for b in ps if b.category==uav] for s,ps in arm.items()} for a,arm in frozen.items()}
def evaluate(ignore):
    g={s:v for s,v in ogt.items() if scene[s]!=ignore}
    return {a:100*E.score_competition(g,{s:v for s,v in ps.items() if scene[s]!=ignore})["per_class"]["uav"]["AP50-95"] for a,ps in op.items()}
def deltas(q):
    return {f"win10_vs_{o}_uav_AP_pp":q["win10"]-q[o] for o in ("base","geom10","permuted")}
full=evaluate(None)
rows=[]
for pos,i in enumerate(sorted(by_scene,key=str),1):
    z=evaluate(i)
    if i is None:raise AssertionError()
    rows.append(dict(omitted_scene_index=pos,omitted_uav_GT=by_scene[i],uav_AP_pct=z,**deltas(z)))
print(json.dumps(dict(kind="FROZEN_OOF_UAV_AP_SCENE_SENSITIVITY_NOT_GLOBAL_AP_NO_REFITS",
    full_uav_AP_pct=full,full_uav_GT=71,n_uav_scenes=6,full_deltas=deltas(full),omit_each_uav_scene=rows),allow_nan=False))
