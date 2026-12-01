"""Fixed-prediction scene-paired statistics and focused R26 movement diagnostic."""
import os
os.environ.setdefault("OMP_NUM_THREADS","4")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
from r24_data import read,save,unpack,sha
from r9_cpu.util import iou_matrix
from r4b_evaluate import rank_diagnostics, scene_resamples
from r9_validate_cpu import weighted_metrics

ROOT=Path("runs/research/mmd-r27-codex")
PUBLIC=Path("runs/val/mmd-r26-local")
KEYS=("mAP50-95","AP50","AP75","AP90","AP95")


def coverage(truth,pred):
    thresholds=(.5,.75,.9,.95);counts=np.zeros(4,int)
    for stem,gt in truth.items():
        for c in range(12):
            gx=np.array([b.xyxy for b in gt if b.category==c]).reshape(-1,4)
            px=np.array([b.xyxy for b in pred[stem] if b.category==c]).reshape(-1,4)
            if len(gx):
                best=iou_matrix(px,gx).max(axis=0,initial=0.)
                counts += [int((best>=t).sum()) for t in thresholds]
    return dict(zip(map(str,thresholds),counts.tolist()))


def r26_movement():
    """No repeated oracle/correlation study: evaluate actual deployed move vs anchor-bound GT."""
    output=ROOT/"r26_movement.json"
    if output.exists():return
    base=unpack(read(PUBLIC/"data/baseline.json.gz"));gt=unpack(read(PUBLIC/"data/truth.json.gz"))
    after=unpack(read("runs/val/mmd-r26/A/cases/Distribution/predictions.json.gz"))
    wi=read(PUBLIC/"A/associations/index.json")["W_index"]
    rows=[]
    for stem in base:
        assoc=read(PUBLIC/"A/associations"/(stem+".json.gz"))["rows"]
        for old,new,r in zip(base[stem],after[stem],assoc):
            targets=np.array([b.xyxy for b in gt[stem] if b.category==old.category]).reshape(-1,4)
            if not len(targets):continue
            a=np.array(old.xyxy);q=iou_matrix(a[None],targets)[0];k=int(q.argmax());before=float(q[k])
            if before<.5:continue
            target=targets[k];b=np.array(new.xyxy);wh=np.tile(a[2:]-a[:2],2)
            demand=(target-a)/wh;move=(b-a)/wh
            m=np.asarray(r["members"]);W=m[m[:,3]==wi]
            if not len(W):continue
            quality=iou_matrix(W[:,4:8],target[None])[:,0]
            delta=float(iou_matrix(b[None],target[None])[0,0]-before)
            active=np.abs(move)>1e-8
            direction=float((move*demand).sum())
            rows.append([before,delta,float(np.abs(move).mean()),float(np.abs(demand).mean()),
                         int((move[active]*demand[active]>0).sum()),int(active.sum()),direction,
                         float(quality.max()-before),float(quality.mean()-before)])
    x=np.asarray(rows)
    summary={}
    for name,mask in dict(all=np.ones(len(x),bool),high90=x[:,0]>=.9,mid50_90=x[:,0]<.9).items():
        z=x[mask]
        summary[name]=dict(rows=len(z),changed=int((z[:,5]>0).sum()),improved=int((z[:,1]>1e-6).sum()),
            degraded=int((z[:,1]<-1e-6).sum()),net_iou=float(z[:,1].sum()),
            mean_absolute_move=float(z[:,2].mean()),mean_absolute_demand=float(z[:,3].mean()),
            moved_edge_direction_accuracy=float(z[:,4].sum()/max(z[:,5].sum(),1)),
            positive_dot_product=int((z[:,6]>0).sum()),negative_dot_product=int((z[:,6]<0).sum()),
            member_best_better_fraction=float((z[:,7]>.001).mean()),member_mean_better_fraction=float((z[:,8]>.001).mean()))
    save(output,dict(summary=summary,scope="Only original Identity same-class IoU>=.5 and W-bearing rows; repeated detections not independent GT; actual R26 Distribution move only, no full Oracle or correlation refit.",
        note="Direction and quality comparisons describe realized moves; they do not isolate causal responsibility or imply achievable AP gain.",exit_code=0))


def main():
    started=time.monotonic();r26_movement()
    man=read(PUBLIC/"data/manifest.json");truth=unpack(read(PUBLIC/"data/truth.json.gz"))
    base=unpack(read(PUBLIC/"data/baseline.json.gz"));stems=list(base)
    groups=defaultdict(list)
    for i,s in enumerate(stems):groups[man["scenes"][s]].append(i)
    scene_names=sorted(groups);group_list=[groups[s] for s in scene_names]
    samples=scene_resamples(group_list,len(stems),300)
    identity=np.ones(len(stems),int)
    largest=sorted(scene_names,key=lambda s:(-len(groups[s]),s))[:8]
    omissions=[]
    for s in largest:
        w=identity.copy();w[groups[s]]=0;omissions.append(w)
    foldmap=read(ROOT/"data_identity.json")["fold_by_stem"]
    folded=[np.array([int(foldmap[s]==f) for s in stems]) for f in range(5)]
    draws=[identity,*samples,*omissions,*folded]
    output=ROOT/"statistics.json"
    report=read(output) if output.exists() else dict(cases={},comparisons={})
    table={}
    # Enumerate only this agent's explicitly isolated case directory.
    for case in sorted((ROOT/"cases").iterdir()):
        if not (case/"result.json").exists():continue
        name=case.name
        if (case/"bootstrap.npz").exists():
            table[name]=np.load(case/"bootstrap.npz")["metrics"]
            if "independent_gt_coverage" not in report["cases"].get(name,{}):
                report["cases"].setdefault(name,{})["independent_gt_coverage"]=coverage(truth,unpack(read(case/"predictions.json.gz")))
            continue
        pred=unpack(read(case/"predictions.json.gz"));rank,counts,sizes=rank_diagnostics(truth,pred,man["dims"])
        values=weighted_metrics(rank,counts,draws)
        sc=read(case/"result.json")["metrics"]
        assert max(abs(values[0,j]-sc[k]) for j,k in enumerate(KEYS))<1e-12
        table[name]=values
        np.savez_compressed(case/"bootstrap.npz",metrics=values)
        report["cases"][name]=dict(size_diagnostic_AP=sizes,independent_gt_coverage=coverage(truth,pred),
            note="Area-restricted existing scorer diagnostic, not a newly claimed standard COCO metric")
        print("statistics",name,flush=True)
        save(output,report)
    for name,values in table.items():
        if name=="Identity":continue
        arch,mode=name.split("-")
        controls=["Identity"]+([arch+"-G",arch+"-S"] if mode=="N" else [])
        for control in controls:
            if control not in table:continue
            diff=100*(values-table[control]);b=diff[1:301]
            report["comparisons"][name+"_vs_"+control]=dict(point_pp=dict(zip(KEYS,diff[0].tolist())),
                ci95_pp=dict(zip(KEYS,np.quantile(b,[.025,.975],axis=0).T.tolist())),
                scene_fold_pp=diff[-5:,0].tolist(),omit_largest_scenes_pp=dict(zip(largest,diff[301:309,0].tolist())))
    report.update(bootstrap=dict(repetitions=300,seed=20261124,scenes=len(groups),metrics=list(KEYS)),
        uncertainty="Fixed-prediction conditional interval, no model refit or architecture-selection correction. Research scene OOF only; historical Best87/H600/fusion selection and 232 shared parent scenes persist.",
        seconds=time.monotonic()-started,exit_code=0)
    save(output,report)
    files=["r27_codex_research.py","r27_codex_export.py","r27_codex_statistics.py","r24_data.py","e05_competition_eval.py","r9_cpu/util.py","r4b_evaluate.py","r9_validate_cpu.py","mmd_r20_v10.json"]
    save(ROOT/"sources.json",{p:sha(p) for p in files})


if __name__=="__main__":main()
