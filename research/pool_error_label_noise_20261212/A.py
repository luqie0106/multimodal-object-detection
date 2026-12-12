"""A: frozen P2E2/P13E2 AP diagnosis. Run with A.py <repo> <dir-with-pool-gz>.
Requires only Python stdlib and three read-only git-show metadata + exact e05.
No model imports, no images, no mutable production files.
"""
import gzip, hashlib, json, os, resource, subprocess, sys, time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from types import ModuleType

START = time.monotonic()
REV = "72e91ff3d1758b283a27996c1879f87f25768cfe"
ROOT, OUT = map(Path, sys.argv[1:3])
def show(path):
    return subprocess.check_output(["git", "-C", str(ROOT), "show", REV+":"+path])

ev = ModuleType("exact_e05")
sys.modules[ev.__name__] = ev
src = show("e05_competition_eval.py")
exec(compile(src, "e05_competition_eval.py", "exec"), ev.__dict__)
SHA = {"e05_competition_eval.py":hashlib.sha256(src).hexdigest()}
def check(rec, path=None):
    path = path or ROOT / rec["path"]
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    if h != rec["sha256"]: raise ValueError(f"SHA mismatch {path}")
    SHA[rec["path"]] = h
    return path
def read(path):
    with (gzip.open if str(path).endswith(".gz") else open)(path,"rt") as f: return json.load(f)
def unpack(bank):
    if set(bank)!=set(stems): raise ValueError("wrong H600 keys")
    return {s:[ev.Box(int(r[0]),tuple(r[1:5]),r[5]) for r in bank[s]] for s in stems}
spec = json.loads(show("mmd_r38_r39_v16.json"))
stems = [x.stem for x in ev.validation_images(check(spec["manifest"]),ROOT/"datasets"/"Train2000")]
gt = unpack(read(check(spec["truth"]))["truth"])
dims = read(check(spec["dimensions"]))
folds = read(check(spec["folds"]))["folds"]
scene = {r["stem"]:r["scene"] for fold in folds for r in fold}
novel = set(read(check(json.loads(show("docs/MMD_R14_assets.json"))["h600"]["scene_slices"]))["novel"])
receipt = json.loads(show("docs/evidence/ecdet_fusion_20261210/results.json"))
CL = ev.CLASSES
T = ev.IOU_THRESHOLDS
N = Counter(b.category for boxes in gt.values() for b in boxes)
if sum(N.values())!=4028 or len(novel)!=145 or set(scene)!=set(stems) or not novel<=set(stems):
    raise ValueError("unexpected GT or scenes")
def size(s,b):
    w,h=dims[s]; area=b.xywh[2]*b.xywh[3]*w*h
    return "small" if area<32**2 else "medium" if area<96**2 else "large"
def groups(s,b):
    return (size(s,b), "novel" if s in novel else "shared")
def summary(arr):
    return [round(mean(arr),7)] + [round(arr[i],7) for i in [0,5,8,9]]
def compact(vals):
    return {"all":summary([mean(x) for x in zip(*vals)]),
            "class":{n:summary(v) for n,v in zip(CL,vals)}}
def read_ap(metrics):
    return [[metrics["per_class"][n]["by_iou"][f"{t:.2f}"] for t in T] for n in CL]
def delta(matrix,base):
    return compact([[100*(v-b) for v,b in zip(x,y)] for x,y in zip(matrix,base)])
def maxdiff(a,b):
    return max(abs(u-v)*100 for row1,row2 in zip(a,b) for u,v in zip(row1,row2))
def box_like(gtbox,conf):
    # Ground-truth coordinates may exceed 1 by up to 1%; give scorer only valid predictions.
    b=ev.Box(gtbox.category,tuple(min(1.,x) for x in gtbox.xywh),conf)
    if not ev.valid_box(b): raise ValueError("invalid constructed row")
    return b

def pool(name,identity):
    meta=receipt[identity]
    pred=unpack(read(check({"sha256":meta["prediction_sha256"],"path":name+".json.gz"},OUT/(name+".json.gz"))))
    pred={s:ev.top_predictions(pred[s]) for s in stems}
    baseline=read_ap(ev.score_competition(gt,pred))
    err=maxdiff(baseline,read_ap(meta["metrics"]))
    if err>1e-9: raise ValueError(f"baseline mismatch {name} {err}pp")
    print(name,"baseline ok",err,flush=True)
    ranked=[[] for _ in CL]; bank={}; best={}; any_best={}; opp_best={}
    for s,px in pred.items():
        bank[s]=[]; best[s]=[0.]*len(gt[s]); any_best[s]=best[s].copy(); opp_best[s]=best[s].copy()
        for j,b in enumerate(px):
            cand=[]; oq=0.; oi=-1
            for k,g in enumerate(gt[s]):
                q=ev.iou(b.xyxy,g.xyxy)
                any_best[s][k]=max(any_best[s][k],q)
                if g.category==b.category:
                    best[s][k]=max(best[s][k],q)
                    if q>=.1: cand.append((k,q))
                else:
                    opp_best[s][k]=max(opp_best[s][k],q)
                    if q>oq: oq,oi=q,k
            cand.sort(key=lambda r:-r[1])
            gi,sq=cand[0] if cand else (-1,0.)
            # For q below .1 preserve actual same-class IoU for rank-only Oracle.
            if not cand: sq=max((ev.iou(b.xyxy,g.xyxy) for g in gt[s] if g.category==b.category),default=0.)
            row=(s,j,cand,sq,oq,oi,groups(s,b))
            bank[s].append(row)
            ranked[b.category].append(row)
    for rows in ranked: rows.sort(key=lambda row:-pred[row[0]][row[1]].confidence)
    out={"baseline_pct":compact([[100*x for x in v] for v in baseline]),"max_receipt_error_pp":err,
         "sha256":meta["prediction_sha256"],"counts":{},"rank_delta_pp":{},"fixed_delta_pp":{}}
    ggroups=Counter(gp for s in stems for b in gt[s] for gp in groups(s,b))
    out["gt_groups"]=ggroups
    oracles=["background","strict_cls","semantic","duplicate","classification","localization","joint"]
    slices=list(ggroups)
    byname={k:[[] for _ in CL] for k in oracles}
    subgroup={k:{g:[] for g in slices} for k in oracles}
    first_fp={s:set() for s in stems}
    miss50={s:[k for k,v in enumerate(best[s]) if v<.5] for s in stems}
    out["uncovered50"]=dict(Counter(
        "no_overlap_10" if any_best[s][k]<.1 else "other_class50" if opp_best[s][k]>=.5
        else "same_10_50" if best[s][k]>=.1 else "other_10_50"
        for s in stems for k in miss50[s]))
    for ti,t in enumerate(T):
        allcounts=Counter(); lead=Counter(); gtmiss=Counter(); byclass={}; miss_scene=Counter()
        agg={k:{g:[] for g in slices} for k in oracles}
        used=set()
        for c,rows in enumerate(ranked):
            flags=[]; keys=[]; targets=[]; errc=Counter()
            for s,j,cand,sq,oq,oi,grp in rows:
                k=next((k for k,q in cand if q>=t and (s,k) not in used),None)
                if k is not None:
                    used.add((s,k)); kind="TP"
                elif sq>=t: kind="duplicate"
                elif oq>=t: kind="classification"
                elif sq>=.1: kind="localization"
                elif oq>=.1: kind="joint"
                else: kind="background"
                if ti==0 and kind!="TP": first_fp[s].add(j)
                flags.append(kind=="TP"); keys.append(kind)
                strict=sq<.1 and oq>=.5
                targets.append((kind,strict,grp))
                errc[kind]+=1
                if strict: errc["strict_cls_subset"]+=1
                if kind=="classification" and sq>=.1: errc["class_with_partial_same"]+=1
            baseap=ev.ap101(flags,N[c])
            if abs(baseap-baseline[c][ti])*100>1e-9: raise ValueError(("greedy mismatch",c,t))
            end=max((i+1 for i,x in enumerate(flags) if x),default=0)
            lead.update(keys[:end]); allcounts.update(errc); byclass[CL[c]]=errc
            for key in oracles:
                # All selected rows are baseline FP; demotion cannot unmatch earlier
                # TP or turn this FP into TP. Tail has no effect on strict AP101.
                if key=="strict_cls": sel=[x[1] for x in targets[:end]]
                elif key=="semantic": sel=[x[1] or x[0]=="background" for x in targets[:end]]
                else: sel=[x==key for x in keys[:end]]
                val=ev.ap101((flags[i] for i,m in enumerate(sel) if not m),N[c]) if any(sel) else baseap
                byname[key][c].append(val)
                for g in slices:
                    val=ev.ap101((flags[i] for i,m in enumerate(sel) if not m or g not in targets[i][2]),N[c]) if any(sel) else baseap
                    agg[key][g].append(100*(val-baseap))
        for s in stems:
            for k,b in enumerate(gt[s]):
                if (s,k) in used: continue
                gtmiss.update(groups(s,b)); miss_scene[scene[s]]+=1
                byclass[CL[b.category]]["FN"]+=1
        uncovered=sum(q<t for qs in best.values() for q in qs)
        out["counts"][f"{t:.2f}"]={"rows":allcounts,"through_last_tp":lead,
           "by_class":byclass,"gt_missing_1to1":sum(N.values())-len(used),"gt_uncovered":uncovered,
           "gt_missing_groups":gtmiss,"top_miss_scene":miss_scene.most_common(5)}
        for key in oracles:
            for g in slices: subgroup[key][g].append(mean(agg[key][g]))
    for key in oracles:
        out["rank_delta_pp"][key]=delta(byname[key],baseline)
        out["rank_delta_pp"][key]["group_only"]={g:summary(v) for g,v in subgroup[key].items()}

    def rescore(mode,group=None):
        proposed={}; events=Counter()
        for s,px in pred.items():
            dest=px.copy()
            if mode.startswith("miss"):
                missing=[k for k in miss50[s] if (mode!="miss_empty" or any_best[s][k]<.1)
                         and (group is None or group in groups(s,gt[s][k]))]
                replace=sorted(first_fp[s],reverse=True)
                # Replace lowest-confidence background first, then other baseline .50 FPs.
                replace.sort(key=lambda j:max(bank[s][j][3:5])>=.1)
                for k in missing:
                    b=box_like(gt[s][k],1.)
                    if len(dest)<100: dest.append(b); events["added_free"]+=1
                    elif replace:
                        j=replace.pop(0); dest[j]=b; events["replaced"]+=1
                        if max(bank[s][j][3:5])>=.1: events["not_background"]+=1
                    else: events["skipped_capacity"]+=1
            else:
                for _,j,cand,sq,oq,oi,grp in bank[s]:
                    if group is not None and group not in grp: continue
                    b=px[j]
                    if mode=="coord50" and sq>=.5:
                        dest[j]=box_like(gt[s][cand[0][0]],b.confidence)
                    elif mode=="rank_iou": dest[j]=ev.Box(b.category,b.xywh,.01+.98*sq)
                    elif mode=="relabel_strict" and sq<.1 and oq>=.5:
                        dest[j]=ev.Box(gt[s][oi].category,b.xywh,b.confidence)
                    elif mode=="semantic_check" and (max(sq,oq)<.1 or sq<.1 and oq>=.5):
                        dest[j]=ev.Box(b.category,b.xywh,0.)
                    else: continue
                    events["selected"]+=1
            proposed[s]=dest
        result=read_ap(ev.score_competition(gt,proposed))
        return result,events
    for mode in ("semantic_check","rank_iou","relabel_strict","coord50","miss_empty","miss50"):
        m,counts=rescore(mode)
        if mode=="semantic_check":
            out["semantic_replay_max_error_pp"]=maxdiff(m,byname["semantic"])
            if out["semantic_replay_max_error_pp"]>1e-9: raise ValueError("semantic replay mismatch")
            continue
        d=delta(m,baseline); d["events"]=counts
        if mode in ("coord50","miss50"):
            d["group_only"]={g:delta(rescore(mode,g)[0],baseline)["all"] for g in slices}
        out["fixed_delta_pp"][mode]=d
    print(name,"done",time.monotonic()-START,flush=True)
    return out

report={"main":REV,"kiro":"0260e21","classes_gt":{n:N[i] for i,n in enumerate(CL)},
 "columns":["mAP50-95","AP50","AP75","AP90","AP95"],
 "groups":"one slice only, unconditional overall AP delta; predicted native area sqrt <32, <96, >=96, except miss uses GT; shared/novel via R14",
 "predicates":"TP, duplicate, other>=t, same>=.1, other>=.1, background. strict_cls=same<.1 AND other>=.5; semantic=background OR strict_cls. FP tail per threshold; only strict_cls/background/semantic have threshold-invariant masks.",
 "fixed":"rank_iou=.01+.98*max same IoU; relabel_strict retains score; coord50 copies closest same GT >=.5 keeping score/class; miss50 adds same-uncovered @.5 GT, miss_empty subset all IoU<.1. Both score 1 w/lowest background then .50FP slot replacement; optimistic nonadditive.",
 "sources":SHA,"results":{}}
for p,i in (("P2E2",22),("P13E2",44)):
    report["results"][p]=pool(p,f"V38-dual{i}-control-ECDet2")
report["wall_s"]=time.monotonic()-START
u=resource.getrusage(resource.RUSAGE_SELF)
report.update(cpu_s=u.ru_utime+u.ru_stime,peak_bytes=u.ru_maxrss*(1 if sys.platform=="darwin" else 1024),nice=os.getpriority(os.PRIO_PROCESS,0))
with (OUT/"A.json").open("x") as f: json.dump(report,f,indent=1)

