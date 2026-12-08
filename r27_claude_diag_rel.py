import os, sys, json
os.environ["OMP_NUM_THREADS"]="4"
os.chdir("C:/Users/96451/projects/mmd"); sys.path.insert(0,".")
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from r26_a import strict_permutation
T=dict(np.load("runs/research/mmd-r27-claude/table.npz",allow_pickle=True))
m=(T["y_iou"]>=.5)&(T["has_deim"]>0)&np.isfinite(T["deim_err"])&np.isfinite(T["anc_err"])
ix=np.where(m)[0]; print("matched deim rows",len(ix))
G=["logit","n_mem","spread_mean","spread_max","mean_mem_iou","logw","aspect","band","cat","deim_score","deim_geo_mean","deim_geo_max","deim_lqe","deim_wfrac","anc_err_dummy"]
G=[g for g in G if g in T]
D=["std_mean","std_max","w80_mean","ent_mean","conc_mean","maxp_mean","logstd_px"]
rel=T["deim_err"][ix]-T["anc_err"][ix]            # px; negative = DEIM member better than anchor
better=(rel<0).astype(int)
scenes=T["scene"][ix].astype(str)
folds=list(GroupKFold(5).split(ix,groups=scenes))
rs=[dict(category=int(T["cat"][i]),band=int(T["band"][i]),scene=str(T["scene"][i])) for i in ix]
rng=np.random.default_rng(20261201); perm=np.arange(len(ix)); fallback=0
lw=T["logw"][ix]
for i,r in enumerate(rs):
    pool=[j for j,q in enumerate(rs) if q["category"]==r["category"] and q["scene"]!=r["scene"]]
    if not pool: fallback+=1; continue
    near=sorted(pool,key=lambda j:abs(lw[j]-lw[i]))[:20]   # same class, other scene, 20 nearest sizes, sampled with replacement
    perm[i]=int(rng.choice(near))
print("shuffle fallback rows (class-level, size relaxed):",fallback)
def X(cols,shuf=False):
    out=[]
    for c in cols:
        v=T[c][ix].astype(float)
        out.append(v[perm] if shuf and c in D else v)
    return np.column_stack(out)
def oofc(Xm):
    p=np.zeros(len(ix))
    for tr,te in folds:
        c=HistGradientBoostingClassifier(max_iter=150,learning_rate=.05,max_depth=3,min_samples_leaf=40,l2_regularization=1.,random_state=0).fit(Xm[tr],better[tr]); p[te]=c.predict_proba(Xm[te])[:,1]
    return p
def oofr(Xm,y):
    p=np.zeros(len(ix))
    for tr,te in folds:
        c=HistGradientBoostingRegressor(max_iter=150,learning_rate=.05,max_depth=3,min_samples_leaf=40,l2_regularization=1.,random_state=0).fit(Xm[tr],y[tr]); p[te]=c.predict(Xm[te])
    return p
res={}
res["base_rate_deim_better"]=float(better.mean())
res["mean_rel_px"]=float(rel.mean()); res["median_rel_px"]=float(np.median(rel))
res["anc_err_mean"]=float(T["anc_err"][ix].mean()); res["deim_err_mean"]=float(T["deim_err"][ix].mean())
# raw univariate
for c in D: res[f"auc_{c}"]=float(roc_auc_score(better,-T[c][ix]))
res["corr_logstd_anc_err"]=float(np.corrcoef(T["logstd_px"][ix],np.log(T["anc_err"][ix]+.5))[0,1])
res["corr_logstd_deim_err"]=float(np.corrcoef(T["logstd_px"][ix],np.log(T["deim_err"][ix]+.5))[0,1])
for name,Xm in (("G",X(G)),("G+D",X(G+D)),("G+Dshuf",X(G+D,True))):
    p=oofc(Xm); r=oofr(Xm,rel)
    res[f"{name}_auc_better"]=float(roc_auc_score(better,p))
    res[f"{name}_r2_rel"]=float(1-((rel-r)**2).sum()/((rel-rel.mean())**2).sum())
    # decision value: mean px gain if we use DEIM only when pred rel<thr (error reduction of picking DEIM over anchor)
    gain=[float(-rel[r<t].sum()/len(ix)) if (r<t).any() else 0. for t in (-2,-1,-.5,0)]
    res[f"{name}_pickgain_px_per_row@-2,-1,-.5,0"]=gain; res[f"{name}_pick_n"]=[int((r<t).sum()) for t in (-2,-1,-.5,0)]
res["oracle_pick_gain_px_per_row"]=float(-rel[rel<0].sum()/len(ix))
json.dump(res,open("runs/research/mmd-r27-claude/diag_rel.json","w"),indent=1)
print(json.dumps(res,indent=1))
