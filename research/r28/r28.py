"""R28-K 2fe2f57: B700 only, K0 strictly precedes K1, no detector imports."""
import gc
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
SOURCE = Path.cwd() / "runs/research/r27-signed-residual-20261216d"
sys.path.insert(0, str(HERE / "lib"))
import r27 as P

P.HERE = HERE
R = P.R
emit, log = P.emit, P.logged
FROZEN = "2fe2f573056bfd304a60873944362aa6c991e1cc"
ARMS = ("W0", "T-only", "S-only", "ADD", "G-K", "PERM-K", "JOINT")
ACTION = ("T+", "T-", "S+", "S-")
STEPS = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]], dtype=np.float64)
ARCH = {
    "actions.npz": "0ad8aa01e60bc260be1ca83a16f1eb7c810a4677a4a5fbdbfda8478a19af42fd",
    "matches.npz": "bc6979b42c69f7e044145d9c766b29a46b52d91b5def6bb6fb35c8a28524c11e",
}


def gt_index(d):
    coords, classes, byimage = [], [], {}
    for stem in d.stems:
        byclass = defaultdict(list)
        for g in d.gt[stem]:
            byclass[g.category].append(len(coords))
            coords.append(g.xyxy)
            classes.append(g.category)
        byimage[stem] = {k: np.array(v, dtype=int) for k, v in byclass.items()}
    return np.asarray(coords), np.asarray(classes), byimage


def actions(b, s):
    candidate = np.broadcast_to(b[:, None, None, :], (len(b), 2, 4, 4)).copy()
    for axis in range(2):
        j, k = axis, axis + 2
        delta = s[:, None, axis] / 80
        candidate[:, axis, :, j] += delta * STEPS[:, 0]
        candidate[:, axis, :, k] += delta * STEPS[:, 1]
    legal = P.legal(candidate.reshape(-1, 4)).reshape(-1, 8).all(axis=1)
    return candidate, legal


def labels(d, ids, coords, b, gt, gtidx, base):
    """Single edited row, exact prefix availability; all other rows left at W0."""
    y = np.zeros((len(ids), 2, 4), dtype=np.int8)
    hits = np.zeros((len(ids), 10), dtype=bool)
    thresh = np.asarray(R.T)
    for j, i in enumerate(ids):
        ref = d.rows[i].ref
        gi = gtidx[d.stems[d.im[i]]].get(d.cls[i])
        if gi is None:
            continue
        used = base[gi]
        # Rank order (stable class ranking), not raw i, decides prior consumption.
        avail = (used < 0) | (d.rank[np.maximum(used, 0)] >= d.rank[i])
        truth = gt[gi]
        u0 = np.array([P.A.iou(tuple(b[i]), tuple(g)) for g in truth])
        base_hit = ((u0[:, None] >= thresh) & avail).any(axis=0)
        assert np.array_equal(base_hit, (used == i).any(axis=0))
        hits[j] = base_hit
        if not avail.any():
            continue
        for axis in (0, 1):
            for mode in range(4):
                new = P.C.box_at(ref, coords[j, axis, mode])
                u1 = np.array([P.A.iou(new.xyxy, tuple(g)) for g in truth])
                y[j, axis, mode] = int(((u1[:, None] >= thresh) & avail).any(axis=0).sum()) - int(base_hit.sum())
    return y, hits


def decompose(z):
    tp, tn, sp, sn = np.moveaxis(z.astype(np.int16), -1, 0)
    mode0 = tp + tn - sp - sn
    u = np.stack(((tp + tn + sp + sn) / 40., (tp - tn) / 20., (sp - sn) / 20., mode0 / 40.), axis=-1)
    exact = np.stack((u[...,0]+u[...,3]+u[...,1],u[...,0]+u[...,3]-u[...,1],
                      u[...,0]-u[...,3]+u[...,2],u[...,0]-u[...,3]-u[...,2]), axis=-1)
    assert np.max(np.abs(exact - z / 10.)) < 1e-12
    return u, mode0


def k0(d, ids, z, u, mode0):
    scenes = np.array([d.groups[d.stems[im]] for im in d.im[ids]])
    strict = z[:,:,:2].max(2) - z[:,:,2:].max(2)
    scenecount = lambda sel: len(np.unique(scenes[np.any(sel, axis=1)]))
    doc = dict(frozen=FROZEN, coverage=dict(rows=len(ids), scenes=len(np.unique(scenes)),
               matched=int(d.m[ids].sum()), matched_scenes=len(np.unique(scenes[d.m[ids]])),
               unmatched=int((~d.m[ids]).sum())), zero=int((mode0==0).sum()), support={}, gate={})
    for side, sign in (("positive",1),("negative",-1)):
        ok = sign*mode0>0
        match = ok & (sign*strict>0)
        v = dict(row_axes=int(ok.sum()), scenes=scenecount(ok),
                 aligned_row_axes=int(match.sum()), aligned_scenes=scenecount(match))
        doc["support"][side] = v
        doc["gate"].update({side+"_frequency":v["row_axes"]>=50 and v["scenes"]>=30,
                            side+"_decisions":v["aligned_scenes"]>=20})
    doc["passed"] = all(doc["gate"].values())
    emit("K0.json",doc)
    return doc


def ridge(x, yt, xtest):
    avg = yt.mean(0)
    cov = x.T @ x / len(x)
    cov.flat[::len(cov)+1] += .1
    coef = np.linalg.solve(cov,x.T @ (yt - avg) / len(x))
    return avg + xtest @ coef


def fit(d,ids,features,area,u):
    folds=d.fo[ids]
    z=np.full((len(ids),2,4),np.nan)
    g,p=np.full((2,len(ids),2),np.nan)
    receipt=[]
    for f in range(5):
        tr=np.flatnonzero(folds!=f)
        te=np.flatnonzero(folds==f)
        assert not {d.groups[d.rows[i].stem] for i in ids[tr]} & {d.groups[d.rows[i].stem] for i in ids[te]}
        donor,singles,same=P.per_donor(d,ids,tr,area,f)
        tv,ev={},{}
        for k,v in features.items():
            t=v[tr].astype(float)
            mu=t.mean(0); sd=t.std(0); ok=sd>=1e-8
            den=np.where(ok,sd,1)*np.sqrt(v.shape[1])
            tv[k]=np.where(ok,(t-mu)/den,0)
            ev[k]=np.where(ok,(v[te].astype(float)-mu)/den,0)
        truth=u[tr]
        fulltest=np.column_stack([ev[k] for k in "GHLP"])
        z[te]=ridge(np.column_stack([tv[k] for k in "GHLP"]),truth.reshape(-1,8),fulltest).reshape(-1,2,4)
        g[te]=ridge(tv["G"],truth[:,:,3],ev["G"])
        p[te]=ridge(np.column_stack([tv["G"],*(tv[k][donor] for k in "HLP")]),truth[:,:,3],fulltest)
        receipt.append(dict(fold=f,train=len(tr),heldout=len(te),singletons=singles,same_scene=same,solves=3))
        log(f"K1 solved fold {f+1}/5")
    assert np.isfinite(z).all() and np.isfinite(g).all() and np.isfinite(p).all()
    return z,g,p,receipt


def decide(ids, pred, g, p):
    m,a,c,k = np.moveaxis(pred,-1,0)
    C=m+np.maximum(np.abs(a),np.abs(c))
    r=np.arange(len(ids))
    axis=np.argmax(C,axis=1) # x first on tie
    move=C[r,axis]>0
    modeT=np.where(a[r,axis]>=0,0,1)
    modeS=np.where(c[r,axis]>=0,2,3)
    rule={name:np.where((np.abs(a)-np.abs(c)+2*hat)[r,axis]>=0,modeT,modeS)
          for name,hat in (("ADD",0),("G-K",g),("PERM-K",p),("JOINT",k))}
    rule.update({"T-only":modeT,"S-only":modeS})
    return r,axis,move,modeT,modeS,rule


def diagnostics(d,ids,z,u,pred,g,p,decision):
    r,axis,move,t,s,rules=decision
    W=d.W[:606]
    im=d.im[ids]
    scene=np.array([d.groups[d.stems[i]] for i in im])
    summary=lambda v: P.paired_summary(v)
    avg=lambda x,dom: P.avg_by_im(W,im[dom],x[dom])
    every=np.ones(len(ids),bool)
    domains={"all":every,"w0_matched":d.m[ids],"w0_unmatched":~d.m[ids]}
    loss={k:np.mean((u[:,:,3]-v)**2,axis=1) for k,v in
          [("ZERO",0),("G-K",g),("PERM-K",p),("JOINT",pred[:,:,3])]}
    ac={}
    gain={k:z[r,axis,v]/10. for k,v in rules.items()}
    loc={}
    for name,dom in domains.items():
        ac[name]=dict(loss={k:summary(avg(v,dom)) for k,v in loss.items()},
                     joint_gain={k:summary(avg(v-loss["JOINT"],dom)) for k,v in loss.items() if k!="JOINT"})
        loc[name]={}
        for k,v in gain.items():
            mv=dom&move
            delta=gain["JOINT"]-v
            switch=mv&(rules["JOINT"]!=rules[k])
            informative=switch&(z[r,axis,t]!=z[r,axis,s])
            loc[name][k]=dict(edited=int(mv.sum()),t_count=int((mv&(rules[k]<2)).sum()),
                              s_count=int((mv&(rules[k]>=2)).sum()),
                              t_scenes=len(np.unique(scene[mv&(rules[k]<2)])),
                              s_scenes=len(np.unique(scene[mv&(rules[k]>=2)])),
                              switches=int(switch.sum()),switch_scenes=len(np.unique(scene[switch])),
                              informative_switches=int(informative.sum()),
                              informative_switch_scenes=len(np.unique(scene[informative])),
                              local_U=summary(avg(v,mv)),delta_local_U=summary(avg(delta,mv)),
                              wins=int((mv&(delta>0)).sum()),losses=int((mv&(delta<0)).sum()),
                              ties=int((mv&(delta==0)).sum()),
                              repairs=int((mv&(gain[k]>0)).sum()),damage=int((mv&(gain[k]<0)).sum()))
    return ac,loc


def risk(d,ids,move,gtcls,maps,envs,aps,local):
    out={}
    for base_label in ("W0","ADD"):
        bm, jm=maps[base_label][:,P.TIDX],maps["JOINT"][:,P.TIDX]
        good=bm>=0; result=jm>=0
        gain=~good&result; loss=good&~result
        q=P.group_risk(gain,loss,good,~good)
        q["reassigned"]=((jm!=bm)&good&result).sum(0)
        q["per_class"]={k:P.group_risk(gain[j],loss[j],good[j],~good[j])
                        for c,k in enumerate(R.CLASSES) for j in [gtcls==c]}
        x10=good&(bm%100<10); y10=result&(jm%100<10)
        q["top10_hit_changes"]=P.group_risk(~x10&y10,x10&~y10,x10,~x10)
        env=100*(envs["JOINT"]-envs[base_label])
        pos=np.maximum(env,0).mean((0,2)); neg=np.minimum(env,0).mean((0,2))
        observed=(aps["JOINT"]-aps[base_label])[:,0,:].mean(0)
        assert np.max(np.abs(observed-pos-neg))<1e-8
        out[base_label]=dict(formal=q,precision_envelope_pos=pos,precision_envelope_neg=neg,
                             local_vs_formal=dict(edited_isolated_net_tp_all_thresholds=
                                 np.rint(10*local[base_label][move].sum()).astype(int),
                                 formal_net_tp_all_thresholds=(maps["JOINT"]>=0).sum()-(maps[base_label]>=0).sum()))
    return out


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    assert not (HERE/"result.json").exists()
    with threadpool_limits(1):
        log("B700 frozen identity / K0 label support; no fit")
        for name,sha in ARCH.items():
            assert R.sha(SOURCE/name)==sha, name
        d, streams=P.trace()
        b,scale,ida,interval,features,area=P.features(d,streams)
        del streams
        gc.collect()
        with np.load(SOURCE/"actions.npz") as f:
            assert np.array_equal(f["row"],ida) and list(f["stem"])==d.stems
            assert np.array_equal(f["fold"],d.fo[ida]) and np.array_equal(f["W0"],b[ida])
            assert all(np.array_equal(f[k],val) for k,val in zip(("i_min","i_max","j_min","j_max"),interval))
        with np.load(SOURCE/"matches.npz") as f:
            bm=f["W0"]
        gt,cls,idx=gt_index(d)
        assert bm.shape==(len(gt),10) and len(gt)==5296
        assert ((bm>=-1)&(bm<len(b))).all()
        wp,mp,ep,wd=P.score(d,b,gt,idx)
        assert np.array_equal(mp,bm) and np.max(np.abs(wp.mean(0)-d.ref_ap[:606,1:]))<1e-8
        coords,valid=actions(b[ida],scale[ida])
        ids=ida[valid]
        coords=coords[valid]
        z,hits=labels(d,ids,coords,b,gt,idx,bm)
        u,mode0=decompose(z)
        a=k0(d,ids,z,u,mode0)
        np.savez(HERE/"local_table.npz",stems=d.stems,row=ids,fold=d.fo[ids],axis=("x","y"),
                 action=ACTION,W0=b[ids],candidate=coords,delta_tp_across_t=z,baseline_tp=hits,terms=u)
        emit("identity.json",dict(parent_artifacts=ARCH,rows=len(b),initial_A=len(ida),legal_V=len(ids),
                                 illegal_any=int((~valid).sum()),w0_AP=wd["mAP12"],
                                 w0_mapping_exact=True,old_ref_hashes=R.read(HERE/"admission.json")["asset_sha"]))
        if not a["passed"]:
            emit("result.json",dict(frozen=FROZEN,verdict="stop_k0_support",K0=a,fits=0,formal_arms=[]))
            log("K0 frozen stop; no fits or arm scoring")
            return
        log("K0 all support gates passed: K1 authorized")
        pred,g,p,fit_receipt=fit(d,ids,{k:v[valid] for k,v in features.items()},area[valid],u)
        del features
        decision=decide(ids,pred,g,p)
        r,axis,move,t,s,rules=decision
        np.savez(HERE/"oof.npz",row=ids,fold=d.fo[ids],joint=pred,geometry_k=g,perm_k=p,axis=axis,
                 move=move,T_sign_mode=t,S_sign_mode=s,**rules)
        skill,loc=diagnostics(d,ids,z,u,pred,g,p,decision)
        emit("K1.json",dict(fits=fit_receipt,identification=skill,decisions=loc))
        aps={"W0":wp}; maps={"W0":mp}; envs={"W0":ep}; scores={"W0":wd}
        changed={}
        for name in ARMS[1:]:
            f=b.copy()
            new=coords[r[move],axis[move],rules[name][move]]
            delta=np.abs((new-b[ids[move]])/scale[ids[move]])
            assert np.max(np.abs(delta.sum(1)-.025),initial=0)<1e-10
            assert np.max(np.abs((delta**2).sum(1)-2/80**2),initial=0)<1e-10
            f[ids[move]]=new
            changed[name]=new
            aps[name],maps[name],envs[name],scores[name]=P.budgets_progress(name,f,gt,idx,d)
            emit("partial_scores.json",scores)
        np.savez(HERE/"actions.npz",row=ids[move],W0=b[ids[move]],**changed)
        np.savez(HERE/"matches.npz",**maps)
        jj=r[move]
        lu=z[r,axis,rules["JOINT"]]/10.
        risk_book=risk(d,ids,move,cls,maps,envs,aps,{"W0":lu,"ADD":lu-z[r,axis,rules["ADD"]]/10.})
        diff={k:P.paired_summary((aps["JOINT"]-v).mean((0,2))) for k,v in aps.items() if k!="JOINT"}
        dap=(aps["JOINT"]-aps["W0"]).mean(0)
        lo=lambda q: q["valid"]>=570 and q["ci95"][0]>0
        sg=skill["all"]["joint_gain"]; lg=loc["all"]
        flags=dict(
            skill_vs_G_PERM=all(lo(sg[k]) for k in ("G-K","PERM-K")),
            skill_vs_zero=sg["ZERO"]["point"]>0,
            both_modes=min(lg["JOINT"]["t_scenes"],lg["JOINT"]["s_scenes"])>=30,
            actual_switches=all(lg[k]["informative_switch_scenes"]>=30 for k in ("ADD","G-K")),
            local_utility=all(lo(lg[k]["delta_local_U"]) for k in ("ADD","G-K","PERM-K")),
            mAP_vs_W0=diff["W0"]["point"]>=.10 and lo(diff["W0"]) and (diff["W0"]["fold"]>0).sum()>=4,
            mAP_vs_W1=aps["JOINT"][:,0,:].mean()>43.42282168,
            equal_dose_alternatives=all(lo(diff[k]) for k in ARMS if k not in ("W0","JOINT")),
            strict_AP=(dap[0,[0,9]]>=-.10).all() and dap[0,8:].sum()>=0,
            strict_risk=(risk_book["W0"]["formal"]["damage_rate"][1:]<=.05).all())
        if all(flags.values()):
            verdict="candidate_for_independent_confirmation_only"
        elif not (flags["strict_AP"] and flags["strict_risk"]):
            verdict="stop_safety"
        elif not (flags["both_modes"] and flags["actual_switches"]):
            verdict="stop_insufficient_interaction_decisions"
        elif diff["W0"]["valid"]>=570 and diff["W0"]["ci95"][1]<.10:
            verdict="stop_effect_too_small_for_this_recipe"
        else:
            verdict="stop_no_gate_pass"
        emit("result.json",dict(frozen=FROZEN,verdict=verdict,K0=a,score=scores,gate=flags,
                                 K1_fits=15,mAP12_minus=diff,JOINT_minus_W0_AP=P.paired_summary(dap),
                                 risk=risk_book,edited=len(jj),dose=dict(L1=.025,L2_squared=2/80**2)))
        log(str((verdict,flags)))


if __name__=="__main__":
    main()
