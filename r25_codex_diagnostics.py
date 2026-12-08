"""R25 bounded CPU diagnostics; consumes R24 artifacts, never fits/selects a model."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "2"
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
import torch
from PIL import Image
from torchvision.ops import generalized_box_iou_loss
from r24_data import read, save, sha, unpack, geometry, synthetic_records, shuffle_donors
from r24_model import Head, FrozenFeatures, extract_image, corrected
from r9_cpu.util import iou_matrix
from e05_competition_eval import read_labels, score_competition

ROOT = Path("runs/research/r25-codex")
DATA = Path(os.environ.get("R25_DATA", "runs/cache/mmd-r24-local-full-check-corrected/data"))
torch.set_num_threads(2)


def summary(x):
    x = np.asarray(x, float).reshape(-1)
    return dict(n=len(x), mean=float(x.mean()), quantiles=dict(zip(
        ("p10", "p25", "p50", "p75", "p90", "p99"), np.quantile(x, [.1,.25,.5,.75,.9,.99]).tolist()))) if len(x) else dict(n=0)


def corr(x, y):
    x, y = np.asarray(x).reshape(-1), np.asarray(y).reshape(-1)
    return float(np.corrcoef(x,y)[0,1]) if len(x)>1 and min(x.std(),y.std())>1e-12 else None


def case(arch, mode):
    return Path(f"runs/val/mmd-r24-{arch.lower()}/cases/{arch}-{mode}-s23")


def load_head(arch, mode):
    p = case(arch,mode)
    state = torch.load(p/"model.pt",map_location="cpu",weights_only=False)
    h=Head(arch,mode); h.load_state_dict(state["model"],strict=True);h.eval()
    assert sha(p/"model.pt")==read(p/"train.json")["weight_sha256"]
    return h, state


def change_summary(q0, q1, mask=None):
    if mask is None: mask=np.ones(len(q0),bool)
    d=(q1-q0)[mask]
    return dict(n=len(d), improved=int((d>1e-7).sum()), worsened=int((d<-1e-7).sum()),
                equal=int((abs(d)<=1e-7).sum()), mean_gain=float(d.mean()) if len(d) else None,
                gain_sum=float(np.maximum(d,0).sum()),loss_sum=float(np.minimum(d,0).sum()))


def error_summary(anchor, target, opts, q, dims):
    wh=np.maximum(anchor[:,2:]-anchor[:,:2],1e-8)
    r=(target-anchor)/np.tile(wh,(1,2))
    centers=(r[:,:2]+r[:,2:])/2
    sizes=r[:,2:]-r[:,:2]
    spread=np.asarray([np.std((o-a)/np.tile(w,2),axis=0).mean() for o,a,w in zip(opts,anchor,wh)])
    best=np.array([x.max() for x in q]);q0=np.array([x[0] for x in q])
    member_mean=np.array([x[1:].mean() for x in q]); maxmember=np.array([x[1:].max() for x in q])
    return dict(n=len(anchor),q0=summary(q0),best=summary(best),member_mean=summary(member_mean),
                fraction_anchor_beats_member_mean=float((q0>member_mean+1e-7).mean()),
                fraction_anchor_best=float((q0>=maxmember-1e-7).mean()),
                abs_edge=summary(abs(r)),edge_mean=r.mean(0).tolist(),edge_corr=np.corrcoef(r.T).tolist(),
                center=summary(abs(centers)),width_height=summary(abs(sizes)),spread=summary(spread),
                sqrt_pixel_area=summary(np.sqrt(np.prod(wh*dims,axis=1))),
                feasible_all_edges_at_005=float((abs(r).max(1)<=.05).mean()))


def base_analysis():
    m=read(DATA/"manifest.json"); cfg=read("mmd_r24.json")
    base=unpack(read(DATA/"baseline.json.gz")); truth=unpack(read(DATA/"truth.json.gz"))
    records={s:read(DATA/"records"/(s+".json")) for s in m["train"]+m["holdout"]}
    integrity=dict(source_sha256=sha(__file__),local_manifest_sha256=sha(DATA/"manifest.json"),
                   windows_data_manifest_sha256=read(case("A","GI")/"train.json")["data_sha256"],
                   local_is_not_windows_manifest=True, artifacts={}, sources={}, train_regeneration=True)
    for name in ("r24_data.py","r24_model.py","r24_refine.py","e05_competition_eval.py"):
        integrity["sources"][name]=sha(name)
    for i,s in enumerate(m["train"]):
        gt,_=read_labels(Path(m["config"]["data_root"])/"labels"/(s+".txt"))
        assert synthetic_records(s,m["scenes"][s],gt,cfg["seed"]+i,cfg)==records[s]
    for s in records: assert sha(DATA/"records"/(s+".json"))==m["record_sha256"][s]
    assert sha(DATA/"baseline.json.gz")==cfg["reference_sha256"]
    pred={}; model_meta={}
    for arch in "AB":
        for mode in ("Identity","G","I","GI","GI-shuffle"):
            p=case(arch,mode);r=read(p/"result.json");name=arch+"-"+mode
            assert sha(p/"predictions.json.gz")==r["prediction_sha256"]
            pred[name]=unpack(read(p/"predictions.json.gz"))
            for s in base:
                assert len(base[s])==len(pred[name][s])==100
                assert [(b.category,b.confidence) for b in base[s]]==[(b.category,b.confidence) for b in pred[name][s]]
            integrity["artifacts"][name]=dict(prediction_sha256=r["prediction_sha256"],metrics=r["metrics"],config_matches=r["config"]==cfg)
            if mode!="Identity":
                h,st=load_head(arch,mode)
                model_meta[name]=dict(epoch=st["epoch"],source_files=st["source_files"],
                                     parameters=sum(x.numel() for x in h.parameters()),
                                     last_weight_norm=float(h.net[-1].weight.norm()),last_bias=h.net[-1].bias.tolist())
    # One original-score replay checks score convention; no new model/Oracle evaluation.
    sc=score_competition(truth,pred["A-GI"])
    assert abs(sc["mAP50-95"]-integrity["artifacts"]["A-GI"]["metrics"]["mAP50-95"])<1e-12
    integrity["A_GI_score_replayed"]=sc["mAP50-95"]
    save(ROOT/"integrity.json",integrity);save(ROOT/"weights.json",model_meta)
    rows=[];quality=[];target=[];anchors=[];dims=[];options=[];crowds=[]
    for s in m["holdout"]:
        for j,(r,b) in enumerate(zip(records[s],base[s])):
            a=np.asarray(r["anchor"]);o=np.asarray(r["options"])
            assert np.allclose(a,b.xyxy,atol=1e-14,rtol=0)
            gt=[g for g in truth[s] if g.category==r["category"]]
            gx=np.array([g.xyxy for g in gt]).reshape(-1,4)
            v=iou_matrix(a[None],gx)[0]
            t=gx[v.argmax()] if len(v) and v.max()>0 else a
            q=iou_matrix(o,t[None])[:,0] if len(v) and v.max()>0 else np.zeros(len(o))
            rows.append((s,j));quality.append(q);target.append(t);anchors.append(a);dims.append(m["dims"][s]);options.append(o)
            crowds.append(int((v>.1).sum()))
    a=np.array(anchors);t=np.array(target);dim=np.array(dims);q0=np.array([q[0] for q in quality]);qb=np.array([q.max() for q in quality]);wh=a[:,2:]-a[:,:2]
    valid=q0>=.5; overlap=q0>0
    syn=[r for s in m["train"] for r in records[s] if r["kind"]=="positive"]
    sa=np.array([r["anchor"] for r in syn]);st=np.array([r["target"] for r in syn]);so=[np.array(r["options"]) for r in syn];sq=[np.array(r["quality"]) for r in syn];sd=np.array([m["dims"][r["stem"]] for r in syn]);sv=np.array([r["positive"] for r in syn])
    dist=dict(synthetic_all=error_summary(sa,st,so,sq,sd),
              synthetic_positive=error_summary(sa[sv],st[sv],[o for o,v in zip(so,sv) if v],[q for q,v in zip(sq,sv) if v],sd[sv]),
              real_matched=error_summary(a[valid],t[valid],[o for o,v in zip(options,valid) if v],[q for q,v in zip(quality,valid) if v],dim[valid]),
              real_q0=summary(q0),real_option_count=dict(Counter(map(len,options))),
              synthetic_kinds=dict(Counter(r["kind"] for s in m["train"] for r in records[s])),
              real_matched_count=int(valid.sum()),real_overlap_count=int(overlap.sum()),
              real_multiple_sameclass_overlap=int((np.array(crowds)>1).sum()),
              historical_overlap_scenes=len(m["cross_historical_scenes"]),
              internal_scene_overlap=len({m['scenes'][s] for s in m['train'] if m['partition'][s]=='train'} & {m['scenes'][s] for s in m['train'] if m['partition'][s]=='val'}))
    save(ROOT/"distributions.json",dist)
    A={};B={}; desired=(t-a)/np.tile(wh,(1,2))
    for name,bank in pred.items():
        if name.endswith("Identity"):continue
        xy=np.array([bank[s][j].xyxy for s,j in rows])
        q1=np.zeros(len(a))
        lo=np.maximum(xy[:,:2],t[:,:2]);hi=np.minimum(xy[:,2:],t[:,2:]);inter=np.maximum(hi-lo,0).prod(1)
        q1[overlap]=(inter/(np.prod(xy[:,2:]-xy[:,:2],axis=1)+np.prod(t[:,2:]-t[:,:2],axis=1)-inter))[overlap]
        common=dict(all=change_summary(q0,q1),matched=change_summary(q0,q1,valid),
                    high90=change_summary(q0,q1,q0>=.9),thresholds={str(z):dict(lost=int(((q0>=z)&(q1<z)).sum()),gained=int(((q0<z)&(q1>=z)).sum())) for z in (.5,.75,.9,.95)})
        if name.startswith("A"):
            indices=[]
            for x,o in zip(xy,options):
                matches=np.where((np.asarray(o,dtype=np.float32)==np.asarray(x,dtype=np.float32)).all(1))[0]
                assert len(matches), (name,x,o)
                indices.append(int(matches[0]))
            idx=np.array(indices);better=qb>q0+1e-7;gain=np.maximum(q1-q0,0);loss=np.maximum(q0-q1,0)
            common.update(coordinate_identity=int((idx==0).sum()),option_indices=dict(Counter(map(int,idx))),
                          identity_when_matched=float((idx[valid]==0).mean()),changed_when_anchor_best=int(((idx!=0)&~better&valid).sum()),
                          budget_better=int(better.sum()),missed_better_identity=int((better&(idx==0)).sum()),
                          missed_better_nonimprovement=int((better&(q1<=q0+1e-7)).sum()),
                          selected_best_fraction_matched=float((q1[valid]>=qb[valid]-1e-7).mean()),
                          available_gain=float((qb-q0).sum()),gained=float(gain.sum()),lost=float(loss.sum()),
                          regret=float((qb-q1).sum()),
                          by_size={k:change_summary(q0,q1,valid&mask) for k,mask in zip(('small','medium','large'),(np.sqrt((wh*dim).prod(1))<32,(np.sqrt((wh*dim).prod(1))>=32)&(np.sqrt((wh*dim).prod(1))<96),np.sqrt((wh*dim).prod(1))>=96))})
            A[name]=common
        else:
            r=(xy-a)/np.tile(wh,(1,2));v=r[valid];d=desired[valid];nonzero=abs(d)>1e-4
            r2=1-((v-d)**2).sum()/((d-d.mean())**2).sum()
            common.update(pred_abs=summary(abs(v)),required_abs=summary(abs(d)),pred_pixel_abs=summary(abs((xy-a)[valid]*np.tile(dim[valid],(1,2)))),
                          correlation=corr(v,d),r2=float(r2),edge_corr=[corr(v[:,i],d[:,i]) for i in range(4)],
                          direction_accuracy=float((np.sign(v[nonzero])==np.sign(d[nonzero])).mean()),
                          rms_ratio=float(np.sqrt(np.mean(v*v)/np.mean(d*d))),
                          nearzero_1e3=float((abs(v)<.001).mean()),nearzero_1e4=float((abs(v)<.0001).mean()),
                          required_edge_over_bound=float((abs(d)>.05).mean()),pred_edge_mean=v.mean(0).tolist(),required_edge_mean=d.mean(0).tolist(),
                          sign_positive=(v>0).mean(0).tolist(),nonmatched_abs=summary(abs(r[~valid])))
            B[name]=common
    save(ROOT/"A_selection.json",A);save(ROOT/"B_residuals.json",B)
    # Model-G raw rankings are cheap and exact on all cached geometry; no visual rebuild.
    head,_=load_head("A","G");scores=[]
    with torch.no_grad():
        for s in m['holdout']:
            for r in records[s]:
                g=torch.tensor(geometry(r,m['dims'][s]))[None]
                scores.append(head(torch.zeros(1),g).sigmoid().mean(-1)[0].numpy())
    rank=rank_summary(scores,quality)
    save(ROOT/"A_G_ranking.json",rank)
    print('base diagnostics complete',flush=True)


def rank_summary(scores,quality):
    correct=0;ties=0;n=0;selection=[];q0=[];best=[]
    for s,q in zip(scores,quality):
        d=q[:,None]-q[None,:]; pd=s[:,None]-s[None,:]
        mask=np.triu(abs(d)>.02,1);n+=int(mask.sum());correct+=int(((d*pd>0)&mask).sum());ties+=int(((pd==0)&mask).sum())
        selection.append(q[int(np.argmax(s))]);q0.append(q[0]);best.append(q.max())
    return dict(pairs=n,pair_accuracy=correct/n if n else None,pair_ties=ties,
                change=change_summary(np.array(q0),np.array(selection)),
                mean_regret=float(np.mean(np.array(best)-selection)))


def features_analysis():
    """One fixed CPU sample, solely diagnose heads on synthetic validation and real images."""
    m=read(DATA/'manifest.json');cfg=read('mmd_r24.json');cfg['weight_path']=m['config']['weight_path']
    chosen={};
    for part in ('val','holdout'):
        stems=sorted(m['holdout'] if part=='holdout' else [s for s in m['train'] if m['partition'][s]=='val'])
        seen=set();chosen[part]=[]
        for s in stems:
            if m['scenes'][s] in seen:continue
            chosen[part].append(s);seen.add(m['scenes'][s])
            if len(chosen[part])==(8 if part=='holdout' else 24):break
    save(ROOT/'cpu_sample.json',dict(rule='lexicographic first distinct scenes; fixed 24 val and 8 H600 images; no fitting',stems=chosen,config=cfg,source_sha256=sha(__file__)))
    backbone=FrozenFeatures(cfg).cpu();out={}
    for arch in 'AB':
        for part,stems in chosen.items():
            vs=[];gs=[];qs=[];opts=[];ts=[];ps=[];descs=[];lengths=[]
            truth=unpack(read(DATA/'truth.json.gz'))
            for s in stems:
                rs=read(DATA/'records'/(s+'.json'))
                with Image.open(m['images'][s]) as im:
                    v,_=extract_image(backbone,im.convert('RGB'),rs,cfg,arch,'cpu')
                vs.append(v)
                for r in rs:
                    o=np.array(r['options']);l=len(o);lengths.append(l)
                    if part=='val':q=np.array(r['quality']);t=np.array(r['target']);pos=r['positive']
                    else:
                        gx=np.array([b.xyxy for b in truth[s] if b.category==r['category']]).reshape(-1,4)
                        iq=iou_matrix(o[:1],gx)[0]
                        t=gx[iq.argmax()] if len(iq) and iq.max()>0 else o[0]
                        q=iou_matrix(o,t[None])[:,0] if len(iq) and iq.max()>0 else np.zeros(l);pos=q[0]>=.5
                    g=geometry(r,m['dims'][s]);gs.append(np.concatenate([g,np.repeat(g[-1:],9-l,0)]));opts.append(np.concatenate([o,np.repeat(o[-1:],9-l,0)]))
                    qs.append(q);ts.append(t);ps.append(pos)
                    side=np.sqrt(np.prod((o[0,2:]-o[0,:2])*m['dims'][s]));descs.append(dict(scene=r['scene'],category=r['category'],band=0 if side<32 else 1 if side<96 else 2))
            v=torch.cat(vs);g=torch.tensor(np.array(gs));o=torch.tensor(np.array(opts),dtype=torch.float32);t=torch.tensor(np.array(ts),dtype=torch.float32);pos=torch.tensor(ps,dtype=torch.bool)
            # Sample has sparse classes: omit shuffle here; full original shuffle predictions already analyzed.
            entry=dict(groups=len(v),positive=int(pos.sum()),visual_std=float(v.float().std()),visual_abs=summary(v.float().abs().mean(tuple(range(1,v.ndim))).numpy()),modes={})
            with torch.no_grad():
                for mode in ('G','I','GI'):
                    head,_=load_head(arch,mode);raw=head(v,g)
                    if arch=='A':entry['modes'][mode]=rank_summary([s[:l] for s,l in zip(raw.sigmoid().mean(-1).numpy(),lengths)],qs)
                    else:
                        a=o[:,0];wh=(a[:,2:]-a[:,:2]).repeat(1,2);xy,_=corrected(a,raw,cfg);r=(xy-a)/wh;d=(t-a)/wh
                        target=d.clamp(-.1,.1);target=torch.where(pos[:,None],target,torch.zeros_like(target))
                        sl=torch.nn.functional.smooth_l1_loss(torch.tanh(raw)*.1,target,reduction='none').mean(1)
                        gi=generalized_box_iou_loss(xy[pos],t[pos],reduction='none')
                        zero=generalized_box_iou_loss(a[pos],t[pos],reduction='none')
                        entry['modes'][mode]=dict(abs_pred=summary(abs(r[pos].numpy())),abs_desired=summary(abs(d[pos].numpy())),
                                                corr=corr(r[pos].numpy(),d[pos].numpy()),smooth_l1=float(sl.mean()),
                                                giou_sample_mean=float(gi.sum()/len(a)),zero_giou_sample_mean=float(zero.sum()/len(a)),
                                                direction_accuracy=float((r[pos].sign()==d[pos].sign()).float().mean()))
                if arch=='B':
                    # Free per-example raw variables: differentiate existing loss only, no fitted model or AP selection.
                    raw=torch.zeros(len(o),4,requires_grad=True)
                    with torch.enable_grad():
                        a=o[:,0];wh=(a[:,2:]-a[:,:2]).repeat(1,2);d=((t-a)/wh).clamp(-.1,.1);d=torch.where(pos[:,None],d,torch.zeros_like(d))
                        sl=torch.nn.functional.smooth_l1_loss(torch.tanh(raw)*.1,d,reduction='sum')/4
                        xy,_=corrected(a,raw,cfg);gi=generalized_box_iou_loss(xy[pos],t[pos],reduction='sum')
                        g1=torch.autograd.grad(sl,raw,retain_graph=True)[0];g2=torch.autograd.grad(gi,raw)[0]
                    entry['zero_output_gradient']=dict(smooth_abs_mean=float(g1[pos].abs().mean()),giou_abs_mean=float(g2[pos].abs().mean()),
                                                       ratio=float(g2[pos].abs().mean()/g1[pos].abs().mean()))
            out[arch+'-'+part]=entry;save(ROOT/'cpu_heads.json',out)
            print(arch,part,len(v),'complete',flush=True)


def focused_analysis():
    """Small follow-up: shuffle identity, relative-ranking diagnostics and bounded GT residuals."""
    m=read(DATA/'manifest.json');cfg=read('mmd_r24.json');truth=unpack(read(DATA/'truth.json.gz'))
    out=dict(shuffle={},distribution_detail={},bounded_gt_diagnostic={})
    records={s:read(DATA/'records'/(s+'.json')) for s in m['train']+m['holdout']}
    for part in ('train','val','holdout'):
        ss=m['holdout'] if part=='holdout' else [s for s in m['train'] if m['partition'][s]==part]
        descriptors=[]
        for s in ss:
            for r in records[s]:
                a=np.array(r['anchor']);side=np.sqrt(np.prod((a[2:]-a[:2])*m['dims'][s]))
                descriptors.append(dict(scene=r['scene'],category=r['category'],band=0 if side<32 else 1 if side<96 else 2))
        donors,expanded=shuffle_donors(descriptors,23)
        digest=hashlib.sha256(np.array(donors,dtype=np.int64).tobytes()).hexdigest()
        expected=read(case('A','GI-shuffle')/('inference.json' if part=='holdout' else 'train.json'))
        expected=expected['shuffle_sha256'] if part=='holdout' else expected['shuffle'][part+'_sha256']
        assert digest==expected
        out['shuffle'][part]=dict(sha256=digest,matched_windows=True,expanded=expanded,
                                  cross_scene=all(descriptors[i]['scene']!=descriptors[j]['scene'] for i,j in enumerate(donors)))
    for part in ('synthetic','real'):
        anchors=[];targets=[];other1=[];other2=[];qs=[];meta=[]
        for s in m['train'] if part=='synthetic' else m['holdout']:
            for r in records[s]:
                o=np.array(r['options']);a=o[0]
                if part=='synthetic':
                    if not r['positive']:continue
                    t=np.array(r['target']);q=np.array(r['quality']);crowd=None
                else:
                    gx=np.array([g.xyxy for g in truth[s] if g.category==r['category']]).reshape(-1,4)
                    iq=iou_matrix(o[:1],gx)[0]
                    if not len(iq) or iq.max()<.5:continue
                    t=gx[iq.argmax()];q=iou_matrix(o,t[None])[:,0];crowd=int((iq>.1).sum())
                anchors.append(a);targets.append(t);other1.append(o[1]);other2.append(o[2] if len(o)>2 else np.full(4,np.nan));qs.append(q)
                meta.append(dict(category=r['category'],crowd=crowd,shared=m['scenes'][s] in m['cross_historical_scenes']))
        a=np.array(anchors);t=np.array(targets);wh=np.tile(a[:,2:]-a[:,:2],(1,2));d=(t-a)/wh
        e1=(np.array(other1)-t)/wh;e2=(np.array(other2)-t)/wh;ok=np.isfinite(e2).all(1)
        out['distribution_detail'][part]=dict(option1_option2_error_corr=corr(e1[ok],e2[ok]),pair_groups=int(ok.sum()),
            class_counts=dict(Counter(x['category'] for x in meta)),
            residual_by_class={str(c):summary(abs(d[np.array([x['category']==c for x in meta])])) for c in range(12)},
            same_threshold_labels_all_options_fraction=float(np.mean([np.all((q[:,None]>=np.arange(.5,1,.05))==(q[0]>=np.arange(.5,1,.05))) for q in qs])))
        if part=='real':
            out['distribution_detail'][part]['crowd_proxy']={str(c):summary(abs(d[np.array([(x['crowd']>1)==c for x in meta])])) for c in (False,True)}
            out['distribution_detail'][part]['scene_shared']={str(c):summary(abs(d[np.array([x['shared']==c for x in meta])])) for c in (False,True)}
        # Fixed .05 reach of shipped architecture, correct GT direction, no predicted score/AP.
        xy=np.clip(a+np.clip(d,-.05,.05)*wh,0,1)
        def aligned_iou(x,y):
            inter=np.maximum(np.minimum(x[:,2:],y[:,2:])-np.maximum(x[:,:2],y[:,:2]),0).prod(1)
            return inter/((x[:,2:]-x[:,:2]).prod(1)+(y[:,2:]-y[:,:2]).prod(1)-inter)
        out['bounded_gt_diagnostic'][part]=dict(n=len(a),base_mean_iou=float(aligned_iou(a,t).mean()),
            projected_mean_iou=float(aligned_iou(xy,t).mean()),
            fixed_bound=.05,note='GT sign and magnitude; mean IoU diagnostic only; no AP, no production recipe selection')
    # Simple scalar counterexample: losses disagree even with perfect features.
    a=torch.tensor([[.3,.3,.5,.5]]);t=a.clone();t[:,0]+=.004
    wh=(a[:,2:]-a[:,:2]).repeat(1,2)
    cases={}
    for name,rawrel in (('smooth_optimum',.02),('giou_optimum',.04)):
        rr=torch.zeros(1,4);rr[0,0]=rawrel;xy=a+.5*rr*wh
        cases[name]=dict(raw_relative=rawrel,deployed_relative=rawrel*.5,
                         smooth_l1=float(torch.nn.functional.smooth_l1_loss(rr,(t-a)/wh)),
                         giou=float(generalized_box_iou_loss(xy,t)))
    out['scale_counterexample']=cases
    save(ROOT/'focused.json',out)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=('base','features','focused'));args=ap.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    if args.phase=='base':base_analysis()
    elif args.phase=='features':features_analysis()
    else:focused_analysis()
    save(ROOT/(args.phase+'_run.json'),dict(seconds=time.monotonic()-start,exit_code=0,source_sha256=sha(__file__),torch=torch.__version__))
