"""Locked E05 B700 AP, support and geometry lineage; never reads H600 or Test1000."""
from pathlib import Path
import time
import collections
import gzip
import json
import os
import pickle
import sys
from types import SimpleNamespace
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import numpy as np

SRC=Path(__file__).resolve().parent
JOB=SRC.parent
ROOT=Path.cwd().resolve()
RR=ROOT/'runs/research'
OLD=RR/'rf2-a-to-f-20261216a'
R19=RR/'r19-lf-e0-20261215a'
R20=RR/'r20-lgf-20261215a'
FA=RR/'c3r-20261214a'
sys.path[:0]=[str(OLD/'src'),str(ROOT),str(RR/'r22-kiro-20261215')]
import clusters as c
import r22 as r
import s_pair as s
import w3_coverage_ablation as ledger
from e05_competition_eval import IOU_THRESHOLDS as T, Box, CLASSES, top_predictions, iou, valid_box
ledger.Counter=collections.Counter
assert os.environ['CUDA_VISIBLE_DEVICES']==''
PRIOR={
    'F0': (R19/'inputs/B.json','75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc'),
    'R0': (R20/'R/B.json.gz','a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7'),
    'D': (R20/'D/B.json.gz','51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0'),
}
ASHA='69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665'
BSHA='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
CKSHA='4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'
BASE='2ea4b137e98f3bacb31831c8dc7b724eb4994cab6725de35d21ac9c66344547c'
ARMS=('F0','Q','Q-')
STRICT=(.75,.90,.95)
SIZES=('<16','16-32','>=32')
MNAMES=('mAP50-95',)+tuple(f'AP{round(t*100)}' for t in T)


def save(key,data):
    with gzip.open(JOB/(key+'.json.gz'),'wt',compresslevel=1) as f:
        json.dump(data,f,allow_nan=False,ensure_ascii=False,separators=(',',':'))


def admit():
    assert c.sha(c.A)==ASHA and c.sha(c.B)==BSHA
    aa,bb=c.read(c.A),c.read(c.B)
    ga=c.read(c.SCENES)['scene_groups']
    a,b=[{Path(v['file_name']).stem for v in k['images']} for k in (aa,bb)]
    sa,sb=({ga[k] for k in st} for st in (a,b))
    assert len(a)==len(b)==700 and len(sa)==318 and len(sb)==290 and not(a&b) and not(sa&sb)
    assert len(aa['annotations'])==5093 and len(bb['annotations'])==5296
    assert [x['name'] for x in sorted(bb['categories'],key=lambda a:a['id'])]==list(CLASSES)
    assert c.sha(OLD/'base.json')==BASE
    f=c.read(R19/'inputs/receipt.json')
    assert f['weights']==CKSHA and f['raw']['B']['sha']==PRIOR['F0'][1] and f['raw']['B']['rows']==209996
    for k,(p,d) in PRIOR.items(): assert c.sha(p)==d,k
    path=FA/'fa/final.pth'
    f=c.read(FA/'fa/run_receipt.json')
    assert f['status']=='passed' and f['attempts'][-1]['final_checkpoint_sha256']==CKSHA
    assert f['attempts'][-1]['data_contract']['train']['sha256']==ASHA
    assert c.sha(path)==CKSHA
    st=path.stat()
    images={k:v for k,v in bb.items() if k!='annotations'};images['annotations']=[]
    c.write(JOB/'B-images.json',images)
    c.write(JOB/'inputs.json',dict(weights_sha256=CKSHA,weights_stat=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns],
                         reference_candidates={k:dg for k,(_,dg) in PRIOR.items()},
                         scenes_sha256=c.sha(c.SCENES),canonical_B_sha256=BSHA,
                         base_pickle_sha256=c.sha(OLD/'base.pkl'), metadata_sha256=c.sha(JOB/'B-images.json')))
    print('F0_IDENTITY_VERIFIED',flush=True)


def exact_arrays(pred,gt,names,weights):
    prep=r.A.Prepared(pred,gt,names)
    per=[]
    for k in range(12):
        order=np.argsort(-prep.conf[k],kind='stable')
        hits=np.asarray(prep.flag[k])[:,order]
        flat=np.nonzero(hits)[1]
        per.append(r.paired(weights,weights@prep.gt[:,k],prep.img[k][order],flat,np.r_[0,hits.sum(1).cumsum()]))
    p=np.array(per)
    def stack(v):
        z=v.mean(0)
        return np.c_[z.mean(1),z]
    return np.stack((stack(p),stack(p[[i for i in range(12) if i not in (7,11)]]))),p[:,0].mean(1)


def delta_summary(v):
    return dict(names=MNAMES,point=v[0,0].tolist(),mAP10=float(v[1,0,0]),folds=v[0,601:606].T.tolist(),
                ci95=np.quantile(v[0,1:601],[.025,.975],axis=0).T.tolist(),
                drop_scene_min=v[0,606:,0].min().item(),drop_scene_max=v[0,606:,0].max().item())


def threshold_coverage(rows,gt,names):
    cov={t:set() for t in (.50,*STRICT)}
    capacity=collections.Counter()
    for name in names:
        cls={b.category for b in gt[name]}
        for k in cls:
            ids=[i for i,g in enumerate(gt[name]) if g.category==k]
            br=[b for b in rows[name] if b.category==k]
            if not br: continue
            ov=s.matrix(br,[gt[name][g] for g in ids])
            for t in cov:
                z=ov>=t
                cov[t].update((name,i) for i,m in zip(ids,z.any(0)) if m)
                if z.any():
                    capacity[t]+=int((maximum_bipartite_matching(csr_matrix(z),perm_type='column')>=0).sum())
    return cov,capacity


def tagged(raw,arm):
    out=[]
    for i,(k,x,y,w,h,p) in enumerate(raw):
        assert int(k)==k
        b=Box(int(k),(x,y,w,h),p)
        assert valid_box(b)
        out.append((b,((arm,i),)))
    return out


def nms(a):
    tag={id(b):ids for b,ids in a}
    return [(b,tag[id(b)]) for b in c.nms([b for b,ids in a if b.confidence>=.001],.70)]


def only(a): return [b for b,_ in a]


def run_score():
    t0=time.monotonic()
    names,gt,dims=c.annotation('B')
    ixs,grp,draws,masks=c.partition(names,gt,'B')
    all_scenes=sorted(set(grp.values()))
    weights=np.vstack([np.ones(len(names),dtype=int),draws,*[masks['fold'+str(i)] for i in range(5)],
                        *[np.array([int(grp[s]!=g) for s in names]) for g in all_scenes]])
    proof=c.read(JOB/'inputs.json')
    meta=c.read(JOB/'native.json')
    assert meta['images']==len(names)==700 and proof['scenes_sha256']==c.sha(c.SCENES)
    assert c.read(JOB/'admission.json')['passed'] and meta['checkpoint_sha']==CKSHA
    assert meta['exported_sha']==c.sha(JOB/'native.json.gz') and meta['query_sha']==c.sha(JOB/'queries.npz')
    with gzip.open(JOB/'native.json.gz','rt') as fp: d=json.load(fp)
    assert d['stems']==names and tuple(d['arms'])==ARMS
    q=np.load(JOB/'queries.npz',allow_pickle=False)
    idx={name:i for i,name in enumerate(names)}
    grid=q['grid']; pools=q['pred']; pos=q['pos']; moves=q['moves']
    assert grid.shape==(700,300) and pools.shape==(700,3,300,16) and moves.shape==(700,2,300,3)
    assert all(len(set(i))==300 for i in grid)
    assert proof['base_pickle_sha256']==c.sha(OLD/'base.pkl')
    with (OLD/'base.pkl').open('rb') as fp: bank,oldp,memo=pickle.load(fp)
    f0raw=c.read(PRIOR['F0'][0])['rows']
    raw={arm:{} for arm in ARMS}
    pre={arm:{} for arm in ARMS}
    single={arm:{} for arm in ARMS}
    pooled={arm:{} for arm in ARMS}
    sig={arm:{} for arm in ARMS}
    s_flat={arm:{} for arm in ARMS}
    view=SimpleNamespace(c=SimpleNamespace(trace=lambda per,ww:c.trace(per,ww,verify=False)),top_predictions=top_predictions)
    tf_only={x:{name:only(bank[x][name]) for name in names} for x in ('R0','D')}
    for n,name in enumerate(names):
        for i,arm in enumerate(ARMS):
            raw[arm][name]=tagged(f0raw[name] if i==0 else d['raw'][n][i],arm)
            p=nms(raw[arm][name]); pre[arm][name]=only(p)
            ids={id(b):tag[0][1] for b,tag in p}
            single[arm][name]=top_predictions(only(p))
            s_flat[arm][name]=[d['flat'][n][i][ids[id(b)]] for b in single[arm][name]]
            if i==0:
                assert only(p)==only(bank['F'][name]) and len(p)==len(bank['F'][name])
                pooled[arm][name]=oldp[name]
                sig[arm][name]=[s.sig(m) for m in memo[name]]
            else:
                pp,m,_=s.pool(view,(p,bank['R0'][name],bank['D'][name]))
                pooled[arm][name]=pp
                sig[arm][name]=[s.sig(z) for z in m]
    stats={}; scores={}; classap={}
    led={}
    for role,st in [('single',single),('pool',pooled)]:
        for arm,pred in st.items():
            k=role+':'+arm
            ax=ledger.eval_exact(gt,pred)
            led[k]=ax
            stats[k]=ax['metrics']
            scores[k],classap[k]=exact_arrays(pred,gt,names,weights)
            assert abs(scores[k][0,0,0]-100*stats[k]['mAP50-95'])<1e-7
            print('SCORE',k,100*stats[k]['mAP50-95'],flush=True)
    assert abs(scores['single:F0'][0,0,0]-42.0728)<=.000055
    assert abs(scores['pool:F0'][0,0,0]-43.30130565)<=1e-7
    deltas={}
    for role in ('single','pool'):
        for x,b in (('Q','F0'),('Q-','F0'),('Q','Q-')):
            kx,kb=f'{role}:{x}',f'{role}:{b}'
            d0=delta_summary(scores[kx]-scores[kb])
            by=classap[kx]-classap[kb]
            fill=np.argsort(-by,kind='stable')[:2]
            d0.update(without_two_largest_gain=float(np.delete(by,fill).mean()),drop_classes=[CLASSES[i] for i in fill])
            deltas[kx+'-'+b]=d0
    short={}
    for arm in ARMS[1:]:
        p0=pooled['F0'];p1=pooled[arm]
        mm={x:min(len(p0[x]),len(p1[x])) for x in names}
        short[arm]=float((c.E.metrics(gt,{x:p1[x][:mm[x]] for x in names})['mAP50-95']-
                         c.E.metrics(gt,{x:p0[x][:mm[x]] for x in names})['mAP50-95'])*100)
    cv={};caps={}
    for arm in ARMS:
        for label,p in [('pre',pre[arm]),('raw',{x:only(raw[arm][x]) for x in names}),
                        ('single',single[arm]),('pool',pooled[arm])]:
            k=f'{label}:{arm}'
            if label in ('single','pool'):
                cv[k]=led[k]['coverage']
                # Formal one-to-one count is recorded separately; capacity shown for raw and NMS.
            else: cv[k],caps[k]=threshold_coverage(p,gt,names)
    for arm in tf_only:
        cv['pre:'+arm],caps['pre:'+arm]=threshold_coverage(tf_only[arm],gt,names)
    ev={}
    for arm in ARMS[1:]:
        new=[];lost=[];other={};follow=[]
        qtp=led['pool:'+arm]['winner']; ftp=led['pool:F0']['winner']
        qst=led['single:'+arm]['winner'];fst=led['single:F0']['winner']
        cmap=cv['pre:'+arm];cbase=cv['pre:F0'];other_r,other_d=cv['pre:R0'],cv['pre:D']
        for t in STRICT:
            shared=other_r[t]|other_d[t]
            add=qtp[t].keys()-ftp[t].keys()
            sub=ftp[t].keys()-qtp[t].keys()
            i_add=add&cmap[t]-(cbase[t]|shared)
            i_sub=sub&cbase[t]-(cmap[t]|shared)
            for name,row in sorted(i_add):
                ca=any(v[0]==arm for v in sig[arm][name][qtp[t][name,row]])
                new.append([name,row,t,ca])
            for name,row in sorted(i_sub):
                cb=any(v[0]=='F' for v in sig['F0'][name][ftp[t][name,row]])
                lost.append([name,row,t,cb])
            # Track original raw availability, lost winners, retained coverage and old geometry, not just net.
            other[str(t)]=dict(pool_rescued=len(add),pool_lost=len(sub),new_native_no_pool_win=len((cmap[t]-(cbase[t]|shared))-qtp[t].keys()),
                      existing_edge_wins=len(add-i_add),lost_old_tp_remaining_box=len(sub&cv['pool:'+arm][t]),
                      single_rescued=len(qst[t].keys()-fst[t].keys()),single_lost=len(fst[t].keys()-qst[t].keys()))
        original=led['single:F0']['winner'][.75]
        for (name,j),k in original.items():
            image=idx[name];g=gt[name][j];qidx=s_flat['F0'][name][k]//12
            b=pools[image,ARMS.index(arm),qidx]
            bb=np.clip(np.r_[b[:2]-b[2:4]/2,b[:2]+b[2:4]/2].astype(float),0.,1.)
            change=iou(bb,g.xyxy) if np.all(bb[2:]>bb[:2]) else 0.
            follow.append([name,j,int(grid[image,qidx]),int(qidx),float(change-iou(single['F0'][name][k].xyxy,g.xyxy)),
                           bool(np.argmax(b[4:])!=np.argmax(pools[image,0,qidx,4:]))])
        def bin_stats(rows):
            z=collections.Counter()
            for im,i,t,_ in rows:
                g=gt[im][i]
                p=min(g.xywh[2:])*1024
                z[SIZES[0] if p<16 else SIZES[1] if p<32 else SIZES[2]]+=1
            return dict(z)
        ev[arm]=dict(independent_gain=len(new),independent_loss=len(lost),independent_scenes=len({grp[x[0]] for x in new}),
                 unique_gained_gt=len({(x[0],x[1]) for x in new}),unique_lost_gt=len({(x[0],x[1]) for x in lost}),
                 new_winner_from_treatment=sum(x[-1] for x in new),moved_to_other_support=len(new)-sum(x[-1] for x in new),
                 independent_gain_by_short_px=bin_stats(new),independent_loss_by_short_px=bin_stats(lost),thresholds=other,
                 single_net_strict=sum(len(qst[t])-len(fst[t]) for t in STRICT),
                 scene_no_same_class_at50=len({grp[st] for st,_ in cmap[.5]-cbase[.5]}),
                 follow_count=len(follow),follow_up=sum(x[4]>0 for x in follow),follow_down=sum(x[4]<0 for x in follow),
                 all_query_top_class_flips=int((pools[:,ARMS.index(arm),:,4:].argmax(-1)!=pools[:,0,:,4:].argmax(-1)).sum()))
        save('ledger_'+arm,dict(independent_new=new,independent_losses=lost,old75_same_query=follow))
    controls=deltas['pool:Q-Q-']
    w=deltas['pool:Q-F0']; ss=deltas['single:Q-F0']
    checks=dict(single=ss['point'][0]>0 and ss['point'][9]+ss['point'][10]>=0,
                pool=w['point'][0]>=.10 and w['ci95'][0][0]>0 and sum(x>0 for x in w['folds'][0])>=4,
                risk=w['mAP10']>0 and w['point'][1]>=-.10 and w['point'][9]+w['point'][10]>=0 and short['Q']>0,
                independent=ev['Q']['single_net_strict']>0 and ev['Q']['independent_gain']>ev['Q']['independent_loss'] and ev['Q']['independent_scenes']>=5,
                reverse=deltas['single:Q-Q-']['point'][0]>0 and controls['point'][0]>0 and controls['ci95'][0][0]>0)
    decision='MATURE_REVIEW_ONLY' if all(checks.values()) else 'STOP'
    ambiguity=not checks['pool'] and w['point'][0]>=.10 and w['ci95'][0][0]<=0
    save('origins_and_formal_matches',{k:{'sources':sig[k],
          'single_flat':s_flat[k],
          'ledgers':{j:{str(t):[[n,x,r] for (n,x),r in a.items()] for t,a in led[j+':'+k]['winner'].items()} for j in ('single','pool')}}
          for k in ARMS})
    save('formal_predictions',{role:{arm:{n:[s.row(b) for b in pp] for n,pp in dd.items()} for arm,dd in d.items()}
                                for role,d in [('single',single),('pool',pooled)]})
    np.savez(JOB/'ap_arrays.npz',**scores)
    c.write(JOB/'report.json',dict(scope='B700 development only',decision=decision,ci_inconclusive=ambiguity,checks=checks,
           metrics=stats,delta=deltas,common_length_delta_pp=short,availability={k:{str(t):len(z) for t,z in v.items()} for k,v in cv.items()},
           max_same_class_match_capacity={k:{str(t):v for t,v in d.items()} for k,d in caps.items()},independent_and_damage=ev,
           sampler=dict(mean_per_query_px=moves[...,0].mean((0,2)).tolist(),offset_absmax=moves[...,1].max((0,2)).tolist(),
                        weight_mean_abs=moves[...,2].mean((0,2)).tolist(),norm_forward_reverse_fp32=pos.mean((0,1)).tolist()),
           score_seconds=time.monotonic()-t0))
    print('DECISION',decision,checks,flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('admit','score')
    (admit if sys.argv[1]=='admit' else run_score)()
