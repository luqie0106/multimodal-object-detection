"""P0 B700 exact AP over three fixed G arms and three fully reclustered D arms."""
import collections
import gzip
import hashlib
import json
import os
import pickle
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np

JOB=Path(__file__).resolve().parent.parent
ROOT=Path.cwd().resolve()
RR=ROOT/'runs/research'
OLD=RR/'rf2-a-to-f-20261216a'
R20=RR/'r20-lgf-20261215a'
sys.path[:0]=[str(OLD/'src'), str(ROOT), str(RR/'r22-kiro-20261215')]
import clusters as c
import r22 as r
import w3_coverage_ablation as l
import s_pair as s_pair
from e05_competition_eval import Box, CLASSES, IOU_THRESHOLDS as T, top_predictions, valid_box
l.Counter=collections.Counter
assert os.environ['CUDA_VISIBLE_DEVICES']==''
BK='2ea4b137e98f3bacb31831c8dc7b724eb4994cab6725de35d21ac9c66344547c'
BSHA='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
ASHA='69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665'
CKSHA='debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0'
REF=(43.301306,35.028480)
OFFSETS=(0,8,16)
S_NAMES=('mAP50-95',)+tuple(f'AP{round(t*100)}' for t in T)


def receipt_files():
    assert c.sha(OLD/'base.json')==BK
    assert c.sha(c.A)==ASHA and c.sha(c.B)==BSHA
    bas=c.read(OLD/'base.json')
    assert abs(100*bas['pool']['mAP50-95']-REF[0])<=1e-5
    assert abs(100*bas['single']['mAP50-95']-REF[1])<=1e-5 and bas['rows']==207948
    for k,p,d in [('F',c.FA['B'],'75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc'),
                  ('R0',R20/'R/B.json.gz','a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7'),
                  ('D',R20/'D/B.json.gz','51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0')]:
        p0,d0=bas['sources'][k]
        assert Path(p0).resolve()==p.resolve() and d0==d and c.sha(p)==d
    sg=c.read(c.SCENES)['scene_groups']
    a,b=(c.image_set(x) for x in (c.A,c.B))
    a_scene,b_scene={sg[x] for x in a},{sg[x] for x in b}
    assert len(a)==len(b)==700 and not (a&b) and not(a_scene&b_scene)
    assert len(a_scene)==318 and len(b_scene)==290
    ck=R20/'R/last.ckpt'
    assert c.sha(ck)==CKSHA
    st=ck.stat()
    c.write(JOB/'inputs.json',dict(verified=True, Asha=ASHA,Bsha=BSHA,base=BK, checkpoint_sha256=CKSHA,
            stat=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns], bank_sha={k:d for k,(_,d) in bas['sources'].items()},
            base_pickle_sha256=c.sha(OLD/'base.pkl')))


def save(name,obj):
    with gzip.open(JOB/(name+'.json.gz'),'wt',compresslevel=1) as f:
        json.dump(obj,f,allow_nan=False,separators=(',',':'),default=lambda a:a.tolist())


def offset_xyxy(axis,t):
    return np.array([t,0,t,0] if axis==0 else [0,t,0,t], dtype=np.float64)


def normalized_views(data, dims, t, lab):
    H,W,h,w,axis=dims
    scale=np.array([w,h,w,h],dtype=np.float64)
    q=np.clip((data[:,:4]-offset_xyxy(axis,t).astype(np.float32))/scale,0.,1.)
    tagged=[]
    for j,(xyxy,p,k) in enumerate(zip(q,data[:,4],data[:,5])):
        if int(k)==len(CLASSES) or p<.001 or not (xyxy[2:]>xyxy[:2]).all():
            continue
        b=c.box_at(Box(int(k),(),float(p)),xyxy)
        assert valid_box(b)
        tagged.append((b,((lab,j),)))
    return nms_tagged(tagged)


def nms_tagged(rows):
    ident={id(b):lineage for b,lineage in rows}
    return [(b,ident[id(b)]) for b in c.nms([b for b,_ in rows if b.confidence>=.001],.70)]


def inner(b, dims):
    _,_,h,w,axis=dims
    x,y,u,v=np.asarray(b.xyxy)*[w,h,w,h]
    if axis==0:
        return x>=32 and u<=w-48 and y>=32 and v<=h-32
    return x>=32 and u<=w-32 and y>=32 and v<=h-48


def ap_resamples(pred,truth,names,weights):
    prep=r.A.Prepared(pred,truth,names)
    per=[]
    for k in range(len(CLASSES)):
        order=np.argsort(-prep.conf[k],kind='stable')
        hits=np.asarray(prep.flag[k])[:,order]
        flat=np.nonzero(hits)[1]
        per.append(r.paired(weights,weights@prep.gt[:,k],prep.img[k][order],flat,np.r_[0,hits.sum(1).cumsum()]))
    def stack(inds):
        arr=np.array(per)[list(inds)].mean(0)
        return np.c_[arr.mean(1),arr]
    return np.stack([stack(range(len(CLASSES))),stack(i for i in range(len(CLASSES)) if i not in (7,11))])


def compact_ap(delta):
    ci=np.quantile(delta[0,1:601], [.025,.975],axis=0)
    return dict(mAP10=float(delta[1,0,0]), metric_names=S_NAMES,
                point=delta[0,0].tolist(), ci95=ci.T.tolist(), folds=delta[0,601:606].T.tolist())


def cmp_led(base,new,cg):
    out={}
    for t in T:
        a,b=base['winner'][t],new['winner'][t]
        lost=a.keys()-b.keys()
        gained=b.keys()-a.keys()
        out[f'{t:.2f}']=dict(base=len(a),new=len(b),rescue=len(gained),loss=len(lost),
                            lost_rate=len(lost)/max(1,len(a)), same_gt_new_winner_row=sum(i in b and a[i]!=b[i] for i in a),
                            rescue_by_class=dict(collections.Counter(CLASSES[cg[st][i].category] for st,i in gained)),
                            loss_by_class=dict(collections.Counter(CLASSES[cg[st][i].category] for st,i in lost)),
                            gained_ids=sorted(gained),lost_ids=sorted(lost))
    return out


def geom(b,ms,delta):
    q=sum((f*delta.get(ids[0][1],0) for k,f,x,ids in ms if k==1),start=0)
    if not np.any(q!=0):
        return b
    pos=np.clip(np.asarray(b.xyxy)+q/sum(f for k,f,x,ids in ms),0.,1.)
    return c.box_at(b,pos)


def phase_scores():
    t0=time.monotonic()
    assert c.read(JOB/'admission.json')['passed']
    validated=c.read(JOB/'inputs.json')
    assert validated['verified'] and c.sha(OLD/'base.pkl')==validated['base_pickle_sha256']
    names,truth,_=c.annotation('B')
    assert len(names)==700 and sum(map(len,truth.values()))==5296
    _,group,draws,masks=c.partition(names,truth,'B')
    weights=np.vstack([np.ones(len(names),dtype=int),draws,*[masks['fold'+str(j)] for j in range(5)]])
    with (OLD/'base.pkl').open('rb') as fp:
        bank,P,base_mem=pickle.load(fp)
    assert set(bank)=={'F','R0','D'} and set(P)==set(names) and set(base_mem)==set(names)
    z=np.load(JOB/'native.npz',allow_pickle=False)
    receipt=c.read(JOB/'native.json')
    assert c.sha(JOB/'native.npz')==receipt['sha256'] and receipt['checkpoint_sha256']==CKSHA
    assert tuple(z['views'])==OFFSETS and z['raw'].shape==(700,3,300,6)
    stems=list(z['stem']); dims=dict(zip(stems,z['affine'].tolist()))
    oldgt=c.read(c.B)
    shape={Path(i['file_name']).stem:(i['height'],i['width']) for i in oldgt['images']}
    assert len(set(stems))==700 and set(stems)==set(names)
    assert all(tuple(dims[x][:2])==shape[x] and dims[x][-1]==hashlib.sha256(x.encode()).digest()[0]&1 for x in stems)
    r0={x:top_predictions([b for b,_ in bank['R0'][x]]) for x in names}
    base0=c.E.metrics(truth,r0)
    assert abs(100*base0['mAP50-95']-REF[1])<=1e-5
    pred={'P':P,**{f'{lab}{j}':{} for lab in ('G','D','Z','R') for j in OFFSETS}}
    cluster_origins={k:{} for k in ('P','D0','D8','D16')}
    pair_table={}
    flow={}
    scale_by_stem={x:np.tile(np.array(dims[x][2:4][::-1],dtype=float),2) for x in names}
    subc=SimpleNamespace(trace=lambda per,w: c.trace(per,w,verify=False))
    cf=SimpleNamespace(c=subc,top_predictions=top_predictions)
    for x,rc in zip(stems,z['raw']):
        L,R,C=bank['F'][x],bank['R0'][x],bank['D'][x]
        assert len(P[x])==len(base_mem[x])
        cluster_origins['P'][x]=[s_pair.sig(m) for m in base_mem[x]]
        anchors=[(b,ids) for b,ids in R if inner(b,dims[x])]
        donors=[normalized_views(rows,dims[x],j,f'T{j}') for j,rows in zip(OFFSETS,rc)]
        table=[]
        for j,db in zip(OFFSETS,donors):
            A,B,link,_=s_pair.link(anchors,[(b,ids) for b,ids in db if inner(b,dims[x])])
            table.append({A[i][1][0][1]:(B[k][1][0][1], (np.asarray(B[k][0].xyxy)-A[i][0].xyxy)*0.5)
                          for i,k in link.items()})
            pred[f'Z{j}'][x]=top_predictions([b for b,_ in db])
        common=set.intersection(*(set(m) for m in table))
        pair_table[x]={j:[[a,k,d.tolist(),a in common] for a,(k,d) in m.items()]
                       for j,m in zip(OFFSETS,table)}
        flow[x]={}
        for j,dmap in zip(OFFSETS,table):
            gp={i:dmap[i][1] for i in common}
            g=[geom(b,m,gp) for b,m in zip(P[x],base_mem[x])]
            assert top_predictions(g)==g and all(a.category==b.category and a.confidence==b.confidence for a,b in zip(P[x],g))
            pred[f'G{j}'][x]=g
            fullr=nms_tagged([(c.box_at(b,np.asarray(b.xyxy)+dmap[ids[0][1]][1])
                               if ids[0][1] in dmap else b,ids) for b,ids in R])
            assert {ids for _,ids in fullr}<={ids for _,ids in R}
            pp,mem,_=s_pair.pool(cf,(L,fullr,C))
            pred[f'D{j}'][x]=pp
            pred[f'R{j}'][x]=top_predictions([b for b,_ in fullr])
            zz=[s_pair.sig(m) for m in mem]
            cluster_origins[f'D{j}'][x]=zz
            v=set(zz)
            prev=set(cluster_origins['P'][x])
            flow[x][j]=dict(common_anchors=len(common),d_anchors=len(dmap),src_nms_drop=len(R)-len(fullr),
                           added_seat_signatures=len(v-prev),removed_seat_signatures=len(prev-v),
                           g_rows=sum(a.xyxy!=b.xyxy for a,b in zip(P[x],g)),
                           g_delta_input_px=[(float(np.mean(np.abs((np.asarray(a.xyxy)-b.xyxy)*scale_by_stem[x]))))
                                             for a,b in zip(P[x],g) if a.xyxy!=b.xyxy])
    save('pairs',pair_table)
    save('flow',flow)
    # E05 stable global ties must follow the frozen canonical B annotation order.
    pred={arm:{stem:rows[stem] for stem in names} for arm,rows in pred.items()}
    keys=['P','G0','G8','G16','D0','D8','D16']
    led={}; arrays={}; full={}
    for k in keys+['Z0','Z8','Z16']:
        ax=l.eval_exact(truth,pred[k])
        full[k]=ax['metrics']
        led[k]=ax
        if k in keys:
            arrays[k]=ap_resamples(pred[k],truth,names,weights)
            assert abs(100*full[k]['mAP50-95']-arrays[k][0,0,0])<1e-7
        print('SCORE',k,full[k]['mAP50-95']*100,flush=True)
    assert abs(100*full['P']['mAP50-95']-REF[0])<=1e-5
    full.update({f'R{j}':c.E.metrics(truth,pred[f'R{j}']) for j in OFFSETS})
    full['R-native']=base0
    # Z uses only independently matched .50 GT and the fixed common interior of all four boxes.
    by_image=[]
    zrows={}
    overlap=collections.Counter()
    for stem in names:
        nums=[]
        for i,g in enumerate(truth[stem]):
            identity=(stem,i)
            ids=[led[f'Z{j}']['winner'][.5].get(identity) for j in OFFSETS]
            overlap[''.join('0' if u is None else '1' for u in ids)]+=1
            if None in ids or not inner(g,dims[stem]):
                continue
            boxes=[pred[f'Z{j}'][stem][ii] for j,ii in zip(OFFSETS,ids)]
            if not all(inner(b,dims[stem]) for b in boxes):
                continue
            p=np.array([b.xyxy for b in boxes])*scale_by_stem[stem]
            d08=float(np.mean(np.abs(p[0]-p[1])))
            d816=float(np.mean(np.abs(p[1]-p[2])))
            d016=float(np.mean(np.abs(p[0]-p[2])))
            zz=(d08+d816)/2-d016
            zrows.setdefault(stem,[]).append([i,ids,d08,d816,d016,zz])
            nums.append(zz)
        by_image.append((sum(nums),len(nums)))
    summ=weights@np.array(by_image)
    zi=np.divide(summ[:,0],summ[:,1],out=np.zeros(len(summ)),where=summ[:,1]>0)
    supported=int(summ[0,1]); zg=len({group[st] for st in zrows})
    zci=np.quantile(zi[1:601],[.025,.975])
    zpass=bool(supported>=500 and zg>=100 and zi[0]>=.10 and zci[0]>0)
    damage={k:cmp_led(led['P'],led[k],truth) for k in keys if k!='P'}
    gchanges=len({group[st] for v in damage['G8'].values() for x in (v['gained_ids'],v['lost_ids']) for st,_ in x})
    def diff(k,u):
        return arrays[k]-arrays[u]
    def safe(k):
        return max(damage[k][t]['lost_rate'] for t in ('0.90','0.95'))<=.05
    gp=diff('G8','P')[0,0]
    G=dict(point=bool(gp[0]>=.05), strict=bool(gp[9]+gp[10]>0),
           controls=bool(all(diff('G8',f'G{j}')[0,0,0]>0 for j in (0,16))), damage=safe('G8'), scenes=gchanges>=30)
    delta=diff('D8','P')
    dx=delta[0,0]
    dc=np.quantile(delta[0,1:601,0],[.025,.975])
    D=dict(point=bool(dx[0]>=.10),ci=bool(dc[0]>0),five_folds=int((delta[0,601:,0]>0).sum())>=4,
           mAP10=bool(delta[1,0,0]>0),ap50=bool(dx[1]>=-.10),ap95=bool(dx[10]>=-.10),
           strict=bool(dx[9]+dx[10]>0),damage=safe('D8'))
    p1_ok=bool(not all(D.values()) and zpass and all(G.values()) and dx[1]>=-.25 and dx[10]>=-.25)
    dcontrol=all(np.quantile(diff('D8',f'D{j}')[0,1:601,0],.025)>0 for j in (0,16))
    decision='INFERENCE_REVIEW' if all(D.values()) else 'P1_REVIEW_ONLY' if p1_ok else 'STOP'
    comparison={f'{k}-{u}':compact_ap(diff(k,u)) for k,u in
                [(x,'P') for x in keys[1:]]+[('D8','D0'),('D8','D16'),('G8','G0'),('G8','G16')]}
    save('cluster_origins',cluster_origins)
    save('predictions',{k:{stem:[s_pair.row(b) for b in bs] for stem,bs in d.items()} for k,d in pred.items()})
    save('winner',{k:{str(t):[[st,i,j] for (st,i),j in m.items()] for t,m in vv['winner'].items()}
                   for k,vv in led.items()})
    save('damage',damage)
    save('Z-object-ledger',zrows)
    np.savez(JOB/'ap_arrays.npz',**arrays)
    c.write(JOB/'report.json',dict(decision=decision, scope='B700 development only', z=dict(pass_=zpass,
            matched_gt=supported, scenes=zg, mean_px=float(zi[0]), ci95_px=zci.tolist(),
            folds_px=zi[601:].tolist(), all_gt_coverage=overlap), g=dict(checks=G, changed_scenes=gchanges),
            d=dict(checks=D, positive_folds=int((delta[0,601:,0]>0).sum()), d8_control_lower_bounds_positive=bool(dcontrol),
                   may_describe_phase_association=bool(all(D.values()) and zpass and all(G.values()) and dcontrol),
                   permits_only_p1_proposal=p1_ok), metrics=full, comparison=comparison,
            timings=dict(score_wall_s=time.monotonic()-t0)))
    print('DECISION',decision,G,D,p1_ok,flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('admit','score')
    (receipt_files if sys.argv[1]=='admit' else phase_scores)()
