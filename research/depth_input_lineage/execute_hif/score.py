"""Locked E05 B700 AP, support and geometry lineage; never reads H600 or Test1000."""
from pathlib import Path
import time
import collections
import importlib.metadata as md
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
from e05_competition_eval import IOU_THRESHOLDS as T, Box, CLASSES, top_predictions, valid_box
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
RR_Q=RR/'native-q-20261216a'
NP_F0=RR_Q/'queries.npz'
NG_F0_GRID='0b82c616bfae5c4ee53727068fd8bfaa7170576a6dbb3148266fcf04f483f54d'
NG_F0_ROWS='72e155b3b41dd44c52cb70d06d1aa67e75f7d1a323ed8a530ad63f92ae02aa80' 
STRICT=(.75,.90,.95)
SIZES=('<16','16-32','>=32')
MNAMES=('mAP50-95',)+tuple(f'AP{round(t*100)}' for t in T)


def save(key,data):
    with gzip.open(JOB/(key+'.json.gz'),'wt',compresslevel=1) as f:
        json.dump(data,f,allow_nan=False,ensure_ascii=False,separators=(',',':'))


def admit():
    assert (np.__version__,md.version('ensemble-boxes'))==('1.26.4','1.0.11')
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
    assert c.sha(path)==CKSHA and c.sha(OLD/'base.pkl')=='3087f9271087fb563f889b8d971fdf484acf441b9d319fc7b16e77ab2223c046'
    assert c.sha(NP_F0)==NG_F0_GRID and c.sha(RR_Q/'native.json.gz')==NG_F0_ROWS
    st=path.stat()
    images={k:v for k,v in bb.items() if k!='annotations'};images['annotations']=[]
    c.write(JOB/'B-images.json',images)
    c.write(JOB/'inputs.json',dict(weights_sha256=CKSHA,weights_stat=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns],
                         reference_candidates={k:dg for k,(_,dg) in PRIOR.items()},
                         F0_grid_archive_sha=NG_F0_GRID,F0_rows_archive_sha=NG_F0_ROWS,scenes_sha256=c.sha(c.SCENES),canonical_B_sha256=BSHA,
                         base_pickle_sha256=c.sha(OLD/'base.pkl'), metadata_sha256=c.sha(JOB/'B-images.json')))
    names,gt,_=c.annotation('B')
    with (OLD/'base.pkl').open('rb') as fp: bank,old,memo=pickle.load(fp)
    assert set(names)==set(old)==set(bank['F'])
    raw=c.read(PRIOR['F0'][0])['rows']
    for n in names:
        cur=only(nms(tagged(raw[n],'F0')))
        assert cur==only(bank['F'][n]),('historical F0 native .001/NMS70',n)
        boxes,members,_=c.trace([only(bank[a][n]) for a in ('F','R0','D')],(2,4,4),verify=False)
        assert boxes[:100]==old[n],('historical F0 WBF coords/score/order',n)
    m=c.E.metrics(gt,old)['mAP50-95']
    assert abs(100*m-43.30130565)<1e-7
    print('F0_HISTORY_AND_W0_IDENTITY_VERIFIED',len(names),100*m,flush=True)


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


def run_score(last):
    t0=time.monotonic()
    names,gt,dims=c.annotation('B')
    _,grp,draws,masks=c.partition(names,gt,'B')
    assert len(set(grp.values()))==290 and len(draws)==600
    weights=np.vstack([np.ones(len(names),dtype=int),draws,*[masks['fold'+str(i)] for i in range(5)],
                       *[np.array([int(grp[s]!=g) for s in names]) for g in sorted(set(grp.values()))]])
    proof=c.read(JOB/'inputs.json')
    assert proof['scenes_sha256']==c.sha(c.SCENES)
    with (OLD/'base.pkl').open('rb') as fp: bank,oldp,memo=pickle.load(fp)
    assert proof['base_pickle_sha256']==c.sha(OLD/'base.pkl')
    f0raw=c.read(PRIOR['F0'][0])['rows']
    view=SimpleNamespace(c=SimpleNamespace(trace=lambda per,ww:c.trace(per,ww,verify=False)),top_predictions=top_predictions)
    if last=='M':
        arms=('F0','M')
        result=dict()
    else:
        arms=('T',)
        with (JOB/'M'/'score-internal.pkl').open('rb') as fp: result=pickle.load(fp)
        assert set(result)=={'F0','M'}
    refsig={arm:{n: [s.sig(m) for m in memo[n]] for n in names} for arm in arms if arm=='F0'}
    for arm in arms:
        run=JOB/arm
        if arm=='F0':
            _q=NP_F0
            assert c.sha(_q)==proof['F0_grid_archive_sha'] and c.sha(RR_Q/'native.json.gz')==proof['F0_rows_archive_sha']
            with gzip.open(RR_Q/'native.json.gz','rt') as h:
                d=json.load(h)
            assert d['stems']==names and d['arms'][0]=='F0'
            flats={n:d['flat'][i][0] for i,n in enumerate(names)}
            query=np.load(_q,allow_pickle=False)
        else:
            meta=c.read(run/'native.json')
            assert meta['images']==700 and meta['parity_first_8'] and c.read(run/'export-admission.json')['passed']
            assert meta['exported_sha']==c.sha(run/'native.json.gz') and meta['query_sha']==c.sha(run/'queries.npz')
            assert meta['checkpoint_sha']==c.read(run/'train.json')['final_checkpoint_sha']
            with gzip.open(run/'native.json.gz','rt') as h:
                d=json.load(h)
            assert d['stems']==names
            flats={n:d['flat'][i] for i,n in enumerate(names)}
            query=np.load(run/'queries.npz',allow_pickle=False)
        grid=query['grid']
        assert grid.shape==(700,300)
        raw={};pre={};single={};pool={};sig={};gtgrid={};s_source={}
        for n,name in enumerate(names):
            assert len(set(grid[n]))==300
            a=tagged(f0raw[name] if arm=='F0' else d['raw'][n],arm)
            raw[name]=only(a)
            assert len(raw[name])==len(flats[name])
            p=nms(a)
            pre[name]=only(p)
            ids={id(b):flats[name][tid[0][1]] for b,tid in p}
            single[name]=top_predictions(pre[name])
            s_source[name]=[int(grid[n,ids[id(b)]//12]) for b in single[name]]
            gtgrid[name]=grid[n].tolist()
            if arm=='F0':
                assert only(p)==only(bank['F'][name])
                pool[name]=oldp[name];sig[name]=refsig[arm][name]
            else:
                pp,m,_=s.pool(view,(p,bank['R0'][name],bank['D'][name]))
                pool[name]=pp;sig[name]=[s.sig(z) for z in m]
        preds={'single':single,'pool':pool}
        led={role:ledger.eval_exact(gt,p) for role,p in preds.items()}
        stats={role:led[role]['metrics'] for role in led}
        arr={};kt={}
        for role,p in preds.items():
            arr[role],kt[role]=exact_arrays(p,gt,names,weights)
            assert abs(arr[role][0,0,0]-100*stats[role]['mAP50-95'])<1e-7
            print('FORMAL',last,arm,role,100*stats[role]['mAP50-95'],flush=True)
        coverage={};capacity={}
        for tag,pp in [('raw',raw),('pre',pre),('single',single),('pool',pool)]:
            coverage[tag],capacity[tag]=threshold_coverage(pp,gt,names)
        result[arm]=dict(preds=preds,origins=sig,led=led,metrics=stats,score=arr,by_class=kt,rawpre=coverage,
                         capacities=capacity,grid=gtgrid,single_grid=s_source)
        del d,raw,pre
    assert abs(result['F0']['score']['single'][0,0,0]-42.0728)<.000055
    assert abs(result['F0']['score']['pool'][0,0,0]-43.30130565)<1e-7
    if last=='M':
        out=JOB/'M'
        with (out/'score-internal.pkl').open('wb') as fp: pickle.dump(result,fp,protocol=5)
        c.write(out/'score.json',dict(arm='M',metrics={k:result[k]['metrics'] for k in result},
                                     native_baseline_parity=True,stage_complete=True,seconds=time.monotonic()-t0))
        return
    ct=c.read(JOB/'M'/'train.json')
    gg=c.read(JOB/'T'/'train.json')
    assert ct['depth_mask_sha256']==gg['depth_mask_sha256'] and ct['formats']==gg['formats'] and ct['order']==gg['order'] and ct['sample_payload_sha256']==gg['sample_payload_sha256'] and ct['arm']=='M' and gg['arm']=='T'
    # C/G were identically frozen before execution. Read C for evaluation
    # after both arms, not for selecting G's phenotype.
    cv_rd={}
    for arm in ('R0','D'):
        cv_rd[arm],_=threshold_coverage({name:only(bank[arm][name]) for name in names},gt,names)
    stats={arm:z['metrics'] for arm,z in result.items()}
    deltas={}
    for role in ('single','pool'):
        z={a:v['score'][role] for a,v in result.items()}
        for x,b in (('M','F0'),('T','F0'),('T','M'),('T','best')):
            d0=delta_summary(z[x]-(np.maximum(z['F0'],z['M']) if b=='best' else z[b]))
            if b!='best':
                by=result[x]['by_class'][role]-result[b]['by_class'][role]
                fill=np.argsort(-by,kind='stable')[:2]
                d0.update(without_two_largest_gain=float(np.delete(by,fill).mean()),drop_classes=[CLASSES[i] for i in fill])
            deltas[f'{role}:{x}-{b}']=d0
        # Best comparator is by the main metric within that draw; AP/mAP10
        # summaries for G−best use the same comparator throughout that draw.
        choose=(z['M'][0,:,0]>z['F0'][0,:,0])[None,:,None]
        deltas[f'{role}:T-best']=delta_summary(z['T']-np.where(choose,z['M'],z['F0']))
    short={};ev={}
    z=result['T']
    for b in ('F0','M'):
        x=result[b]; p0=x['preds']['pool'];p1=z['preds']['pool']
        mm={k:min(len(p0[k]),len(p1[k])) for k in names}
        short[b]=100*float(c.E.metrics(gt,{k:p1[k][:mm[k]] for k in names})['mAP50-95']-
                           c.E.metrics(gt,{k:p0[k][:mm[k]] for k in names})['mAP50-95'])
        new=[];lost=[];thresholds={};no0={};ge={n:set(z['grid'][n]) for n in names};be={n:set(x['grid'][n]) for n in names}
        for t in STRICT:
            old_pool=x['led']['pool']['winner'][t];new_pool=z['led']['pool']['winner'][t]
            old_s=x['led']['single']['winner'][t];new_s=z['led']['single']['winner'][t]
            p_old,p_new=x['rawpre']['pre'][t],z['rawpre']['pre'][t]
            d_old,d_new=x['rawpre']['raw'][t],z['rawpre']['raw'][t]
            other=cv_rd['R0'][t]|cv_rd['D'][t]
            add=new_pool.keys()-old_pool.keys();sub=old_pool.keys()-new_pool.keys()
            a=(add&p_new)-(p_old|other);d=(sub&p_old)-(p_new|other)
            for n,j in sorted(a):
                new.append([n,j,t,any(v[0]=='T' for v in z['origins'][n][new_pool[n,j]])])
            for n,j in sorted(d):
                lost.append([n,j,t,any(v[0]==('F' if b=='F0' else b) for v in x['origins'][n][old_pool[n,j]])])
            snew=new_s.keys()-old_s.keys();slost=old_s.keys()-new_s.keys()
            enter=[(n,j) for n,j in snew if z['single_grid'][n][new_s[n,j]] not in be[n]]
            exit_=[(n,j) for n,j in slost if x['single_grid'][n][old_s[n,j]] not in ge[n]]
            thresholds[str(t)]=dict(new_single=len(snew),lost_single=len(slost),new_pool=len(add),lost_pool=len(sub),
                      existing_edge_wins=len(add-a),new_native_no_pool_win=len((p_new-(p_old|other))-new_pool.keys()),
                      lost_old_tp_remaining_box=len(sub&z['rawpre']['pool'][t]),
                      incoming_new_grid=len(enter),incoming_grid_no_old_native_edge=sum(k not in d_old for k in enter),
                      incoming_same_grid=len(snew)-len(enter),outgoing_lost_grid=len(exit_),
                      outgoing_grid_no_new_native_edge=sum(k not in d_new for k in exit_),outgoing_same_grid=len(slost)-len(exit_))
        def sizes(data):
            q=collections.Counter()
            for n,i,t,_ in data:
                p=min(gt[n][i].xywh[2:])*1024
                q[SIZES[0] if p<16 else SIZES[1] if p<32 else SIZES[2]]+=1
            return dict(q)
        ev[b]=dict(gain=len(new),loss=len(lost),new_scenes=len({grp[n] for n,_,_,_ in new}),
                   unique_gain=len({(n,k) for n,k,_,_ in new}),unique_lost=len({(n,k) for n,k,_,_ in lost}),
                   from_changed_family=sum(v[-1] for v in new),other_cluster_gain=sum(not v[-1] for v in new),
                   gain_size=sizes(new),loss_size=sizes(lost),thresholds=thresholds,
                   single_net_strict=sum(v['new_single']-v['lost_single'] for v in thresholds.values()),
                   incoming_top300=sum(len(ge[n]-be[n]) for n in names),outgoing_top300=sum(len(be[n]-ge[n]) for n in names),
                   no_old_at50_scenes=len({grp[n] for n,_ in z['rawpre']['pre'][.50]-x['rawpre']['pre'][.50]}))
        save('ledger_T_vs_'+b,dict(new=new,lost=lost))
    best=deltas['pool:T-best']
    checks=dict(point=best['point'][0]>=.10,ci95=best['ci95'][0][0]>0,positive_folds=sum(v>0 for v in best['folds'][0])>=4)
    decision='MATURE_REVIEW_ONLY' if all(checks.values()) else 'STOP'
    mt,tt=(c.read(JOB/a/'native.json') for a in ('M','T'))
    assert mt['by_image_format']==tt['by_image_format'] and mt['by_image_depth_validity']==tt['by_image_depth_validity']
    depth_risk={}
    buckets=collections.defaultdict(list)
    for n,k in tt['by_image_format'].items():
        v=tt['by_image_depth_validity'][n]
        buckets[k if k!='PNG/16/0' else ('PNG16_zero' if v==0 else 'PNG16_low' if v<.5 else 'PNG16_ge_half')].append(n)
    for tag,items in buckets.items():
        q=set(items); risk={}
        for b in ('F0','M'):
            checks_i={}
            for role in ('single','pool'):
                for t in STRICT:
                    new=result['T']['led'][role]['winner'][t].keys()-result[b]['led'][role]['winner'][t].keys()
                    old=result[b]['led'][role]['winner'][t].keys()-result['T']['led'][role]['winner'][t].keys()
                    checks_i[role+':'+str(t)]=[sum(n in q for n,j in new),sum(n in q for n,j in old)]
            risk[b]=checks_i
        depth_risk[tag]=dict(images=len(items),formal_rescues_and_damage=risk)
    ap={}
    for a,r0 in result.items():
        for k in ('single','pool'): ap[f'{k}:{a}']=r0['score'][k]
    np.savez(JOB/'ap_arrays.npz',**ap)
    save('full_formal_predictions',{a:{k:{n:[s.row(b) for b in seq] for n,seq in vals.items()}
                   for k,vals in r0['preds'].items()} for a,r0 in result.items()})
    save('full_lineage',{a:{'source':r0['origins'],'grid':r0['grid'],'single_grid':r0['single_grid'],
                    'ledgers':{j:{str(t):[[n,x,k] for (n,x),k in v.items()] for t,v in r0['led'][j]['winner'].items()}
                                      for j in ('single','pool')}} for a,r0 in result.items()})
    c.write(JOB/'report.json',dict(decision=decision,checks=checks,metrics=stats,deltas=deltas,common_length_delta_pp=short,
          strict_evidence=ev,depth_risk=depth_risk,paired_augmented_training_identity=True,acceptance='B700 reused development only',
          capacities={a:{k:{str(t):v for t,v in z['capacities'][k].items()} for k in z['capacities']} for a,z in result.items()},
          coverage={a:{k:{str(t):len(v) for t,v in z['rawpre'][k].items()} for k in z['rawpre']} for a,z in result.items()},
          score_seconds=time.monotonic()-t0))
    print('DECISION',decision,checks,flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('admit','M','T')
    if sys.argv[1]=='admit': admit()
    else: run_score(sys.argv[1])
