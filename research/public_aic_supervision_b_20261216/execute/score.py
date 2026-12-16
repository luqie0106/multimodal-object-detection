"""Locked E05 B700 AP, support and geometry lineage; never reads H600 or Test1000."""
from pathlib import Path
import time
import collections
import gzip
import hashlib
import importlib.metadata as md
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
R22_SRC=RR/'r22-kiro-20261215'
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
CBASE=RR/'native-g-paired-20261216a/C'
CREF={
    'score-internal.pkl':'afea66fffac1cfd895739bc95b56f0cd5715d889ea595991925dcdede8c6f73d',
    'score.json':'cf345e6174d85c31687cb32dad0a1f2bdd32113228ed9d04b81e1f483fe51d3e',
    'train.json':'322e68dc8462f18a337952469a8bc2fa0444c18666227321995e12ad2cd01a3c',
    'native.json.gz':'68ce95882e4803589a7921f3e04b26cc9ef0a2fa82ee75afb67002bc60f96ea3',
    'queries.npz':'e1b02ace0d0bcfd1d79a18e2a6c8da62f513b03e5e265da653c5190414da857e',
}
STRICT=(.75,.90,.95)
SIZES=('<16','16-32','>=32')
MNAMES=('mAP50-95',)+tuple(f'AP{round(t*100)}' for t in T)


def save(key,data):
    with gzip.open(JOB/(key+'.json.gz'),'wt',compresslevel=1) as f:
        json.dump(data,f,allow_nan=False,ensure_ascii=False,separators=(',',':'))


def admit():
    scorer_environment()
    assert c.sha(c.A)==ASHA and c.sha(c.B)==BSHA
    aa,bb=c.read(c.A),c.read(c.B)
    ga=c.read(c.SCENES)['scene_groups']
    a,b=[{Path(v['file_name']).stem for v in k['images']} for k in (aa,bb)]
    sa,sb=({ga[k] for k in st} for st in (a,b))
    assert len(a)==len(b)==700 and len(sa)==318 and len(sb)==290 and not(a&b) and not(sa&sb)
    assert len(aa['annotations'])==5093 and len(bb['annotations'])==5296
    assert [x['name'] for x in sorted(bb['categories'],key=lambda a:a['id'])]==list(CLASSES)
    assert c.sha(OLD/'base.json')==BASE
    assert c.sha(OLD/'base.pkl')=='3087f9271087fb563f889b8d971fdf484acf441b9d319fc7b16e77ab2223c046'
    f=c.read(R19/'inputs/receipt.json')
    assert f['weights']==CKSHA and f['raw']['B']['sha']==PRIOR['F0'][1] and f['raw']['B']['rows']==209996
    for k,(p,d) in PRIOR.items(): assert c.sha(p)==d,k
    path=FA/'fa/final.pth'
    f=c.read(FA/'fa/run_receipt.json')
    assert f['status']=='passed' and f['attempts'][-1]['final_checkpoint_sha256']==CKSHA
    assert f['attempts'][-1]['data_contract']['train']['sha256']==ASHA
    assert c.sha(path)==CKSHA
    assert c.sha(NP_F0)==NG_F0_GRID and c.sha(RR_Q/'native.json.gz')==NG_F0_ROWS
    assert all(c.sha(CBASE/key)==value for key,value in CREF.items())
    ct=c.read(CBASE/'train.json')
    assert ct['final_checkpoint_sha']=='5e830a678e96aac68f3bb28a74cf5f1d5fe9dbabcc61c85a94759bb12a20bfc8'
    assert ct['sample_payload_sha256']=='a02567333392075f56344cd0817b19707242b770ea56690276b75ee72584c7a2'
    st=path.stat()
    images={k:v for k,v in bb.items() if k!='annotations'};images['annotations']=[]
    c.write(JOB/'B-images.json',images)
    c.write(JOB/'inputs.json',dict(weights_sha256=CKSHA,weights_stat=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns],
                         reference_candidates={k:dg for k,(_,dg) in PRIOR.items()},
                         F0_grid_archive_sha=NG_F0_GRID,F0_rows_archive_sha=NG_F0_ROWS,scenes_sha256=c.sha(c.SCENES),canonical_B_sha256=BSHA,
                         historical_C_receipts=CREF,
                         base_pickle_sha256=c.sha(OLD/'base.pkl'), metadata_sha256=c.sha(JOB/'B-images.json')))
    compare_old_pools()
    print('F0_C_SCORER_IDENTITY_VERIFIED',flush=True)


def scorer_environment():
    prodenv=ROOT/'runs/ops/r45-production-20261207/prodenv'
    assert Path(sys.executable)==prodenv/'bin/python'
    assert np.__version__==md.version('numpy')=='1.26.4'
    assert md.version('ensemble-boxes')=='1.0.11'
    assert Path(np.__file__).is_relative_to(prodenv)
    assert Path(c.W.__file__).is_relative_to(prodenv)
    assert c.sha(Path(c.W.__file__))=='967bc5d3b464aebba1624e60379035f48cd4eaab70681f3e8f02088837cfde47'
    assert c.sha(ROOT/'e05_competition_eval.py')=='22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2'
    assert (c.B==FA/'B.json') and Path(c.__file__)==OLD/'src/clusters.py'
    pins={
        OLD/'src/clusters.py':'8bdc5434914083740df6e766058772a17040cb89521f6e5103d5ab2c24e3005f',
        OLD/'src/single.py':'46481b697bce31316ec2984a5a7f6d3a6c4710091cdf4e118bff45d3dc10c66d',
        OLD/'src/s_pair.py':'cb78a85c3c9f4eebb80cc63fd0988811d5cf66459f26308785f6f73c72e015fb',
        OLD/'src/w3_coverage_ablation.py':'bbb0b50b4842cce636a9b9b70ba6e52dad4c06a449770b2aa61b7feeab76bdd2',
        R22_SRC/'r22.py':'504c311eebdf382b5457b1387f3d33f57c569bb4062c7eee6789a03e2cd996db',
        ROOT/'runs/ops/spatial-edge-20261207/inputs/source/dfine_bootstrap.py':'bd1ea3ae1b662d2c3c9cd127f511a9ace10d5cc6ac4d77a938825659c77eb581',
    }
    assert all(c.sha(p)==h for p,h in pins.items())


class SealedCUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==('numpy._core.numeric','_frombuffer'):
            from numpy.core.numeric import _frombuffer
            return _frombuffer
        if module=='numpy._core' or module.startswith('numpy._core.'):
            raise pickle.UnpicklingError(f'Unapproved pickle global: {module}.{name}')
        return super().find_class(module,name)


def read_sealed_c():
    # A dedicated handle for the exact trusted historical C asset only.
    with (CBASE/'score-internal.pkl').open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
        assert h.hexdigest()==CREF['score-internal.pkl']
        f.seek(0)
        return SealedCUnpickler(f).load()


def compare_old_pools():
    names,gt,_=c.annotation('B')
    assert names==[Path(im['file_name']).stem for im in c.read(c.B)['images']]
    assert list(gt)==names
    a0=c.read(PRIOR['F0'][0])['rows']
    with gzip.open(CBASE/'native.json.gz','rt') as f:
        cd=json.load(f)
    assert cd['stems']==names
    ca=dict(zip(names,cd['raw']))
    with (OLD/'base.pkl').open('rb') as f: bank,oldp,memo=pickle.load(f)
    old=read_sealed_c()
    historical=c.read(CBASE/'score.json')['metrics']
    view=SimpleNamespace(c=SimpleNamespace(trace=lambda per,ww:c.trace(per,ww,verify=False)),top_predictions=top_predictions)
    for arm,raw in (('F0',a0),('C',ca)):
        pp={}; ss={}
        for stem in names:
            stream=nms(tagged(raw[stem],arm))
            ss[stem]=top_predictions(only(stream))
            assert ss[stem]==old[arm]['preds']['single'][stem], (arm,'native rows',stem)
            pred,traced,_=s.pool(view,(stream,bank['R0'][stem],bank['D'][stem]))
            assert pred==old[arm]['preds']['pool'][stem], (arm,'WBF coords/scores/class/tie',stem)
            if arm=='F0':
                assert pred==oldp[stem]
            else:
                assert [s.sig(z) for z in traced]==old[arm]['origins'][stem]
            pp[stem]=pred
        assert c.E.metrics(gt,ss)==historical[arm]['single']
        assert c.E.metrics(gt,pp)==historical[arm]['pool']
    c.write(JOB/'reference-admission.json',dict(passed=True,images=len(names),numpy=np.__version__,
                                   ensemble_boxes=md.version('ensemble-boxes'),
                                   stem_order='canonical B annotation order; within-stem canonical stable row/class ties',
                                   formal_mAP={k:{r:x['mAP50-95'] for r,x in v.items()} for k,v in historical.items()}))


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


def fp_summary(pred,gt,official):
    keys=(.50,*STRICT)
    dup={t:0 for t in keys}
    wins={t:{} for t in keys}
    for t in keys:
        for (n,_), row in official[t].items():
            wins[t].setdefault(n,set()).add(row)
    background=0
    for n, rows in pred.items():
        if not rows: continue
        if gt[n]:
            overlaps=s.matrix(rows,gt[n])
            background+=int(np.sum(overlaps.max(1)<.10))
            same=np.asarray([x.category for x in rows])[:,None] == np.asarray([v.category for v in gt[n]])[None,:]
            best=np.where(same,overlaps,0).max(1)
            for t in keys:
                dup[t]+=sum(int(r) not in wins[t].get(n,()) for r in np.flatnonzero(best>=t))
        else:
            background+=len(rows)
    return dict(background_iou_lt_10=background,duplicate_by_iou={str(t):count for t,count in dup.items()})


def run_score(last):
    t0=time.monotonic()
    scorer_environment()
    assert c.read(JOB/'reference-admission.json')['passed']
    names,gt,dims=c.annotation('B')
    _,grp,draws,masks=c.partition(names,gt,'B')
    assert len(set(grp.values()))==290 and len(draws)==600
    weights=np.vstack([np.ones(len(names),dtype=int),draws,*[masks['fold'+str(i)] for i in range(5)],
                       *[np.array([int(grp[s]!=g) for s in names]) for g in sorted(set(grp.values()))]])
    proof=c.read(JOB/'inputs.json')
    assert proof['scenes_sha256']==c.sha(c.SCENES)
    with (OLD/'base.pkl').open('rb') as fp: bank,oldp,memo=pickle.load(fp)
    assert proof['base_pickle_sha256']==c.sha(OLD/'base.pkl')
    view=SimpleNamespace(c=SimpleNamespace(trace=lambda per,ww:c.trace(per,ww,verify=False)),top_predictions=top_predictions)
    arms=('P-hard',)
    assert proof['historical_C_receipts']==CREF
    assert c.sha(CBASE/'score-internal.pkl')==CREF['score-internal.pkl']
    assert c.sha(CBASE/'score.json')==CREF['score.json']
    result=read_sealed_c()
    assert set(result)=={'F0','C'}
    historical=c.read(CBASE/'score.json')['metrics']
    for a in ('F0','C'):
        assert result[a]['metrics']==historical[a]
        for role in ('single','pool'):
            predictions=result[a]['preds'][role]
            assert list(predictions)==names
            exact=historical[a][role]
            assert abs(result[a]['score'][role][0,0,0]-100*exact['mAP50-95'])<1e-7
    for arm in arms:
        run=JOB/arm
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
            a=tagged(d['raw'][n],arm)
            raw[name]=only(a)
            assert len(raw[name])==len(flats[name])
            p=nms(a)
            pre[name]=only(p)
            ids={id(b):flats[name][tid[0][1]] for b,tid in p}
            single[name]=top_predictions(pre[name])
            s_source[name]=[int(grid[n,ids[id(b)]//12]) for b in single[name]]
            gtgrid[name]=grid[n].tolist()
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
    ct=c.read(CBASE/'train.json')
    gg=c.read(JOB/'P-hard'/'train.json')
    assert ct['order']==gg['order'] and ct['sample_payload_sha256']==gg['sample_payload_sha256'] and ct['arm']=='C' and gg['arm']=='P-hard'
    # C/G were identically frozen before execution. Read C for evaluation
    # after both arms, not for selecting P-hard's phenotype.
    cv_rd={}
    for arm in ('R0','D'):
        cv_rd[arm],_=threshold_coverage({name:only(bank[arm][name]) for name in names},gt,names)
    stats={arm:z['metrics'] for arm,z in result.items()}
    deltas={}
    for role in ('single','pool'):
        z={a:v['score'][role] for a,v in result.items()}
        for x,b in (('C','F0'),('P-hard','F0'),('P-hard','C')):
            d0=delta_summary(z[x]-(np.maximum(z['F0'],z['C']) if b=='best' else z[b]))
            if b!='best':
                by=result[x]['by_class'][role]-result[b]['by_class'][role]
                fill=np.argsort(-by,kind='stable')[:2]
                d0.update(without_two_largest_gain=float(np.delete(by,fill).mean()),drop_classes=[CLASSES[i] for i in fill])
            deltas[f'{role}:{x}-{b}']=d0
        # Best comparator is by the main metric within that draw; AP/mAP10
        # summaries for P-hard−best use the same comparator throughout that draw.
        choose=(z['C'][0,:,0]>z['F0'][0,:,0])[None,:,None]
        deltas[f'{role}:P-hard-best']=delta_summary(z['P-hard']-np.where(choose,z['C'],z['F0']))
    short={};ev={}
    z=result['P-hard']
    for b in ('F0','C'):
        x=result[b]; p0=x['preds']['pool'];p1=z['preds']['pool']
        mm={k:min(len(p0[k]),len(p1[k])) for k in names}
        short[b]=100*float(c.E.metrics(gt,{k:p1[k][:mm[k]] for k in names})['mAP50-95']-
                           c.E.metrics(gt,{k:p0[k][:mm[k]] for k in names})['mAP50-95'])
        new=[];lost=[];thresholds={};rank_events={str(t):{} for t in STRICT};ge={n:set(z['grid'][n]) for n in names};be={n:set(x['grid'][n]) for n in names}
        for t in STRICT:
            old_pool=x['led']['pool']['winner'][t];new_pool=z['led']['pool']['winner'][t]
            old_s=x['led']['single']['winner'][t];new_s=z['led']['single']['winner'][t]
            p_old,p_new=x['rawpre']['pre'][t],z['rawpre']['pre'][t]
            d_old,d_new=x['rawpre']['raw'][t],z['rawpre']['raw'][t]
            other=cv_rd['R0'][t]|cv_rd['D'][t]
            add=new_pool.keys()-old_pool.keys();sub=old_pool.keys()-new_pool.keys()
            a=(add&p_new)-(p_old|other);d=(sub&p_old)-(p_new|other)
            for n,j in sorted(a):
                new.append([n,j,t,any(v[0]=='P-hard' for v in z['origins'][n][new_pool[n,j]])])
            for n,j in sorted(d):
                lost.append([n,j,t,any(v[0]==('F' if b=='F0' else b) for v in x['origins'][n][old_pool[n,j]])])
            snew=new_s.keys()-old_s.keys();slost=old_s.keys()-new_s.keys()
            for label, changes, model, winner in (('gained',add,z,new_pool),('lost',sub,x,old_pool)):
                ranked=[]
                for n,j in sorted(changes):
                    rank=winner[n,j]
                    candidate=model['preds']['pool'][n][rank]
                    ranked.append([n,j,int(rank),float(candidate.confidence),int(candidate.category)])
                rank_events[str(t)][label]=ranked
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
        save('ledger_phard_vs_'+b,dict(new=new,lost=lost,formal_pool_rank_events=rank_events))
        ev[b]['pool_strict_losses_in_first_25_rows']={t:sum(v[2]<25 for v in a['lost']) for t,a in rank_events.items()}
    checks={}
    risk={}
    for b in ('F0','C'):
        w=deltas['pool:P-hard-'+b]
        checks[b]=dict(mAP10_positive=w['mAP10']>0, same_len_pool_positive=short[b]>0)
        risk[b]=dict(pool_delta_AP50=w['point'][1],pool_delta_AP90=w['point'][9],
                     pool_delta_AP95=w['point'][10],pool_delta_AP90_plus_AP95=w['point'][9]+w['point'][10])
    best=deltas['pool:P-hard-best']
    checks['stronger_pool']=dict(delta=best['point'][0]>=.10,ci95_lower=best['ci95'][0][0]>0,
                                positive_folds=sum(v>0 for v in best['folds'][0])>=4)
    checks['single_not_below_C']=dict(delta=deltas['single:P-hard-C']['point'][0]>=0)
    decision='MATURE_REVIEW_ONLY' if all(all(v.values()) for v in checks.values()) else 'STOP'
    false_positive={a:{role:fp_summary(p,gt,r0['led'][role]['winner']) for role,p in r0['preds'].items()}
                    for a,r0 in result.items()}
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
          strict_evidence=ev,risk_report_not_gates=risk,false_positive=false_positive,
          paired_augmented_training_identity=True,acceptance='B700 reused development only',
          capacities={a:{k:{str(t):v for t,v in z['capacities'][k].items()} for k in z['capacities']} for a,z in result.items()},
          coverage={a:{k:{str(t):len(v) for t,v in z['rawpre'][k].items()} for k in z['rawpre']} for a,z in result.items()},
          score_seconds=time.monotonic()-t0))
    print('DECISION',decision,checks,flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('admit','P-hard')
    if sys.argv[1]=='admit': admit()
    else: run_score(sys.argv[1])
