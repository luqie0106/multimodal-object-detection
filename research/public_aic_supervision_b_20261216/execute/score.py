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


def admit_inputs():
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


def scorer_environment(historical=False):
    exe=(ROOT/'.r45-envs/ltdetr/bin/python' if historical
         else ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python')
    npver,wbfver,sha=(('2.2.6','1.0.9','6189c54cf9582d1f7afadcb1ceb751c39e86e8e2ae7a35b7f0f44db1c2fe4efb') if historical
                        else ('1.26.4','1.0.11','967bc5d3b464aebba1624e60379035f48cd4eaab70681f3e8f02088837cfde47'))
    assert Path(sys.executable)==exe
    assert np.__version__==md.version('numpy')==npver
    assert md.version('ensemble-boxes')==wbfver
    assert c.sha(Path(c.W.__file__))==sha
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
    return dict(executable=str(exe),numpy=npver,ensemble_boxes=wbfver,wbf_sha256=sha,
                e05_sha256='22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2')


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
        return (pickle.load(f) if np.__version__=='2.2.6' else SealedCUnpickler(f).load())


def read_inputs():
    proof=c.read(JOB/'inputs.json')
    assert proof['scenes_sha256']==c.sha(c.SCENES)
    assert proof['historical_C_receipts']==CREF and c.sha(c.B)==BSHA
    assert proof['base_pickle_sha256']==c.sha(OLD/'base.pkl')
    for k,(p,d) in PRIOR.items():
        assert proof['reference_candidates'][k]==d and c.sha(p)==d
    names,gt,_=c.annotation('B')
    assert names==[Path(im['file_name']).stem for im in c.read(c.B)['images']]
    assert len(names)==len(set(names))==700 and list(gt)==names
    with (OLD/'base.pkl').open('rb') as f:
        bank,oldp,memo=pickle.load(f)
    assert set(oldp)==set(memo)==set(names)
    assert all(set(bank[a])==set(names) for a in ('F','R0','D'))
    return names,gt,bank,oldp,memo


def raw_data(arm,names):
    if arm=='F0':
        assert c.sha(NP_F0)==NG_F0_GRID and c.sha(RR_Q/'native.json.gz')==NG_F0_ROWS
        with gzip.open(RR_Q/'native.json.gz','rt') as h: d=json.load(h)
        assert d['stems']==names and d['arms'][0]=='F0'
        flat=[p[0] for p in d['flat']]
        raw=c.read(PRIOR['F0'][0])['rows']
        assert set(raw)==set(names)
        return [raw[n] for n in names],flat,read_grid(NP_F0)
    if arm=='C':
        rr=CBASE
        assert c.sha(rr/'native.json.gz')==CREF['native.json.gz'] and c.sha(rr/'queries.npz')==CREF['queries.npz']
        receipt=c.read(rr/'native.json')
        assert receipt['exported_sha']==CREF['native.json.gz'] and receipt['query_sha']==CREF['queries.npz']
        assert receipt['checkpoint_sha']==c.read(rr/'train.json')['final_checkpoint_sha']
        assert receipt['images']==700 and receipt['parity_first_8']
    else:
        assert arm=='P-hard'
        rr=JOB/arm
        meta=c.read(rr/'native.json')
        assert meta['images']==700 and meta['parity_first_8'] and c.read(rr/'export-admission.json')['passed']
        assert meta['exported_sha']==c.sha(rr/'native.json.gz') and meta['query_sha']==c.sha(rr/'queries.npz')
        assert meta['checkpoint_sha']==c.read(rr/'train.json')['final_checkpoint_sha']
    with gzip.open(rr/'native.json.gz','rt') as h: d=json.load(h)
    assert d['stems']==names
    return d['raw'],d['flat'],read_grid(rr/'queries.npz')


def read_grid(asset):
    with np.load(asset,allow_pickle=False) as z:
        g=z['grid']
    assert g.shape==(700,300)
    return g


def replay(arm,names,gt,bank):
    rows,flat,grid=raw_data(arm,names)
    assert len(rows)==len(flat)==len(grid)==700
    v=SimpleNamespace(c=SimpleNamespace(trace=lambda per,ww:c.trace(per,ww,verify=False)),top_predictions=top_predictions)
    raw={};pre={};single={};pool={};sig={};gtgrid={};s_source={}
    for n,name in enumerate(names):
        assert len(set(grid[n]))==300
        a=tagged(rows[n],arm)
        raw[name]=only(a)
        assert len(a)==len(flat[n]) and len(set(flat[n]))==len(flat[n])
        assert all(0<=i<3600 and b.category==i%12 for b,i in zip(raw[name],flat[n]))
        p=nms(a)
        pre[name]=only(p)
        ids={id(b):flat[n][tid[0][1]] for b,tid in p}
        single[name]=top_predictions(pre[name])
        s_source[name]=[int(grid[n,ids[id(b)]//12]) for b in single[name]]
        gtgrid[name]=grid[n].tolist()
        pp,m,_=s.pool(v,(p,bank['R0'][name],bank['D'][name]))
        pool[name]=pp;sig[name]=[s.sig(z) for z in m]
    return dict(preds={'single':single,'pool':pool},origins=sig,raw=raw,pre=pre,grid=gtgrid,single_grid=s_source)


def historical():
    t0=time.monotonic()
    env=scorer_environment(True)
    admit_inputs()
    names,gt,bank,_,_=read_inputs()
    old=read_sealed_c()
    reports=c.read(CBASE/'score.json')['metrics']
    obj=replay('C',names,gt,bank)
    assert old['C']['metrics']==reports['C']
    for n in names:
        for role in ('single','pool'):
            assert obj['preds'][role][n]==old['C']['preds'][role][n],('C historical',role,n)
        assert obj['origins'][n]==old['C']['origins'][n],('C historical lineage',n)
        assert obj['grid'][n]==old['C']['grid'][n] and obj['single_grid'][n]==old['C']['single_grid'][n]
    for role in ('single','pool'):
        assert c.E.metrics(gt,obj['preds'][role])==reports['C'][role],role
    c.write(JOB/'historical-C-proof.json',dict(passed=True,images=len(names),rows_exact=True,origins_exact=True,
            metrics_exact=True,environment=env,cache_identity=CREF,metrics=reports['C'],wall_seconds=time.monotonic()-t0))
    print('HISTORICAL_C_700_EXACT',flush=True)


def paired_setup(names,gt):
    _,grp,draws,masks=c.partition(names,gt,'B')
    assert len(set(grp.values()))==290 and len(draws)==600
    w=np.vstack([np.ones(len(names),dtype=int),draws,*[masks['fold'+str(i)] for i in range(5)],
                *[np.array([int(grp[s]!=g) for s in names]) for g in sorted(set(grp.values()))]])
    h=hashlib.sha256()
    h.update(json.dumps(names,ensure_ascii=True,separators=(',',':')).encode('ascii'))
    h.update(w.astype('<i8').tobytes(order='C'))
    assert w.shape==(896,700)
    return grp,w,h.hexdigest()


def attach_score(arm,obj,names,gt,weights):
    preds=obj['preds']
    led={role:ledger.eval_exact(gt,p) for role,p in preds.items()}
    stats={role:led[role]['metrics'] for role in led}
    arr={};kt={}
    for role,p in preds.items():
        arr[role],kt[role]=exact_arrays(p,gt,names,weights)
        assert abs(arr[role][0,0,0]-100*stats[role]['mAP50-95'])<1e-7
        print('CANONICAL_FORMAL',arm,role,100*stats[role]['mAP50-95'],flush=True)
    coverage={};capacity={}
    for tag,pp in [('raw',obj.pop('raw')),('pre',obj.pop('pre')),('single',preds['single']),('pool',preds['pool'])]:
        coverage[tag],capacity[tag]=threshold_coverage(pp,gt,names)
    obj.update(led=led,metrics=stats,score=arr,by_class=kt,rawpre=coverage,capacities=capacity)
    return obj


def drift(new,old,names):
    total=collections.Counter(); fields=collections.Counter(); mx=0.
    for stem in names:
        a,b=new['preds']['pool'][stem],old['preds']['pool'][stem]
        an,bn=new['origins'][stem],old['origins'][stem]
        total['prediction_changed_images']+=int(a!=b)
        total['lineage_order_changed_images']+=int(an!=bn)
        total['lineage_set_changed_images']+=int(set(an)!=set(bn))
        total['seat_count_changed_images']+=int(len(a)!=len(b))
        total['changed_rows_same_rank']+=abs(len(a)-len(b))
        total['compared_existing_rows_same_rank']+=min(len(a),len(b))
        for j,(x,y) in enumerate(zip(a,b)):
            total['changed_rows_same_rank']+=int(x!=y)
            if an[j]!=bn[j]: continue
            for k,xv,yv in zip(('x','y','width','height'),x.xywh,y.xywh):
                fields[k]+=int(xv!=yv); mx=max(mx,abs(xv-yv))
            fields['class']+=int(x.category!=y.category)
            fields['score']+=int(x.confidence!=y.confidence)
    return dict(counts=dict(total),same_lineage_same_rank_field_counts=dict(fields),
                max_same_lineage_same_rank_coordinate_delta=mx)


def rebuild():
    t0=time.monotonic()
    env=scorer_environment()
    hproof=JOB/'historical-C-proof.json'
    hh=c.read(hproof)
    assert hh['passed'] and hh['images']==700 and hh['rows_exact'] and hh['origins_exact'] and hh['metrics_exact']
    assert hh['cache_identity']==CREF and hh['environment']['numpy']=='2.2.6'
    names,gt,bank,oldp,memo=read_inputs()
    _,weights,wsha=paired_setup(names,gt)
    old=read_sealed_c()
    history=c.read(CBASE/'score.json')['metrics']
    assert hh['metrics']==history['C']
    result={}
    for arm in ('F0','C'):
        rr=replay(arm,names,gt,bank)
        for n in names:
            assert rr['preds']['single'][n]==old[arm]['preds']['single'][n],(arm,'single',n)
            if arm=='F0':
                assert rr['preds']['pool'][n]==oldp[n]==old[arm]['preds']['pool'][n],('F0 pool',n)
                # RF2 uses native family tag F while replay uses F0; only the name differs.
                want=[tuple(sorted(('F0' if fam=='F' else fam,i) for fam,i in s.sig(row))) for row in memo[n]]
                assert rr['origins'][n]==want,('F0 lineage',n)
        result[arm]=attach_score(arm,rr,names,gt,weights)
    assert result['F0']['metrics']==history['F0']
    assert result['C']['metrics']['single']==history['C']['single']
    delta={role:{k:100*(v-history['C'][role]['by_iou'][k]) for k,v in result['C']['metrics'][role]['by_iou'].items()}
           for role in ('single','pool')}
    g={role:100*(result['C']['metrics'][role]['mAP50-95']-history['C'][role]['mAP50-95'])
       for role in ('single','pool')}
    artifact=JOB/'unified-reference.pkl'
    with artifact.open('xb') as f:
        pickle.dump(dict(result=result,paired_schedule_sha256=wsha,environment=env),f,protocol=5)
    c.write(JOB/'reference-admission.json',dict(passed=True,images=len(names),canonical_environment=env,
            paired_schedule_sha256=wsha,unified_reference_sha256=c.sha(artifact),
            historical_C_proof_sha256=c.sha(hproof),historical_F0_replay_exact=True,
            historical_metrics=history,unified_metrics={k:v['metrics'] for k,v in result.items()},
            canonical_minus_historical_C_mAP_pp=g,canonical_minus_historical_C_AP_by_iou_pp=delta,
            canonical_minus_historical_C_selection=drift(result['C'],old['C'],names),
            wall_seconds=time.monotonic()-t0))
    print('BOTH_HISTORICAL_ANCHORS_PASS_CANONICAL_REFERENCES_SEALED',flush=True)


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
    env=scorer_environment()
    path=JOB/'unified-reference.pkl'
    report=c.read(JOB/'reference-admission.json')
    assert report['passed'] and report['canonical_environment']==env and c.sha(path)==report['unified_reference_sha256']
    assert c.sha(JOB/'historical-C-proof.json')==report['historical_C_proof_sha256']
    names,gt,bank,_,_=read_inputs()
    grp,weights,wsha=paired_setup(names,gt)
    assert wsha==report['paired_schedule_sha256']
    with path.open('rb') as f: reference=pickle.load(f)
    assert reference['paired_schedule_sha256']==wsha and reference['environment']==env
    result=reference['result']
    assert set(result)=={'F0','C'}
    assert {k:v['metrics'] for k,v in result.items()}==report['unified_metrics']
    result[last]=attach_score(last,replay(last,names,gt,bank),names,gt,weights)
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
          paired_schedule_sha256=wsha,reference_report_sha256=c.sha(JOB/'reference-admission.json'),
          canonical_environment=env,paired_augmented_training_identity=True,acceptance='B700 reused development only',
          capacities={a:{k:{str(t):v for t,v in z['capacities'][k].items()} for k in z['capacities']} for a,z in result.items()},
          coverage={a:{k:{str(t):len(v) for t,v in z['rawpre'][k].items()} for k in z['rawpre']} for a,z in result.items()},
          score_seconds=time.monotonic()-t0))
    print('DECISION',decision,checks,flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('historical','rebuild','P-hard')
    if sys.argv[1]=='historical': historical()
    elif sys.argv[1]=='rebuild': rebuild()
    else: run_score(sys.argv[1])
