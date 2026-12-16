"""Locked B700 comparison using archived F0/C and the historic E05 scorer."""
from collections import Counter
from hashlib import sha256
import gzip
import importlib.util
import json
import numpy as np
import os
from pathlib import Path
import pickle
import sys
import time
from types import SimpleNamespace

ROOT=Path.cwd()
RR=ROOT/'runs/research'
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
ref=RR/'native-g-paired-20261216a'
hist=ref/'source/score.py'
old=RR/'rf2-a-to-f-20261216a'
assert os.environ['CUDA_VISIBLE_DEVICES']==''
assert len(os.sched_getaffinity(0))==1


def sha(p):
    with p.open('rb') as f:
        d=sha256()
        for v in iter(lambda:f.read(1<<20),b''): d.update(v)
        return d.hexdigest()


assert sha(hist)=='045fc3bf9cc175578accd706969a79e0fba81541a3912d657b114c08cb0ecc74'
for source,digest in (
    (old/'src/w3_coverage_ablation.py','bbb0b50b4842cce636a9b9b70ba6e52dad4c06a449770b2aa61b7feeab76bdd2'),
    (old/'src/s_pair.py','cb78a85c3c9f4eebb80cc63fd0988811d5cf66459f26308785f6f73c72e015fb'),
    (old/'src/clusters.py','8bdc5434914083740df6e766058772a17040cb89521f6e5103d5ab2c24e3005f'),
    (RR/'r22-kiro-20261215/r22.py','504c311eebdf382b5457b1387f3d33f57c569bb4062c7eee6789a03e2cd996db'),
):
    assert sha(source)==digest,source

m=importlib.util.spec_from_file_location('old_paired_score',hist)
h=importlib.util.module_from_spec(m); m.loader.exec_module(h)
c,s,E=h.c,h.s,h.c.E
from e05_competition_eval import iou as scalar_iou


def read(p): return json.loads(p.read_text())


def dump(p,x):
    tmp=p.with_suffix('.tmp')
    with tmp.open('x') as f: json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False); f.write('\n')
    tmp.rename(p)


HASHES={
    ref/'C/score-internal.pkl':'afea66fffac1cfd895739bc95b56f0cd5715d889ea595991925dcdede8c6f73d',
    ref/'C/train.json':'322e68dc8462f18a337952469a8bc2fa0444c18666227321995e12ad2cd01a3c',
    ref/'C/native.json.gz':'68ce95882e4803589a7921f3e04b26cc9ef0a2fa82ee75afb67002bc60f96ea3',
    ref/'C/native.json':'082fa8c53a636343809f7b85fb4192054419d9e01a1c6eb13620d600345e7bdc',
    ref/'C/score.json':'cf345e6174d85c31687cb32dad0a1f2bdd32113228ed9d04b81e1f483fe51d3e',
    old/'base.pkl':'3087f9271087fb563f889b8d971fdf484acf441b9d319fc7b16e77ab2223c046',
    c.A:h.ASHA,c.B:h.BSHA,c.SCENES:'2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2',
    old/'base.json':h.BASE,
}


def admit():
    assert all(sha(k)==v for k,v in HASHES.items())
    assert all(sha(p)==v for p,v in h.PRIOR.values())
    a,b=read(c.A),read(c.B)
    g=read(c.SCENES)['scene_groups']
    keys=[{Path(i['file_name']).stem for i in v['images']} for v in (a,b)]
    groups=[{g[n] for n in st} for st in keys]
    assert [len(k) for k in keys]==[700,700] and [len(v) for v in groups]==[318,290]
    assert not (keys[0]&keys[1]) and not (groups[0]&groups[1])
    assert len(a['annotations'])==5093 and len(b['annotations'])==5296
    assert [x['name'] for x in sorted(b['categories'],key=lambda a:a['id'])]==list(h.CLASSES)
    ck=RR/'c3r-20261214a/fa/final.pth'
    assert sha(ck)==h.CKSHA
    images={k:v for k,v in b.items() if k!='annotations'};images['annotations']=[]
    dump(JOB/'B-images.json',images)
    st=ck.stat()
    dump(JOB/'inputs.json',dict(weights_sha256=h.CKSHA,weights_stat=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns],
         B_sha256=h.BSHA,metadata_sha256=sha(JOB/'B-images.json'),archives={str(p):v for p,v in HASHES.items()},
         held_out='B700 development only',recompute_F0_or_C=False))
    print('F0 C B700 IDENTITY VERIFIED',flush=True)


def check_archive(proof):
    for p in (ref/'C/score-internal.pkl',old/'base.pkl',c.B,c.SCENES):
        assert proof['archives'][str(p)]==sha(p)


def evaluate(arm,names,gt,group,weights,bank):
    f=JOB/arm
    d=read(f/'native.json')
    assert d['arm']==arm and d['images']==700 and d['postprocess_prefix32'] and read(f/'export-admission.json')['passed']
    assert d['exported_sha']==sha(f/'native.json.gz') and d['query_sha']==sha(f/'queries.npz')
    ct=read(ref/'C/train.json'); az=read(f/'train.json')
    assert az['order']==ct['order'] and az['sample_payload_sha256']==ct['sample_payload_sha256']
    assert d['checkpoint_sha']==az['final_checkpoint_sha'] and az['updates']==az['ema_updates']==700
    with gzip.open(f/'native.json.gz','rt') as handle:
        raw=json.load(handle)
    assert raw['stems']==names
    v=SimpleNamespace(c=SimpleNamespace(trace=lambda rows,ww:c.trace(rows,ww,verify=False)),top_predictions=h.top_predictions)
    before,pre,single,pool={}, {}, {}, {}
    for n,key in enumerate(names):
        b=h.tagged(raw['raw'][n],arm)
        p=h.nms(b)
        before[key]=h.only(b); pre[key]=h.only(p); single[key]=h.top_predictions(pre[key])
        pool[key],_,_=s.pool(v,(p,bank['R0'][key],bank['D'][key]))
    preds={'single':single,'pool':pool}
    del raw
    led={k:h.ledger.eval_exact(gt,p) for k,p in preds.items()}
    arrays={k:h.exact_arrays(p,gt,names,weights)[0] for k,p in preds.items()}
    stats={k:y['metrics'] for k,y in led.items()}
    for k in arrays: assert abs(arrays[k][0,0,0]-100*stats[k]['mAP50-95'])<1e-7
    cover={}
    for k,pp in [('raw',before),('pre',pre),('pool',pool)]:
        cover[k],_=h.threshold_coverage(pp,gt,names)
    return dict(preds=preds,score=arrays,led=led,metrics=stats,rawpre=cover)


def score(gt,pr):
    if hasattr(E,'metrics'):
        return 100*float(E.metrics(gt,pr)['mAP50-95'])
    return 100*float(E.score_competition(gt,pr)['mAP50-95'])


def top_light_bg(gt,prd,winners,minimum=None):
    cls=h.CLASSES.index('light')
    n_match=sum(gt[n][j].category==cls for n,j in winners)
    need=n_match if minimum is None else minimum
    if n_match<need or not need:
        return dict(matched=n_match,need=need,reached=False,background_FP=None,rank=None)
    targets={(n,i) for (n,j),i in winners.items() if gt[n][j].category==cls}
    rows=sorted([(n,i,b) for n in gt for i,b in enumerate(prd[n]) if b.category==cls],key=lambda x:-x[2].confidence)
    found=bg=0
    for rank,(n,i,b) in enumerate(rows,1):
        if (n,i) in targets: found+=1
        elif all(scalar_iou(b.xyxy, z.xyxy)<.10 for z in gt[n]): bg+=1
        if found==need:
            return dict(matched=n_match,need=need,reached=True,background_FP=bg,rank=rank)
    raise AssertionError('formal winning row not found in stable light order')


def compare(result,names,gt,grupo,bank):
    z=result['T']; refs=[k for k in ('F0','C','P') if k in result]
    q=z['score']['pool'][0]
    refarr=np.stack([result[k]['score']['pool'][0] for k in refs])
    imax=np.argmax(refarr[:,:,0],axis=0)
    best=refarr[imax,np.arange(len(q))]
    main=q-best
    lo,hi=np.quantile(main[1:601,0],[.0125,.9875]).tolist()
    folds=main[601:606,0].tolist()
    robust=float(z['score']['pool'][1,0,0]-max(result[k]['score']['pool'][1,0,0] for k in refs))
    single=z['score']['single'][0,0,0]-max(result[k]['score']['single'][0,0,0] for k in ('F0','C'))
    short={}
    for k in refs:
        t,p=z['preds']['pool'],result[k]['preds']['pool']
        mn={n:min(len(t[n]),len(p[n])) for n in names}
        short[k]=score(gt,{n:t[n][:mn[n]] for n in names})-score(gt,{n:p[n][:mn[n]] for n in names})
    basic={k:(q[0]-result[k]['score']['pool'][0,0]).tolist() for k in refs}
    strict={k:float(basic[k][9]+basic[k][10]) for k in ('F0','C')}
    ap50={k:float(basic[k][1]) for k in ('F0','C')}
    light={k:{m:100*(z['metrics']['pool']['per_class']['light'][m]-result[k]['metrics']['pool']['per_class']['light'][m])
              for m in ('AP50','AP50-95')} for k in ('C','P') if k in refs}
    car=100*(z['metrics']['pool']['per_class']['car']['AP50-95']-result['C']['metrics']['pool']['per_class']['car']['AP50-95'])
    c_id=h.CLASSES.index('light')
    cnt=Counter()
    for n in names:
        k=grupo[n]; cnt[k]+=sum(gr.category==c_id for gr in gt[n])
    g=min(cnt,key=lambda k:(-cnt[k],k))
    without={k:float(z['score']['pool'][0,606+sorted(cnt).index(g),0]-result[k]['score']['pool'][0,606+sorted(cnt).index(g),0]) for k in refs}
    cwin=result['C']['led']['pool']['winner'][.50]
    k=Counter(gt[n][j].category for n,j in cwin)[c_id]
    target=(9*k+9)//10
    bg={k:top_light_bg(gt,result[k]['preds']['pool'],result[k]['led']['pool']['winner'][.50],target) for k in ('C','T')}
    bg_pass=all(m['reached'] for m in bg.values()) and bg['T']['background_FP']<bg['C']['background_FP']
    gates=dict(point=bool(main[0,0]>=.10),positive_ci=lo>0,folds=sum(x>0 for x in folds)>=4,robust=robust>0,
               short=min(short.values())>0,single=bool(single>=0),ap50=min(ap50.values())>=-.10,strict=min(strict.values())>=0,
               light=all(min(m.values())>0 for m in light.values()),car=car>=-.50,
               leave_biggest_light_scene_out=min(without.values())>0,same_recall_background=bg_pass)
    return dict(pass_all=all(gates.values()),gates=gates,main_pp=float(main[0,0]),ci97_5_pp=[lo,hi],folds_pp=folds,
                mAP10_delta_pp=robust,single_delta_pp=float(single), per_threshold_delta_pp=basic, short_equal_rows_delta_pp=short,
                ap50_delta_pp=ap50,strict90_95_sum_delta_pp=strict,light_delta_pp=light,car_delta_pp=car,
                without_B_largest_light_group=dict(group=g,light_gt=cnt[g],diff_pp=without),
                same_recall_background=bg, best_by_point=refs[imax[0]],scene_bootstrap_draws=600)


def flow(result,names,gt,bank):
    cover={}
    for k in ('R0','D'):
        cover[k],_=h.threshold_coverage({n:h.only(bank[k][n]) for n in names},gt,names)
    out={}
    for ref in ('F0','C','P'):
        if ref not in result: continue
        t0,result_t=result[ref],result['T']
        q={}
        for t in (.50,.75,.90,.95):
            earlier=t0['led']['pool']['winner'][t].keys()
            later=result_t['led']['pool']['winner'][t].keys()
            other=cover['R0'][t]|cover['D'][t]
            shape=(result_t['rawpre']['pre'][t]-t0['rawpre']['pre'][t])-other
            lost=(t0['rawpre']['pre'][t]-result_t['rawpre']['pre'][t])-other
            q[str(t)]=dict(new_pool_gt=len(later-earlier),lost_pool_gt=len(earlier-later),
                           T_new_native_unique=len(shape),T_new_native_wins=len(shape&(later-earlier)),
                           T_new_native_did_not_win=len(shape-later),
                           ref_native_unique_lost=len(lost),ref_native_unique_lost_winning=len(lost&(earlier-later)))
        tp={}
        for t in h.T:
            l=t0['led']['pool']['winner'][t].keys()
            r=result_t['led']['pool']['winner'][t].keys()
            tp[str(t)]=[len(r-l),len(l-r)]
        out[ref]=dict(at_selected_thresholds=q,formal_new_lost_each_iou=tp)
    return out


def execute(arm):
    start=time.monotonic()
    proof=read(JOB/'inputs.json')
    check_archive(proof)
    names,gt,_=c.annotation('B')
    _,grp,draws,masks=c.partition(names,gt,'B')
    weights=np.vstack([np.ones(len(names),dtype=int),draws,*[masks['fold'+str(i)] for i in range(5)],
                       *[np.array([int(grp[n]!=g) for n in names]) for g in sorted(set(grp.values()))]])
    assert weights.shape==(896,700)
    with (old/'base.pkl').open('rb') as fp: bank,_,_=pickle.load(fp)
    with (ref/'C/score-internal.pkl').open('rb') as fp: result=pickle.load(fp)
    assert set(result)=={'F0','C'}
    assert all(list(result[k]['preds']['pool'])==names for k in result)
    assert abs(result['F0']['score']['pool'][0,0,0]-43.30130565)<1e-7
    assert abs(result['C']['score']['pool'][0,0,0]-43.308498)<1e-6
    if arm=='P':
        assert read(JOB/'T'/'score.json')['pass_all']
        with (JOB/'T'/'score-internal.pkl').open('rb') as fp: result['T']=pickle.load(fp)
    result[arm]=evaluate(arm,names,gt,grp,weights,bank)
    out=compare(result,names,gt,grp,bank)
    out.update(arm_scored=arm,minutes=(time.monotonic()-start)/60,
             scores={k:{scope:float(v['score'][scope][0,0,0]) for scope in ('single','pool')} for k,v in result.items()},
             metrics={k:v['metrics'] for k,v in result.items()},
             flow=flow(result,names,gt,bank))
    if arm=='T' and out['pass_all']:
        with (JOB/'T'/'score-internal.pkl').open('xb') as fp: pickle.dump(result['T'],fp,protocol=5)
    np.savez_compressed(JOB/arm/'ap-arrays.npz',**{k+'_'+scope:v['score'][scope] for k,v in result.items() for scope in ('single','pool')})
    dump(JOB/arm/'score.json',out)
    print(json.dumps({k:out[k] for k in ('arm_scored','pass_all','gates','main_pp','ci97_5_pp')}),flush=True)


if __name__=='__main__':
    action=sys.argv[1]
    if action=='admit': admit()
    else:
        assert action in ('T','P')
        execute(action)
