"""Formal B700 only. Reuse certified R20 pooling and E05 scoring/scene bootstrap."""
from collections import Counter, defaultdict
import gzip
import sys
from types import SimpleNamespace
from common import *

OLD=RUN/'rf2-a-to-f-20261216a/src'
R22=RUN/'r22-kiro-20261215'
sys.path[:0]=[str(OLD),str(ROOT),str(R22)]
import numpy as np
import clusters as c
import s_pair as s
import r22 as bootstrap
import w3_coverage_ablation as ledger
from e05_competition_eval import IOU_THRESHOLDS as T, Box, CLASSES, iou, top_predictions, valid_box
from r9_cpu.util import iou_matrix
ledger.Counter=Counter
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
STRICT=(.75,.90,.95)
R0=RUN/'rf2-a-to-f-20261216a'
WPATH=RUN/'rf2-a-to-f-20261216a-report-repair/predictions.json.gz'
DIGEST={
 'F0':(RUN/'r19-lf-e0-20261215a/inputs/B.json','75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc'),
 'R':(RUN/'r20-lgf-20261215a/R/B.json.gz','a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7'),
 'D':(RUN/'r20-lgf-20261215a/D/B.json.gz','51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0'),
 'B':(RUN/'c3r-20261214a/B.json','3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'),
 'scenes':(ROOT/'runs/val/mmd-r4a-scene-reviewed.json','2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'),
}
HELPERS={
 OLD/'clusters.py':'8bdc5434914083740df6e766058772a17040cb89521f6e5103d5ab2c24e3005f',
 OLD/'w3_coverage_ablation.py':'bbb0b50b4842cce636a9b9b70ba6e52dad4c06a449770b2aa61b7feeab76bdd2',
 OLD/'s_pair.py':'cb78a85c3c9f4eebb80cc63fd0988811d5cf66459f26308785f6f73c72e015fb',
 R22/'r22.py':'504c311eebdf382b5457b1387f3d33f57c569bb4062c7eee6789a03e2cd996db',
 ROOT/'e05_competition_eval.py':'22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2',
 ROOT/'r9_cpu/d2_rt_duplicates_lib.py':'57a903a5451e3ab2c4992ed86dc4ed98b4dfe59ee84e1b32a9da1ac82528c394',
 ROOT/'r9_cpu/util.py':'5bfadeed3aa9f94b0005b3cc026cba26840b723330c09bcccc5c044e73a92208',
}
def unpack(rows):
    return [Box(int(k),(x,y,w,h),p) for k,x,y,w,h,p in rows]

def nms(rows):
    by={id(b):t for b,t in rows}
    return [(b,by[id(b)]) for b in c.nms([b for b,t in rows if b.confidence>=.001],.7) if valid_box(b)]

def arr(xs):
    return np.asarray(xs,dtype=float).reshape(-1,4)

def exact(pred, gt, weights, names, label):
    # Old E05 implementation independently cross-checks official per-class/per-threshold full AP.
    led=ledger.eval_exact(gt,pred)
    buckets=[[] for _ in CLASSES]
    gt_per=np.zeros((len(names),12),int)
    for i,name in enumerate(names):
        for b in gt[name]: gt_per[i,b.category]+=1
        for j,b in enumerate(pred[name]):
            buckets[b.category].append((b.confidence,i,j))
    stem_idx={n:i for i,n in enumerate(names)}
    tp=[{(stem_idx[st],j) for (st,g),j in led['winner'][t].items()} for t in T]
    stats=[]
    for k,rows in enumerate(buckets):
        rows=sorted(rows,key=lambda x:-x[0])
        flags=np.array([[ (i,j) in a for _,i,j in rows] for a in tp],bool)
        flat=np.nonzero(flags)[1]
        ims=np.array([i for _,i,j in rows],np.int64)
        sr=bootstrap.paired(weights,weights@gt_per[:,k],ims,flat,np.r_[0,flags.sum(1).cumsum()])
        check=[100*led['metrics']['per_class'][CLASSES[k]]['by_iou'][f'{t:.2f}'] for t in T]
        assert np.max(np.abs(sr[0]-check))<1e-8,(label,k)
        stats.append(sr)
    stats=np.array(stats)
    print('FORMAL',label,round(100*led['metrics']['mAP50-95'],8),flush=True)
    return led,stats

def max_iou(boxes,g):
    return max((iou(b.xyxy,g.xyxy) for b in boxes if b.category==g.category),default=0.)

def role(bin_, b, labels,t):
    same=max_iou(labels,b)
    cross=max((iou(b.xyxy,g.xyxy) for g in labels if b.category!=g.category),default=0.)
    if same>=t: key='duplicate'
    elif cross>=t: key='wrong_class'
    elif same>=.1: key='same_class_localization'
    elif cross>=.1: key='cross_class_localization'
    else: key='label_background'
    bin_[key]+=1

def main():
    seal=read(JOB/'seal.json')
    assert seal['native_sha']==sha(JOB/'native.json') and seal['no_annotations'] and seal['requests_sha']==REQSHA
    assert read(JOB/'admission.json')['passed'] and seal['source']==os.environ['FROZEN_SHA']
    native=read(JOB/'native.json')
    assert native['no_labels'] and native['encoded']==682 and native['queries']=={'N':1366,'E':1366}
    assert all(sha(p)==h for p,h in HELPERS.items()) and all(sha(p)==h for p,h in DIGEST.values())
    book=requests()
    names,gt,dims=c.annotation('B')
    folds,groups,draws,masks=c.partition(names,gt,'B')
    assert len(names)==len(book)==700 and set(names)==set(book)==set(native['results'])
    assert len(set(groups.values()))==290 and sum(map(len,gt.values()))==5296 and len(draws)==600
    weights=np.vstack([np.ones(700,np.int64),draws,*[masks[f'fold{i}'] for i in range(5)]])
    wdata=gzip.decompress(WPATH.read_bytes())
    import hashlib
    assert hashlib.sha256(wdata).hexdigest()=='66609726ee245c38cdf5c8baa5619ee78adf51c6fb70e3a79a6cf5a205d57018'
    wtext=wdata.decode(); pos=re.search(r'"P0"\s*:\s*(?=\{)',wtext)
    assert pos
    w0={n:unpack(v) for n,v in json.JSONDecoder().raw_decode(wtext,pos.end())[0].items()}
    del wdata,wtext
    bases={}
    for k in ('F0','R','D'):
        doc=s.read(DIGEST[k][0]); doc=doc.get('rows',doc)
        assert set(doc)==set(names)
        bases[k]={n:[(b,((k,j),)) for j,b in enumerate(unpack(rows))] for n,rows in doc.items()}
    stage={a:{} for a in ('F0',*ARMS)}
    pool={a:{} for a in stage}; poolsigs={a:{} for a in stage}
    joined={a:{} for a in ARMS}
    native_counts={a:Counter() for a in ARMS}
    legacy={}
    view=SimpleNamespace(c=SimpleNamespace(trace=lambda per,w:c.trace(per,w,verify=False)),top_predictions=top_predictions)
    request_seed={}; common=Counter(); emit={}
    for n in names:
        z=native['results'][n]
        assert set(z['requests'])=={str(k) for k,*_ in book[n]}
        if book[n]:assert tuple(z['dims'])==dims[n]
        else:assert z['dims'] is None
        choices={a:[] for a in ARMS}
        for k,x,y,u,v,_p in book[n]:
            ax=(x,y,u,v)
            targets=[(gidx,iou(ax,g.xyxy)) for gidx,g in enumerate(gt[n]) if g.category==k]
            best=max(targets,key=lambda g:g[1],default=(None,0.))
            seed=best[0] if best[1]>=.5 else None
            request_seed[n,k]=seed
            sem='seed_mismatch' if seed is None else 'seed_only' if len(targets)==1 else 'has_sibling'
            res=z['requests'][str(k)]
            assert set(res)==set(ARMS)
            both=all(res[a]['row'] for a in ARMS)
            common['both_output' if both else 'neither_output' if all(not res[a]['row'] for a in ARMS)
                   else ('E_only_output' if res['E']['row'] else 'N_only_output')]+=1
            for a in ARMS:
                row=res[a]['row']; co=native_counts[a]
                co['queries']+=res[a]['query_count']; co['finite']+=res[a]['finite']
                co['valid']+=res[a]['valid']; co['nonoverlap']+=res[a]['nonoverlap']; co['eligible']+=res[a]['eligible']
                if row is None:
                    co[sem+':none']+=1
                    continue
                b=Box(k,tuple(row['xywh']),row['score'])
                r=row['box_xyxy']
                assert valid_box(b) and b.confidence>=.001 and (r[2]<=x or r[0]>=u or r[3]<=y or r[1]>=v)
                emit[a,n,k]=b
                co[sem+':emitted']+=1
                picks=[(i,iou(b.xyxy,gt[n][i].xyxy)) for i,_ in targets]
                hit=max(picks,key=lambda q:q[1],default=(None,0.))
                if hit[1]>=.5:
                    co['raw_seed_repetition' if hit[0]==seed else 'raw_same_class_other']+=1
                else:role(co,b,gt[n],.5)
                if both:
                    for t in STRICT:
                        co[f'common_request_hit_{t}']+=any(i!=seed and q>=t for i,q in picks)
                choices[a].append((b,((a,k),)))
        fixed=[nms(bases[k][n]) for k in ('F0','R','D')]
        assert len(w0[n])==100
        legacy[n]=[b for family in fixed for b,_ in family]+w0[n]
        for a in ('F0',*ARMS):
            expanded=fixed[0] if a=='F0' or not choices[a] else nms(bases['F0'][n]+choices[a])
            stage[a][n]=top_predictions([b for b,_ in expanded])
            pp,mm,_=s.pool(view,(expanded,*fixed[1:]))
            if a=='F0':assert pp==w0[n],n
            pool[a][n]=pp
            poolsigs[a][n]=[{tid[0][1] for fam,q,b,tid in m if tid[0][0]==a} for m in mm]
            if a!='F0':
                joined[a][n]={tag[0][1] for _,tag in expanded if tag[0][0]==a}
                co=native_counts[a]
                co['survived_member_nms']+=len(joined[a][n])
                co['explicit_new_in_member_top100']+=sum(b in stage[a][n] for b,tag in expanded if tag[0][0]==a)
                co['distinct_pool_clusters_with_new_member']+=sum(bool(q) for q in poolsigs[a][n])
        if not book[n]:
            assert pool['N'][n]==pool['E'][n]==w0[n]
    stats={}; metrics={}; ledgers={}
    for k,b in [('single',stage),('pool',pool),('new_only',{a:{n:top_predictions([b for (aa,st,k),b in emit.items() if aa==a and st==n])
                for n in names} for a in ARMS})]:
        for a,rows in b.items():
            key=k+':'+a
            ledger_a,mat=exact(rows,gt,weights,names,key)
            stats[key]=mat
            metrics[key]=ledger_a['metrics']
            ledgers[key]=ledger_a
    assert abs(stats['single:F0'][:,0].mean()-42.072802)<5e-7
    assert abs(stats['pool:F0'][:,0].mean()-43.301306)<5e-7
    diff=stats['pool:E'].mean(0).mean(1)-np.maximum(stats['pool:F0'].mean(0).mean(1),stats['pool:N'].mean(0).mean(1))
    effects={}
    for k in ('single','pool'):
        for a,b in (('E','F0'),('E','N'),('N','F0')):
            matrix=stats[k+':'+a]-stats[k+':'+b]
            z=matrix.mean(0); m=z.mean(1)
            effects[k+':'+a+'-'+b]=dict(mAP_point=m[0], fold=m[601:].tolist(), interval=np.quantile(m[1:601],[.025,.975]),
                by_iou={str(t):v for t,v in zip(T,z[0])},mAP10=matrix[[i for i in range(12) if i not in (7,11)],0,:].mean(),
                by_class={n:v for n,v in zip(CLASSES,matrix[:,0,:].mean(1))})
    events={}; own_final={a:{} for a in ARMS}
    for a in ARMS:
        b='E' if a=='N' else 'N'
        w=ledgers['pool:F0']['winner']; here=ledgers['pool:'+a]['winner']; opposite=ledgers['pool:'+b]['winner']
        st=ledgers['single:'+a]['winner']; sf=ledgers['single:F0']['winner']
        basecov=ledgers['pool:F0']['coverage']; cov=ledgers['pool:'+a]['coverage']
        lineage={'dedup':set(),'classes':set(),'scenes':set()}
        by_t={}
        for t in STRICT:
            pat=Counter(); final=Counter()
            for (arm,n,k),p in emit.items():
                if arm!=a: continue
                seed=request_seed[n,k]
                if seed is None: continue
                for i,g in enumerate(gt[n]):
                    if i==seed or g.category!=k or iou(p.xyxy,g.xyxy)<t:continue
                    if max_iou(legacy[n],g)>=t:continue
                    item=(n,i)
                    other=emit.get((b,n,k))
                    if other is not None and iou(other.xyxy,g.xyxy)>=t:continue
                    pat['raw_exclusive']+=1
                    if k not in joined[a][n]:continue
                    pat['member_nms_survived']+=1
                    pp=here[t].get(item)
                    if pp is None or k not in poolsigs[a][n][pp]:continue
                    pat['new_lineage_actual_pool_tp']+=1
                    if item in w[t] or item in opposite[t]:continue
                    pat['strict_incremental_events']+=1
                    lineage['dedup'].add((n,k));lineage['classes'].add(k);lineage['scenes'].add(groups[n])
            wins={n:set() for n in names}
            for (n,g),j in here[t].items():wins[n].add(j)
            for n,pred in pool[a].items():
                for j,bb in enumerate(pred):
                    if not poolsigs[a][n][j]:continue
                    if j in wins[n]:final['formal_tp']+=1
                    else:role(final,bb,gt[n],t)
            add=here[t].keys()-w[t].keys(); damage=w[t].keys()-here[t].keys()
            by_t[str(t)]=dict(**pat, pool_rescued=len(add),pool_lost=len(damage),
                same_geometry_loss_with_any_pool_edge=len(damage&cov[t]), acquired_existing_edge=len(add&basecov[t]),
                original_tp=len(w[t]), enhanced_tp=len(here[t]),
                single_rescued=len(st[t].keys()-sf[t].keys()),single_lost=len(sf[t].keys()-st[t].keys()))
            own_final[a][str(t)]=final
        events[a]=dict(by_iou=by_t, strict_unique_image_class=len(lineage['dedup']),
                        strict_scenes=len(lineage['scenes']), strict_classes=[CLASSES[k] for k in sorted(lineage['classes'])],
                        strict_regular_classes=sum(k not in (7,11) for k in lineage['classes']))
    e=effects['pool:E-F0']; ev=events['E']['by_iou']; q=ev['0.95']
    safety=e['by_iou']
    checks=dict(main_point=diff[0]>=.10, main_interval=np.quantile(diff[1:601],.025)>0,
        main_folds=(diff[601:]>0).sum()>=4, mAP10=e['mAP10']>0,
        high_iou_floors=all(safety[str(t)]>=-.10 for t in (.50,*STRICT)),
        strict_sum=safety['0.9']+safety['0.95']>=0,
        single_vs_both=all(effects['single:E-'+b]['mAP_point']>0 for b in ('F0','N')),
        strict_new_scenes=events['E']['strict_scenes']>=10,
        strict_new_classes=events['E']['strict_regular_classes']>=3,
        strict_new_reverse=events['E']['strict_unique_image_class']>events['N']['strict_unique_image_class'],
        strict_net=sum(v['pool_rescued']-v['pool_lost'] for v in ev.values())>0,
        AP95_original_damage=q['pool_lost']/q['original_tp']<=.05)
    checks={k:bool(v) for k,v in checks.items()}
    result=dict(source=seal['source'],protocol=PROTOCOL,input_shas={k:v[1] for k,v in DIGEST.items()},seal=seal,
        decision="PASS_SIB1_PROPOSAL_ONLY" if all(checks.values()) else "STOP_SIB1",
        checks=checks, main=dict(point=diff[0],interval=np.quantile(diff[1:601],[.025,.975]),fold=diff[601:]),
        scope=dict(images=700,scenes=290,GT=5296,requests=1366,frozen_common_reference_exact=True),
        metrics=metrics,effects=effects,events=events,emission_counts=native_counts, request_output_overlap=common,
        formal_candidate_clusters=own_final,AP95_lost_fraction=q['pool_lost']/q['original_tp'])
    np.savez_compressed(JOB/'ap_arrays.npz',**{k.replace(':','_'):v for k,v in stats.items()})
    write('score.json',result)
    print('SIB1_SCORE',result['decision'],result['main'],checks,flush=True)

if __name__=='__main__':
    main()
