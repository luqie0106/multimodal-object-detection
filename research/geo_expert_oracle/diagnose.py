"""Read-only E0 support; label-informed coordinates never exported or used for learning."""
import gc, sys, os, gzip, time, resource, json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from itertools import combinations

start = time.monotonic()
out = Path(__file__).resolve().parent
base = Path('runs/research/round18-e0-20261214b').resolve()
sys.path.insert(0, str(base))
import e0 as e
from e0 import C, E, F, P, W, np, nms, submit, CUTOFF
from e05_competition_eval import valid_box, CLASSES, IOU_THRESHOLDS
from r9_cpu.util import same_class_iou, iou_matrix

T = (.75, .90, .95)
SOURCE = ('ECDet', 'RF-native-Final', 'XFinal', 'C3')
family = {n:k for k,g in {
    'RT':['RT1400-1024'], 'RF':['RF-native-Final'], 'LT':['R45Final','R45Best'],
    'D-FINE':['R6','DEIM-Native-Final','C4'], 'ECDet':['ECDet'],
    'DEIMv2':['XFinal','C3','R7','FullLocal-A','Best']}.items() for n in g}
def fam(s):
    return 'YOLO' if s.startswith('F1/') else family[s]

def guard(waiting=False):
    psi = {k:float(Path('/proc/pressure/'+k).read_text().split()[1].split('=')[1])
           for k in ('cpu','memory','io')}
    avail = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])//1024
    if min(avail-2500, 8-psi['cpu'], 6-psi['io'], .3-psi['memory']) <= 0:
        if avail<2500 or psi['memory']>5:
            raise SystemExit(f'memory stop: {psi} {avail}')
        if not waiting:print('resource pause',psi,avail,time.monotonic()-start)
        time.sleep(5)
        return guard(True)
    if waiting:print('resource resumed',psi,avail,time.monotonic()-start)
    return dict(psi=psi, free_MiB=avail, wall_s=time.monotonic()-start, cpu_s=time.process_time())

def save(path,x):
    path.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False,
                               default=lambda v:v.tolist())+'\n')

def trace(per,ww):
    # R18 traced() WBF, keeping *all* memberships in fused order.
    corners=[[[max(0.,min(1.,v)) for v in b.xyxy] for b in bs] for bs in per]
    filtered=W.prefilter_boxes(corners,[[b.confidence for b in r] for r in per],
                               [[b.category for b in r] for r in per],ww,.001)
    clusters=[]; fused_rows=[]
    for rs in filtered.values():
        members=[]; weighted=np.empty((0,8))
        for r in rs:
            j,_=W.find_matching_box_fast(weighted,r,.75)
            if j<0:
                members.append([r.copy()]);weighted=np.vstack((weighted,r.copy()))
            else:
                members[j].append(r);weighted[j]=W.get_weighted_box(members[j],'avg')
        for j,c in enumerate(members):
            weighted[j,1]=weighted[j,1]*min(len(ww),len(c))/ww.sum()
        fused_rows.extend(weighted);clusters.extend(members)
    order=np.asarray(fused_rows)[:,1].argsort()[::-1]
    return [e.weight_box(fused_rows[j]) for j in order],[clusters[j] for j in order]

def rank(s,fused,ww):
    st=C.STATE
    pool,kinds=F.make_pool(fused,st['c4'][s],st['best'][s],sum(list(ww)),st['best_weight'])
    x=F.pool_features(pool,st['streams'][st['r6']][1][s],st['streams'][st['r7']][1][s],kinds,st['method'])
    utility=st['heads'][st['fold'][s]].predict(x)
    ranked=[replace(b,confidence=float(np.sqrt(b.confidence*np.clip(v,.001,1)))) for b,v in zip(pool,utility)]
    suppressed=nms(ranked,.9); final=submit(suppressed,0)
    index={id(b):j for j,b in enumerate(fused)}
    byid={id(r):index.get(id(p)) for p,r in zip(pool,ranked)}
    cut=[r for r in suppressed if valid_box(r) and r.confidence>CUTOFF]
    return pool,suppressed,cut,final,[byid[id(b)] for b in final]

def infer_members(gt,clusters,names):
    # Per-row / per-cluster / per-stream same-class IoU on original clipped member coordinates.
    a=np.asarray([r for g in clusters for r in g])
    gid=np.repeat(np.arange(len(clusters)),list(map(len,clusters)))
    iou=iou_matrix(a[:,4:],np.asarray([b.xyxy for b in gt]))*(a[:,:1]==[b.category for b in gt])
    stream=np.zeros((len(names),len(gt)))
    np.maximum.at(stream,a[:,3].astype(int),iou)
    cluster=np.zeros((len(clusters),len(gt)))
    np.maximum.at(cluster,gid,iou)
    owners=np.zeros_like(cluster,dtype=bool)
    ii=np.flatnonzero(iou.max(1,initial=0)>=.5)
    if len(ii): owners[gid[ii],iou[ii].argmax(1)]=True
    return stream.T,cluster,owners,len(gid)

def brief_wins(a,keys):
    best=a.max(1); elig=best>=.5
    gap=best-np.partition(a,-2,axis=1)[:,-2]
    tie=(a==best[:,None]); w=tie/tie.sum(1)[:,None]
    clear=elig&(gap>=.02)
    stats=dict(total=len(a),eligible=elig.sum(),ties=(elig&(gap==0)).sum(),
               gap_quantiles_10_25_50_75_90=np.quantile(gap[elig],[.1,.25,.5,.75,.9]),
               clear=clear.sum(),winner_credit=dict(zip(keys,w[elig].sum(0))),
               clear_wins=dict(zip(keys,w[clear].sum(0))),hits={})
    for t in T:
        h=a>=t; n=h.sum(1)
        stats['hits'][t]=dict(union=(n>0).sum(),unique=(n==1).sum(),shared=(n>1).sum(),
            exclusive=dict(zip(keys,h[n==1].sum(0))),shared_by_source=dict(zip(keys,h[n>1].sum(0))),
            pair_overlap=(h.astype(int).T@h))
    return stats,clear

def stratify(data,names):
    a=np.asarray([r['iou'] for r in data]); groups=list(dict.fromkeys(map(fam,names)))
    b=np.column_stack([a[:,[fam(n)==g for n in names]].max(1) for g in groups])
    stream,_=brief_wins(a,names); family_stats,clear=brief_wins(b,groups)
    meta=['scene','class','size','shape','density','shared','resolution']
    bins={k:defaultdict(list) for k in meta}
    images=defaultdict(list); scenes=defaultdict(list)
    for i,r in enumerate(data):
        for k in meta: bins[k][r[k]].append(i)
        r['family_iou']=b[i].tolist()
        if clear[i]:
            images[r['image']].append(i);scenes[r['scene']].append(i)
    wins=np.eye(len(groups),dtype=int)[b.argmax(1)]*clear[:,None]
    def stats(ix):
        return dict(n=len(ix),clear_wins=wins[ix].sum(0),exclusive={
            t:((b[ix]>=t)&(((b[ix]>=t).sum(1)==1)[:,None])).sum(0) for t in T})
    splits={k:{str(v):stats(ix) for v,ix in table.items()} for k,table in bins.items()}
    mix=Counter()
    for ix in images.values():
        if len(ix)<2:continue
        mix['eligible_images']+=1
        mix['multiple_winner_images']+=int((wins[ix].sum(0)>0).sum()>1)
        for i,j in combinations(ix,2):
            mixed=int(b[i].argmax()!=b[j].argmax())
            mix['all_pairs']+=1;mix['diff_winner_pairs']+=mixed
            if data[i]['class']==data[j]['class']:
                mix['same_class_pairs']+=1; mix['same_class_diff_winner']+=mixed
    stable={}; check=Counter(); global_counts=wins.sum(0)
    for scene,ix in scenes.items():
        ims=sorted({data[i]['image'] for i in ix})
        if len(ims)<2:continue
        total=wins[ix].sum(0); j=total.argmax()
        if len(ix)>=5:
            check['eligible_scenes']+=1
            if total[j]*3>=len(ix)*2 and sum(wins[images[im]].sum(0)[j]>0 for im in ims)>=2:
                stable[scene]=[groups[j],int(total[j]),len(ix),len(ims)]
        for im in ims:
            local=wins[images[im]].sum(0)
            check['leave_image_out_gt']+=int(local.sum())
            for label,v in [('scene_vote',total-local),('global_vote',global_counts-local)]:
                check[label]+=float(local[v==v.max()].mean())
    # Only the aggregate tables are versioned. Per-GT maxima stay on the host.
    with gzip.open(out/'gt_maxima.jsonl.gz','wt',compresslevel=3) as f:
        for r in data:f.write(json.dumps(r)+'\n')
    return dict(stream_order=names,family_order=groups,stream_family=[fam(n) for n in names],
                stream=stream,family=family_stats,by=({k:v for k,v in splits.items() if k!='scene'}),
                scene_counts={k:[v['n'],*v['clear_wins'].tolist()] for k,v in splits['scene'].items()},
                switches=mix,scene_dominance=check,dominant=stable)

def describe(s,admitted,dims,scene):
    W,H=dims[s]; g=e.gt[s]; N=len(g)
    for b,vals in zip(g,admitted):
        w,h=b.xywh[2]*W,b.xywh[3]*H; size=(w*h)**.5
        yield dict(image=s,scene=scene[s],**{'class':CLASSES[b.category]},
                   resolution=f'{W}x{H}',shared='shared' if s in e.shared else 'new',
                   density='1-3' if N<=3 else '4-10' if N<=10 else '11+',
                   size='S' if size<32 else 'M' if size<96 else 'L',
                   shape='tall' if w/h<.5 else 'wide' if w/h>2 else 'normal',iou=vals.tolist())

def losses(gt,per,clusters,fused,cov,owners,total,stages,details,counts):
    pool,nms90,cut,final,_=stages
    pre=[b for bs in per for b in bs]
    kept=[b for b in fused if valid_box(b) and b.confidence>CUTOFF]
    quality=same_class_iou(gt,fused)
    metrics=dict(streams=E.quality(gt,pre),cluster_inputs=cov.max(0),WBF=quality.max(0),
                 valid=E.quality(gt,kept),top200=E.quality(gt,kept[:200]),
                 supplement=E.quality(gt,pool),NMS90=E.quality(gt,nms90),
                 cut=E.quality(gt,cut),top100=E.quality(gt,final))
    counts.update(dict(zip(metrics,map(len,[pre,range(total),fused,kept,kept[:200],pool,nms90,cut,final]))))
    for t in T:
        sc=details[t]; prev=None
        values=[q>=t for q in metrics.values()]
        later=values[0]&~values[-1]
        for name,hit in reversed(list(zip(metrics,values))):
            sc['last_loss_after'][name]+=int((later&hit).sum());later &= ~hit
        for name,hit in zip(metrics,values):
            sc['covered'][name]+=int(hit.sum())
            if prev is not None:
                sc['lost_at'][name]+=int((prev&~hit).sum())
                sc['gained_at'][name]+=int((hit&~prev).sum())
            prev=hit
        lost=(cov>=t)&(quality<t); gain=(cov<t)&(quality>=t)
        # Distinct GT with any cluster collapse vs those with all original hits lost.
        at_risk=(owners.sum(1,keepdims=True)>owners.astype(int))
        c=sc['clusters']; c['broken_pairs']+=int(lost.sum()); c['rescued_pairs']+=int(gain.sum())
        c['any_broken_GT']+=int(lost.any(0).sum()); c['any_rescued_GT']+=int(gain.any(0).sum())
        c['mixed_risk_broken_pairs']+=int((lost&at_risk).sum())
        c['mixed_risk_global_break_GT']+=int(((lost&at_risk).any(0)&~values[2]).sum())
        c['initial_to_final_losses']+=int((values[0]&~values[-1]).sum())
        c['initial_to_final_gains']+=int((~values[0]&values[-1]).sum())

def collect(s,clusters,final,link,names,records,tally):
    hits=e.match(s,final)
    tally['all_final']+=len(final);tally['from_WBF']+=sum(i is not None for i in link)
    tally['matched']+=len(hits)
    for g,j in hits.items():
        k=link[j]
        if k is None:continue
        truth=e.gt[s][g].xyxy; ref=e.iou(final[j].xyxy,truth)
        rows=np.asarray(clusters[k]); q=np.array([e.iou(r[4:],truth) for r in rows])
        selected={}
        for pos,r in enumerate(rows):
            selected.setdefault(int(r[3]),pos) # descending weighted score, constant within stream
        records.append((s,j,truth,ref,rows,q,selected))
        tally['WBF_matched']+=1;tally['multi']+=int(len(rows)>1)
        if len(rows)>1:
            diff=q.max()-ref
            tally['best_member_GT_margin_02']+=int(diff>=.02)
            tally['WBF_GT_margin_02']+=int(diff<=-.02)
            tally['ambiguous_same_class_GT']+=int(sum(b.category==final[j].category and
                e.iou(b.xyxy,final[j].xyxy)>=.5 for b in e.gt[s])>1)
        trio=[q[pos] for pos,r in enumerate(rows) if names[int(r[3])] in SOURCE]
        for t in T:
            if ref<t<=q.max():
                tally[f'gain_{t}']+=1
                tally[f'gain_{t}_from_{fam(names[int(rows[q.argmax(),3])])}']+=1
                tally[f'gain_{t}_trio']+=int(bool(trio) and max(trio)>=t)
            tally[f'loss_{t}']+=int(q.max()<t<=ref)
            if ref<t:
                fs={fam(names[int(r[3])]) for r,v in zip(rows,q) if v>=t}
                if len(fs)==1:tally[f'unique_{t}_'+next(iter(fs))]+=1

def oracles(ref,records,scene,names,tally,expected):
    # Prefer ten-threshold match counts, then sum of IoUs; add differences vs WBF.
    def utility(v):return sum(v>=t for t in IOU_THRESHOLDS)
    def empty():return np.zeros((len(names),2))
    delta=defaultdict(empty)
    for s,j,_,r,rows,q,sel in records:
        for h,i in sel.items():
            delta[scene[s]][h]+=[utility(q[i])-utility(r),q[i]-r]
    def best(x):return max(range(len(x)),key=lambda i:tuple(x[i]))
    pick={k:best(x) for k,x in delta.items()}
    global_id=best(sum(delta.values()))
    tally['scene_selected']=Counter(names[j] for j in pick.values())
    tally['global_selected']=names[global_id]
    predictions={k:{s:b.copy() for s,b in ref.items()} for k in ('Scene','Global','Object','Hybrid','Edge')}
    for s,j,y,r,rows,q,sel in records:
        xy=rows[:,4:]; idx=q.argmax()
        edge=xy[np.abs(xy-y).argmin(0),np.arange(4)]
        base_box=ref[s][j]
        for tag,h in [('Scene',pick[scene[s]]),('Global',global_id)]:
            if h in sel:predictions[tag][s][j]=e.as_box(base_box,xy[sel[h]])
            else:tally[tag+'_absent']+=1
        predictions['Object'][s][j]=e.as_box(base_box,xy[idx])
        if q[idx]>r:predictions['Hybrid'][s][j]=predictions['Object'][s][j]
        edge_box=e.as_box(base_box,edge)
        if valid_box(edge_box):predictions['Edge'][s][j]=edge_box
        else:tally['edge_invalid_fallback']+=1
    ap={'REF':expected}
    matches={t:{s:set(e.match(s,ref[s],t)) for s in e.stems} for t in T}
    d4={}
    for label,p in dict(REF=ref,**predictions).items():
        delta_tp={}; changes=0
        for s in e.stems:
            assert len(p[s])==len(ref[s])<=100
            for a,b in zip(p[s],ref[s]):
                assert (a.category,a.confidence)==(b.category,b.confidence) and valid_box(a)
                changes+=int(max(abs(x-y) for x,y in zip(a.xyxy,b.xyxy))>1e-12)
        if label!='REF':
            guard(); ap[label]=e.scores(p)
        for t in T:
            cnt=Counter()
            for s in e.stems:
                orig=matches[t][s]; new=orig if label=='REF' else set(e.match(s,p[s],t))
                cnt.update(tp=len(new),gained=len(new-orig),lost=len(orig-new))
            delta_tp[t]=cnt
        d4[label]=dict(changed=changes,ap_pct=ap[label],delta_pp=np.array(ap[label])-expected,
                       evaluator_gt=delta_tp)
        print(label,ap[label][0],guard())
    return d4

def inspect(name,scene,dims):
    st=C.STATE; hist=e.old[e.pools[name]]; job=hist['job']
    path=e.historical/e.pools[name]/'predictions.json.gz'
    assert C.sha(path)==hist['prediction_sha256']
    saved=E.unpack(P.read(path))
    receipt=P.read(base/(name+'.json')); assert receipt['ref_sha']==hist['prediction_sha256']
    expected=receipt['arms']['REF']['pool_pct']['all']
    streams=st['streams']+[(n,st['candidates'][n],w) for n,w in job['r45']]+[('ECDet',e.ec,2.)]
    names=[n for n,_,_ in streams]; ww=np.array([w for _,_,w in streams])
    assert len(set(names))==len(names) and abs(ww.sum()-hist['wbf_total_weight'])<1e-8
    checkpoints=[]; gt_data=[]; records=[]; ref={}; peak=0.
    details={t:defaultdict(Counter) for t in T}; counts=Counter();tally=Counter()
    for i,s in enumerate(e.stems):
        if i%10==0:
            snapshots=guard()
            if i%100==0:
                print(name,'trace',i,snapshots);checkpoints.append(snapshots)
        per=[bank[s] for _,bank,_ in streams]; gt=e.gt[s]
        fused,clusters=trace(per,ww)
        stages=rank(s,fused,ww); final,link=stages[-2:]
        assert len(final)==len(saved[s]) and all(a.category==b.category for a,b in zip(final,saved[s]))
        for a,b in zip(final,saved[s]):
            peak=max(peak,abs(a.confidence-b.confidence),*(abs(x-y) for x,y in zip(a.xywh,b.xywh)))
        assert peak==0,(s,peak)
        ref[s]=final
        stream,cov,owners,total=infer_members(gt,clusters,names)
        if name=='P2E2':
            gt_data.extend(describe(s,stream,dims,scene))
        losses(gt,per,clusters,fused,cov,owners,total,stages,details,counts)
        collect(s,clusters,final,link,names,records,tally)
    if gt_data:
        assert len(gt_data)==4028
        save(out/'D12.json',stratify(gt_data,names))
    for sc in details.values():assert sum(sc['last_loss_after'].values())==sc['clusters']['initial_to_final_losses']
    d4=oracles(ref,records,scene,names,tally,expected)
    save(out/(name+'.json'),dict(ref_sha=hist['prediction_sha256'],max_abs_replay=peak,images=len(ref),
        order=receipt['order'],weights=dict(zip(names,ww)),trace=details,rows=counts,matched=tally,
        D4=d4,checkpoints=checkpoints))
    print(name,'done',guard())

if __name__=='__main__':
    print('start',guard())
    assert os.getpriority(os.PRIO_PROCESS,0)==19 and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert C.sha(base/'e0.py')=='ed250d31566f987b7547abc25341c4004bf129c453a1a9ed5a53ae2cfa37f5ae'
    # Setup is the original verified E0 loader (including its small native-export identity audit);
    # isolate its manifest, never overwrite the archived E0 evidence.
    e.out=out/'loader';e.out.mkdir(exist_ok=True)
    (e.out/'protocol.md').write_bytes((base/'protocol.md').read_bytes())
    e.setup()
    spec=P.read(Path('mmd_r38_r39_v16.json'))
    dims=P.read(e.Ev.checked(e.root,spec['dimensions']))
    folds=P.read(e.Ev.checked(e.root,spec['folds']))['folds']
    scene={r['stem']:r['scene'] for f in folds for r in f}
    jobs=[e.old[e.pools[n]]['job'] for n in e.pools]
    assert [n for n,_ in jobs[0]['r45']]==[n for n,_ in jobs[1]['r45']]
    for name in e.pools:
        inspect(name,scene,dims); gc.collect()
    save(out/'complete.json',dict(freeze='ab0269db47288c7ead06b389a968c5f69f6d5bbf',gpu=0,
        oracle_only=True,training=False,nice=19,threads=1,measure=guard(),
        maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        hashes={n:C.sha(out/n) for n in ['diagnose.py','protocol.md','D12.json','P2E2.json','P13E2.json',
                                           'gt_maxima.jsonl.gz','loader/inputs.json']}))
