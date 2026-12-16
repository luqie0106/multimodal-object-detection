"""Offline P13E2 + HG1 replay. No detector, mask or credit head execution."""
import warnings
warnings.filterwarnings("ignore",message="Zero area box skipped.*",module="ensemble_boxes.ensemble_boxes_wbf")
import argparse, gzip, hashlib, json, pickle, resource, sys, time
from pathlib import Path
from collections import Counter, defaultdict
from dataclasses import replace
from importlib.metadata import version
import numpy as np
import ensemble_boxes.ensemble_boxes_wbf as W
from e05_competition_eval import (Box, valid_box, top_predictions, score_competition,
    CLASSES, IOU_THRESHOLDS, iou, ap101, summarize_ap)
from postproc_eval import CUTOFF
from r9_cpu.util import iou_matrix, arr, same_class_iou
from r9_cpu.d2_rt_duplicates_lib import nms
from research.r44_production.fusion import make_pool
import r38_r39_evaluate as E
import r15_score as P

T = np.array(IOU_THRESHOLDS)
H = Path("docs/evidence/round18-e0-20261214")
FAM = ['YOLO']*12 + 'RT D-FINE RF DEIMv2 D-FINE DEIMv2 DEIMv2 DEIMv2 DEIMv2 D-FINE LT LT ECDet'.split()
RF = 'runs/research/rf2-a-to-f-20261216a/'
LG = 'runs/research/r20-lgf-20261215a/'
G1 = 'runs/research/sam-geometry-20261212/'
HG = 'runs/research/kiro-hedge-hg1-20261213-01/research/kiro/'
assets = {}
def save(name, record):
    data = json.dumps(record, ensure_ascii=False, allow_nan=False, indent=1,
                      default=lambda v:v.tolist())
    (out/name).write_text(data+'\n')

def source(path, expected=None):
    key = str(path).replace('\\','/')
    file = next(r/key for r in [Path('.'),local,remote] if (r/key).is_file())
    if key not in assets:
        assets[key] = P.sha(file)
    if expected and expected != assets[key]:
        raise ValueError(key+' hash mismatch')
    return file

def get(record):
    obj = P.read(source(record['path'],record.get('sha256')))
    for k in record.get('selector','').split('.'):
        if k: obj=obj[k]
    return obj

def inputs():
    spec=P.read('mmd_r38_r39_v16.json')
    stems=[p.stem for p in E.validation_images(source(spec['manifest']['path'],spec['manifest']['sha256']),local)]
    gt=E.unpack(get(spec['truth']))
    dims=get(spec['dimensions'])
    scenes={r['stem']:r['scene'] for fold in get(spec['folds'])['folds'] for r in fold}
    assert len(stems)==600 and set(stems)==set(gt)==set(scenes) and sum(map(len,gt.values()))==4028
    records=E.baseline_streams(spec)
    if args.pilot=='local': return stems,gt,dims,scenes,records
    inputs=P.read(source('runs/ops/rpsb-final60-pool-20261208/attempt-06/results/manifest.json'))['inputs']
    for k in ['C3','Best','C4']:
        records.append(dict(inputs[k],nms=.7,weight=4))
    for k in ['R45Final','R45Best']:
        records.append(dict(name=k,weight=4,sha256=inputs[k]['cache_sha256'],
            path=f'runs/ops/r45-joint-production-20261207/attempt-02/results/prepared/{k}-nms70.json.gz'))
    records.append(dict(name='ECDet',weight=2,nms=.7,selector='rows',
        path='runs/research/ecdet_x_migration_20261209/formal-final-20261209a/final_export/final_ema_h600_raw_top300.json',
        sha256=P.read(H/'inputs.json')['ecdet_raw_sha']))
    return stems,gt,dims,scenes,records

def load(records,stems,take):
    banks=[]
    for r in records:
        obj=get(r)
        assert set(obj)==set(stems), r['name']
        banks.append(E.unpack({s:obj[s] for s in take}))
        del obj
    return banks

def box(b,x):
    a,c,d,e=map(float,x)
    return replace(b,xywh=((a+d)/2,(c+e)/2,d-a,e-c))

# e0_round18.traced and geo_expert_oracle.trace, retaining every source index and cluster.
def trace(per,weights):
    corners=[[[max(0.,min(1.,v)) for v in b.xyxy] for b in bs] for bs in per]
    filtered=W.prefilter_boxes(corners,[[b.confidence for b in r] for r in per],
                               [[b.category for b in r] for r in per],weights,.001)
    members=[]; fused=[]
    for rs in filtered.values():
        groups=[]; weighted=np.empty((0,8))
        for r in rs:
            j,_=W.find_matching_box_fast(weighted,r,.75)
            if j<0:
                groups.append([r]); weighted=np.vstack((weighted,r))
            else:
                groups[j].append(r); weighted[j]=W.get_weighted_box(groups[j],'avg')
        for j,g in enumerate(groups):
            weighted[j,1]=weighted[j,1]*min(len(weights),len(g))/weights.sum()
        fused.extend(weighted);members.extend(groups)
    order=np.asarray(fused)[:,1].argsort()[::-1]
    return ([box(Box(int(r[0]),(),min(float(r[1]),1.)),r[4:]) for r in np.asarray(fused)[order]],
            [members[j] for j in order])

def prepare(raw,records):
    per=[]
    for r,rows in zip(records,raw):
        if r['name']=='ECDet': rows=[b for b in rows if b.confidence>=.001]
        per.append(nms(rows,r['nms']) if 'nms' in r else rows)
    return per

def matched(m,rows):
    # Record the winning row for each GT and threshold in a single pass.
    win=np.full((m.shape[1],len(T)),-1,int)
    for i in sorted(np.flatnonzero(m.max(1,initial=0)>=.5),key=lambda j:-rows[j].confidence):
        open_t=T<=m[i].max()
        for g in np.argsort(-m[i],kind='stable'):
            if m[i,g]<.5 or not open_t.any():break
            hit=open_t & (win[g]<0) & (T<=m[i,g])
            win[g,hit]=i;open_t[hit]=False
    return win

def oracle(rows,m,mode,gt):
    # One descending-IoU edge matching. E05 itself adjudicates all ten thresholds.
    pred=[]; used=set(); done=set()
    ii,jj=np.where(m>=.5)
    for k in np.argsort(-m[ii,jj],kind='stable'):
        i,g=ii[k],jj[k]
        if i in used or g in done: continue
        used.add(i);done.add(g)
        b=rows[i]
        pred.append(replace(b,category=gt[g].category if mode=='O4' else b.category,confidence=float(m[i,g])))
        if len(pred)==100:break
    if mode=='O1':
        pred.extend(replace(b,confidence=.001) for i,b in enumerate(rows) if i not in used)
        assert len(pred)==len(rows)
    return pred

def quality(rows,gt):
    c,xy,_=arr(rows); a,y,_=arr(gt)
    v=iou_matrix(xy,y)
    return v*(c[:,None]==a),v

def resources():
    return dict(seconds=time.monotonic()-wall,cpu_seconds=time.process_time()-cpu,
        peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        platform=sys.platform,python=sys.version,versions={k:version(k) for k in ['numpy','ensemble-boxes','numba','scipy']},
        processes=1,threads=1,gpu=0)

def pilot(stems,gt,records,banks):
    begin=time.process_time()
    counts=Counter()
    for s in stems:
        raw=[b[s] for b in banks]
        per=prepare(raw,records)
        fused,groups=trace(per,np.array([r['weight'] for r in records]))
        rows=[b for bs in raw for b in bs if valid_box(b)]
        m,v=quality(rows,gt[s])
        oracle(rows,m,'O3',gt[s]);oracle(rows,v,'O4',gt[s])
        matched(m,rows)
        counts.update(images=1,rows=len(rows),clusters=len(groups))
    res=dict(resources(),counts=counts,streams=len(records),loop_cpu=time.process_time()-begin)
    save('pilot_'+args.pilot+'.json',res);print(res)


def main():
    global local,remote,out,args,wall,cpu
    cpu,wall=time.process_time(),time.monotonic()
    p=argparse.ArgumentParser()
    p.add_argument('local',type=Path);p.add_argument('remote',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--pilot',choices=['local','all']);p.add_argument('--dev',action='store_true')
    args=p.parse_args();local,remote,out=args.local,args.remote,args.out
    out.mkdir(exist_ok=True,parents=True)
    if args.dev:return dev()
    stems,gt,dims,scenes,records=inputs()
    take=stems[:10] if args.pilot else stems
    banks=load(records,stems,take)
    if args.pilot:return pilot(take,gt,records,banks)
    run(stems,gt,dims,scenes,records,banks)


def counts(a):
    return a.sum(axis=0,dtype=np.int64)

def difference(a,b):
    return dict(gained=counts(~a&b),lost=counts(a&~b),net=counts(b)-counts(a),
                common=counts(a&b),after=counts(b))

def matrix(mx,names,groups,final):
    # mx rows follow original annotation order. Group deletions are exact union operations.
    a=mx[:,:,None]>=T
    first=a.sum(1)
    fam=list(dict.fromkeys(groups))
    b=np.stack([a[:,np.array(groups)==g].any(1) for g in fam],axis=1)
    ans={}
    for key,x,lab in [('stream',a,names),('family',b,fam)]:
        unique=x & (x.sum(1)==1)[:,None,:]
        ans[key]=dict(order=lab,hit=counts(x),remove_loss=counts(unique),
             exclusive_also_final=counts(unique&final[:,None,:]),
             exclusive_strict_with_other_at50=counts(unique&((x[:,:,0].sum(1)>1)[:,None,None])),
             intersections=np.stack([u.T.astype(int)@u for u in x.transpose(2,0,1)]))
    ans.update(stream_multiplicity=[np.bincount(r,minlength=len(names)+1) for r in first.T],
               family_multiplicity=[np.bincount(r,minlength=len(fam)+1) for r in b.sum(1).T])
    return ans

def ledger(data):
    result={}
    past=None
    values=list(data.values())
    for i,(key,a) in enumerate(data.items()):
        if past is None:
            result[key]=dict(after=counts(a))
        else:
            lost=past&~a
            back=np.logical_or.reduce(values[i:])
            result[key]=dict(**difference(past,a),rescued_later=counts(lost&back),
                rescued_at_end=counts(lost&values[-1]),last_loss=counts(lost&~back))
        past=a
    return result

def partitions(labels,stream,fam,wrong,final):
    allhits=stream.max(1)[:,None]>=T
    families=list(dict.fromkeys(fam))
    family=np.stack([stream[:,np.array(fam)==k].max(1) for k in families],1)[:,:,None]>=T
    unique=family & (family.sum(1)==1)[:,None,:]
    outd={}
    for group,vals in labels.items():
        by={}
        for k in sorted(set(vals)):
            i=np.array(vals)==k
            by[str(k)]=dict(n=int(i.sum()),hit=counts(allhits[i]),wrong_only=counts((~allhits&wrong)[i]),
                missing=counts((~allhits&~wrong)[i]),final=counts(final[i]),
                family_hit=counts(family[i]),family_only=counts(unique[i]),
                stream_only=counts(((stream[i,:,None]>=T)&
                  (((stream[i,:,None]>=T).sum(1)==1)[:,None,:]))))
        outd[group]=by
    return outd

def compress(name,obj):
    payload=json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False,separators=(',',':')).encode()
    (out/name).write_bytes(gzip.compress(payload,compresslevel=6,mtime=0))

def ceilings(cl,states):
    # Relax one-to-one collisions and allow all supported GT to precede every FP.
    result={}
    for name,hits in states.items():
        ap={}
        for j,c in enumerate(CLASSES):
            ix=np.asarray(cl)==c
            ap[j]=[ap101([True]*int(n),int(ix.sum())) for n in counts(hits[ix])]
        result[name]=summarize_ap(ap)
    return result

class TraceReader(pickle.Unpickler):
    def find_class(self,module,name):
        return {('e05_competition_eval','Box'):Box,('numpy','dtype'):np.dtype,
                ('numpy.core.numeric','_frombuffer'):np.core.numeric._frombuffer}[module,name]

def tail(stems,dims):
    for f in [G1+'src/research/sam_geometry_20261212/common.py',HG+'hedge/hedge.py',
              HG+'sam_next/rule.py',HG+'sam_next/blend.py']:
        sys.path.insert(0,str(source(f).parent))
    import common, hedge, rule, blend
    config=P.read(source(G1+'src/research/sam_geometry_20261212/protocol.json'))
    ref=E.unpack(get(config['sources']['P13E2']))
    bank=E.unpack(P.read(source('runs/research/kiro-sam-n/scores/P13E2.json.gz')))
    assert set(ref)==set(bank)==set(stems)
    geom={};alts={};digest=hashlib.sha256()
    evidence=remote/G1/'evidence'
    for s in stems:
        ev=common.read_evidence(evidence,s,{'P13E2':ref},dims[s])['P13E2']
        digest.update(bytes.fromhex(P.sha(common.evidence_path(evidence,s))))
        alts[s]=hedge.sam_alt(ev)
        geom[s]=rule.apply_rows(ref[s],ev,dims[s],dict(intensity=.33,groups='global'))[0]
    assets[G1+'evidence/images (digest of ordered digests)']=digest.hexdigest()
    maps,basis=blend.score_maps(geom,ref,bank,stems)
    assert basis=='REF'
    primary=blend.rescore(geom,maps)
    hs={};extra={};flags={}
    for s in stems:
        extra[s]=hedge.hedges(primary[s],alts[s],dims[s],.03,.5,.995)
        hs[s],flags[s]=hedge.assemble(primary[s],extra[s])
    return ref,geom,primary,extra,hs,flags,alts

def dev():
    truth=P.read(source('runs/research/c3r-20261214a/B.json','3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'))
    imgs={im['id']:im for im in truth['images']}
    gt={Path(im['file_name']).stem:[] for im in imgs.values()}
    for row in truth['annotations']:
        im=imgs[row['image_id']];w,h=im['width'],im['height']
        x,y,a,b=row['bbox']
        gt[Path(im['file_name']).stem].append(Box(row['category_id'],((x+a/2)/w,(y+b/2)/h,a/w,b/h)))
    assert len(gt)==700 and sum(map(len,gt.values()))==5296
    scenes=P.read(source('runs/val/mmd-r4a-scene-reviewed.json'))['scene_groups']
    assert len({scenes[s] for s in gt})==290
    records=P.read(source(RF+'base.json'))['sources']
    records['R1']=[RF+'A/B.json.gz','e14f04135ac548de558c494e4b9dbda4af247319680f76cf7b5b0abdb8f82c47']
    labels={k:[] for k in ('class','scene','size')}
    for im in imgs.values():
        s=Path(im['file_name']).stem
        group(labels,gt[s],(im['width'],im['height']),scenes[s])
    rows=defaultdict(list); scorer=defaultdict(dict)
    for k,(path,sha) in records.items():
        r=P.read(source(path.split('/projects/mmd/')[-1],sha))
        bank=E.unpack(r.get('rows',r));assert set(gt)==set(bank)
        for s,y in gt.items():
            rr=nms([b for b in bank[s] if b.confidence>=.001],.7)
            rows[s].append(rr)
            scorer[k][s]=top_predictions(rr)
        del bank,r
    winners=P.read(source(RF+'winning_gt.json.gz'))
    ids=[(s,j) for s,y in gt.items() for j in range(len(y))]
    win={}
    for k,d in winners.items():
        sets=[{(s,i) for s,i,j in d[str(t)]['winner']} for t in T]
        win[k]=np.array([[q in a for a in sets] for q in ids])
    maxima=[]; any_cls=[]
    for s,y in gt.items():
        ms=[];vs=[]
        for bs in rows[s]:
            m,v=quality(bs,y);ms.append(m.max(0,initial=0));vs.append(v.max(0,initial=0))
        maxima.append(np.stack(ms,1));any_cls.append(np.stack(vs,1))
        for key,jx in [('base',[0,1,2]),('all',[0,1,2,3])]:
            cand=[b for j in jx for b in rows[s][j] if valid_box(b)]
            m,v=quality(cand,y)
            for mode,q in [('O3',m),('O4',v)]:
                scorer[key+'_'+mode][s]=oracle(cand,q,mode,y)
    mx=np.vstack(maxima);any_cls=np.vstack(any_cls)
    order=list(records);assert order==['F','R0','D','R1']
    a=mx[:,:,None]>=T; others=a[:,[0,2]].any(1)
    def transfer(r,p,new,pnew):
        gain=win[new]&~win[r];novel=gain&~others;netnew=novel&~win[p]
        return dict(single=difference(win[r],win[new]),pool=difference(win[p],win[pnew]),
                    covered_by_FD=counts(gain&others),independent=counts(novel),
                    independent_end=counts(novel&win[pnew]),independent_not_old_pool=counts(netnew),
                    independent_new_end=counts(netnew&win[pnew]),all_gain_end=counts(gain&win[pnew]),
                    already_pool=counts(gain&win[p]),new_to_pool_end=counts(gain&~win[p]&win[pnew]))
    for k in ('R0','R1'):
        check=np.vstack([matched(same_class_iou(y,scorer[k][s]),scorer[k][s])>=0 for s,y in gt.items()])
        assert np.array_equal(check,win[k])
    base=a[:,:3].any(1)
    fam=['ECDet','RF','DEIMv2','RF']
    save('development.json',dict(assets=assets,order=order,thresholds=T,metrics={k:score_competition(gt,p) for k,p in scorer.items()},
        seed_add=transfer('R0','P0','R01','P01'),seed_replace=transfer('R0','P0','R1','P1'),
        matrix=matrix(mx,order,fam,win['P01']),native_three=counts(base),
        native_four=counts(a.any(1)),new_R1=counts(a[:,3]&~base),
        new_R1_P01=counts(a[:,3]&~base&win['P01']),P0=counts(win['P0']),P01=counts(win['P01']),
        resources=resources()))
    compress('development_slices.json.gz',partitions(labels,mx,fam,any_cls.max(1)[:,None]>=T,win['P01']))
    save('dev_resources.json',resources())

def group(labels,gt,dims,scene):
    for g in gt:
        side=np.sqrt(g.xywh[2]*g.xywh[3]*dims[0]*dims[1])
        labels['class'].append(CLASSES[g.category]);labels['scene'].append(scene)
        labels['size'].append('S' if side<32 else 'M' if side<96 else 'L')


def key(b):
    return b.category,b.xywh

def membership(per,groups,raw,gt,idx,m,links,summary):
    # Trace every correct source row at >=.50. Keep duplicate occurrence indices.
    lookup=defaultdict(list)
    for j,rows in enumerate(groups):
        for r in rows:
            lookup[(int(r[3]),int(r[0]),tuple(r[4:]))].append(j)
    admitted={id(b) for bs in per for b in bs}
    mapping={}; pos=Counter()
    for i,g in zip(*np.where(m>=.5)):
        src,index,b=raw[i]
        j=-1
        if id(b) in admitted and b.confidence>=.001:
            k=(src,b.category,tuple(max(0.,min(1.,x)) for x in b.xyxy))
            if lookup.get(k):
                if i not in mapping:
                    mapping[i]=lookup[k][pos[k]];pos[k]+=1
                j=mapping[i]
        links.append((idx,int(g),src,index,int(np.searchsorted(T,m[i,g],side='right')),j))
    summary['raw_pairs']+=len(links)
    summary['raw_rows']+=len(raw)

def level(m):
    return np.searchsorted(T,m,side='right')

def trace_pairs(links,flow,gt,raw,fused,pre,pool,kinds,eligible,primary,final,alt,summary,member,per):
    # HG returns the alternatives in primary order. Derive the parent index by the same gates.
    direct={(21 if kind==1 else 20,key(b)) for b,kind in zip(pool,kinds) if kind}
    order={id(b):j for j,b in enumerate(final)}
    w=matched(same_class_iou(gt,final),final)
    eligible_rank={key(b):j for j,b in enumerate(eligible)}
    # Historical K1 membership is authoritative after reranking, including any machine-specific ties.
    historical={(int(r[3]),int(r[0]),tuple(r[4:])):i for i,ms in enumerate(member) for r in ms if r[1]>0}
    present={id(b) for bs in per for b in bs}
    preids=set(map(id,pre));poolids=set(map(id,pool))
    extra_by={}
    if len(alt):
        from common import to_pixel
        import hedge
        size,ev,extra=alt
        xy=to_pixel(primary,size)
        ok=np.isfinite(ev).all(1)
        if ok.any():
            q=hedge.pairwise_iou(xy[ok],ev[ok]).diagonal()
            inds=np.flatnonzero(ok)[(q>=.5)&(q<.995)]
            assert len(inds)==len(extra)
            extra_by=dict(zip(inds,extra))
    for row in links:
        idx,g,src,index,n,j=row
        b=fused[j] if j>=0 else None
        def depth(x):
            return int(level(iou(gt[g].xyxy,x.xyxy))) if x is not None else 0
        placed=int(id(b) in poolids)
        native=raw[src][index]
        coord=tuple(max(0.,min(1.,q)) for q in native.xyxy)
        rank=historical.get((src,native.category,coord),-1) if id(native) in present and native.confidence>=.001 else -1
        via_direct=int((src,key(native)) in direct)
        dr=eligible_rank.get(key(native),-1) if via_direct else -1
        sam=primary[rank] if 0<=rank<100 else None
        hs=extra_by.get(rank)
        end=order.get(id(sam),-1); hedge_rank=order.get(id(hs),-1)
        flags=sum(1<<t for t,v in enumerate(w[g]) if v>=0 and v in (end,hedge_rank))
        dp=primary[dr] if 0<=dr<100 else None
        dh=extra_by.get(dr)
        de=order.get(id(dp),-1);dhe=order.get(id(dh),-1)
        dflags=sum(1<<t for t,v in enumerate(w[g]) if v>=0 and v in (de,dhe))
        flow.write(','.join(map(str,(*row,depth(b),int(id(b) in preids),placed,
                        rank,depth(sam),end,depth(hs),hedge_rank,flags,via_direct,dr,depth(dp),de,depth(dh),dhe,dflags)))+'\n')
        summary['paired_members']+=int(j>=0)
        summary['paired_final']+=int(end>=0 or hedge_rank>=0 or de>=0 or dhe>=0)

def run(stems,gt,dims,scenes,records,banks):
    ref,geom,primary,extra,hs,flags,alts=tail(stems,dims)
    with source('runs/research/r24-b-k1-20261215/traces.pkl').open('rb') as f:
        cached=TraceReader(f).load()
    assert set(cached)==set(stems)
    labels={k:[] for k in ('class','scene','size')}
    names=[r['name'] for r in records];weights=np.array([r['weight'] for r in records])
    assert len(weights)==25 and sum(weights)==42.5
    score=defaultdict(dict);coverage=defaultdict(list);wins=defaultdict(list)
    raw_max=[];ready_max=[];agnostic=[];summary=Counter();row_gt=[]
    with gzip.open(out/'lineage.csv.gz','wt',compresslevel=3) as flow:
        flow.write('image,gt,stream,row,raw_level,cluster,fused_level,pre200,via_wbf,eligible_rank,sam_level,primary_final_rank,hs_level,hs_final_rank,win_mask,direct,dir_rank,dir_sam_level,dir_end,dir_hs_level,dir_hs_end,dir_win_mask\n')
        tick=time.process_time()
        for idx,s in enumerate(stems):
            if idx==10:
                r=dict(resources(),images=10,streams=25,loop_cpu=time.process_time()-tick,counts=dict(summary))
                print('pilot25',r,flush=True)
                save('pilot_all.json',r)
            if idx%100==0: print(idx,resources(),flush=True)
            y=gt[s];group(labels,y,dims[s],scenes[s])
            row_gt.extend((idx,i) for i in range(len(y)))
            raw=[bank.pop(s) for bank in banks]
            per=prepare(raw,records)
            fused,groups=trace(per,weights)
            pre=[b for b in fused if valid_box(b) and b.confidence>CUTOFF][:200]
            pool,kinds=make_pool(fused,nms(raw[21],.9),per[20],sum(weights),4)
            retained,member=cached.pop(s)
            eligible=[b for b,v in retained]
            lookup={key(b):b for b in pool}
            off=[j for j,(b,v) in enumerate(retained) if key(b) not in lookup or lookup[key(b)].confidence!=v]
            if off:
                summary['different_images']+=1
                summary['different_eligible']+=len(off)
                summary['different_s0']+=sum(j<100 for j in off)
                print('bridge',idx,off[:10],flush=True)
            assert eligible[:100]==ref[s],s
            # Given the final survivors, higher score than each missing neighbour is implied by greedy NMS.
            keep={key(b) for b in eligible}
            missing=[b for b in pool if key(b) not in keep]
            suppressed=same_class_iou(eligible,missing).max(1,initial=0)>.90
            summary.update(pool=len(pool),nms_confirmed=int(suppressed.sum()),cut_or_nms=int((~suppressed).sum()),
                      clusters=len(groups),eligible=len(eligible),s0=len(ref[s]),hs_built=len(extra[s]),
                      hs_kept=sum(flags[s]),source_rows=sum(map(len,raw)))
            unresolved=[b for b,k in zip(missing,suppressed) if not k]
            after_nms=[b for b in pool if key(b) in keep]+unresolved
            if off or any(b.confidence*.001>CUTOFF**2 for b in unresolved):
                summary['coupled_images']+=1
                summary['nms_confirmed']-=int(suppressed.sum())
                summary['cut_or_nms']-=int((~suppressed).sum())
                summary['unaligned_pool_rows']+=len(pool)
                after_nms=pool
            if idx==0: print("first full trace",resources(),flush=True)
            raw_ids=[(a,i,b) for a,bs in enumerate(raw) for i,b in enumerate(bs) if valid_box(b)]
            rows=[b for a,i,b in raw_ids]
            m,v=quality(rows,y)
            def stream_max(bs,q):
                mx=np.zeros((len(y),len(records)))
                for i,g in zip(*np.where(q>=.5)):
                    j=bs[i][0];mx[g,j]=max(mx[g,j],q[i,g])
                return mx
            raw_max.append(stream_max(raw_ids,m));agnostic.append(v.max(0,initial=0))
            links=[]
            membership(per,groups,raw_ids,y,idx,m,links,summary)
            # Pool admission uses the original WBF clipped corners, independent of fusion.
            members=[r for cluster in groups for r in cluster]
            src=np.array([int(r[3]) for r in members])
            mat=iou_matrix(np.array([r[4:] for r in members]),arr(y)[1])
            mat*=np.array([r[0] for r in members])[:,None]==arr(y)[0]
            ready_max.append(np.stack([mat[src==j].max(0,initial=0) for j in range(len(records))],1))
            # One cluster may represent more than one GT. Even perfect re-selection cannot duplicate a seat.
            from scipy.sparse.csgraph import maximum_bipartite_matching
            from scipy.sparse import csr_matrix
            cluster_best=np.maximum.reduceat(mat,np.cumsum([0]+list(map(len,groups[:-1]))),axis=0)
            for z,t in enumerate(T):
                active=cluster_best[cluster_best.max(1,initial=0)>=t]
                n=int((maximum_bipartite_matching(csr_matrix(active.T>=t),perm_type='column')>=0).sum())
                summary['cluster_capacity_loss_'+str(z)]+=int((mat.max(0,initial=0)>=t).sum())-n
            admitted=[box(Box(int(r[0]),(),float(r[1]/r[2])),r[4:]) for r in members]
            # O2 follows the original fixed-seat, fixed-score .50 assignments of geo_expert_oracle.
            chosen=ref[s].copy(); match=matched(same_class_iou(y,ref[s]),ref[s])[:,0]
            for g,i in enumerate(match):
                if i<0 or member[i][0,1]==0: continue
                r=max(member[i],key=lambda r:iou(y[g].xyxy,r[4:]))
                chosen[i]=box(chosen[i],r[4:])
            assert all(valid_box(b) for b in chosen)
            score['O2'][s]=chosen
            post={id(b):j for j,b in enumerate(primary[s])}
            score['O2_final_seats'][s]=[replace(b,xywh=chosen[post[id(b)]].xywh)
                if id(b) in post and chosen[post[id(b)]]!=ref[s][post[id(b)]] else b for b in hs[s]]
            score['O3'][s]=oracle(rows,m,'O3',y);score['O4'][s]=oracle(rows,v,'O4',y)
            score['O1'][s]=oracle(hs[s],same_class_iou(y,hs[s]),'O1',y)
            score['O3_admitted'][s]=oracle(admitted,mat,'O3',y)
            trace_pairs(links,flow,y,raw,fused,pre,pool,kinds,eligible,primary[s],hs[s],
                        (dims[s],alts[s],extra[s]),summary,member,per)
            score['rank_S0'][s]=oracle(ref[s],same_class_iou(y,ref[s]),'O1',y)
            score['rank_O2'][s]=oracle(chosen,same_class_iou(y,chosen),'O1',y)
            for j,bs in enumerate(per):
                score['single/'+names[j]][s]=top_predictions([b for b in bs if b.confidence>=.001])
            for fam in dict.fromkeys(FAM):
                indices=np.flatnonzero(np.array(FAM)==fam)
                subset=np.isin(src,indices)
                score['union/'+fam][s]=oracle([admitted[j] for j in np.flatnonzero(subset)],mat[subset],'O3',y)
            stages={'cache':rows,'admit':admitted,'WBF':fused,'valid_cut':[b for b in fused if valid_box(b) and b.confidence>CUTOFF],
                    'pre200':pre,'expanded':pool,'minus_confirmed_nms':after_nms,
                    'eligible':eligible,'S0':ref[s],'SAM33':geom[s],'Agree20':primary[s],
                    'HS_all':primary[s]+extra[s],'O0':hs[s]}
            for name,bs in stages.items():
                q=m if name=='cache' else mat if name=='admit' else same_class_iou(y,bs)
                coverage[name].append(q.max(0,initial=0)[:,None]>=T)
                wins[name].append(matched(q,bs)>=0)
                score[name][s]=top_predictions(bs)
    print('scoring',resources(),flush=True)
    metrics={k:score_competition(gt,pred) for k,pred in score.items()}
    save('oracle_ap.json',{k:metrics[k] for k in ['O0','O1','S0','rank_S0','O2','rank_O2','O2_final_seats','O3','O3_admitted','O4']})
    hg=P.read('docs/evidence/kiro-round10-hg1-20261213/report.json')['sources']['P13E2']
    for k,v in [('S0',hg['baseline_check']['S0']),('SAM33',hg['baseline_check']['REF_geometry']),
                ('Agree20',hg['baseline_check']['REF']),('O0',hg['arms']['HS']['metrics']['mAP50-95']),
                ('O2',.6941634497816995)]:
        assert abs(metrics[k]['mAP50-95']-v)<1e-12,(k,metrics[k]['mAP50-95'],v)
    for k,v in hg['arms']['HS']['metrics']['by_iou'].items():
        assert abs(metrics['O0']['by_iou'][k]-v)<1e-12
    cover={k:np.vstack(a) for k,a in coverage.items()}
    winners={k:np.vstack(a) for k,a in wins.items()}
    raw=np.vstack(raw_max);ready=np.vstack(ready_max);any_hit=np.concatenate(agnostic)[:,None]>=T
    final=winners['O0']
    assert np.array_equal(cover['cache'],raw.max(1)[:,None]>=T)
    assert np.array_equal(cover['admit'],ready.max(1)[:,None]>=T)
    assert counts(cover['admit'])[[0,5,8,9]].tolist()==[4014,3777,2262,1149]
    save('stage_ap.json',{k:metrics[k] for k in stages})
    save('family_matrix.json',{k:matrix(v,names,FAM,final) for k,v in [('cache',raw),('admit',ready)]})
    save('transfer_ap.json',{k:v for k,v in metrics.items() if '/' in k})
    compress('slices.json.gz',partitions(labels,raw,FAM,any_hit,final))
    compress('gt_ledger.json.gz',dict(index=row_gt,stream_level=level(raw),admitted_level=level(ready),
        any_level=counts(any_hit.T),coverage={k:counts(a.T) for k,a in cover.items()},
        matched_bits={k:a.astype(int)@(1<<np.arange(10)) for k,a in winners.items()}))
    save('stages.json',dict(coverage_to_match=ledger(dict(cover,match=final)),one_to_one=ledger(winners),
          summary=summary,thresholds=T,per_gt_partition=sum((v["last_loss"] for k,v in ledger(dict(cover,match=final)).items() if k!="cache"),start=0),invalid_cache_rows=summary['source_rows']-summary['raw_rows']))
    save('assets.json',dict(sha256=assets,streams=records,groups=FAM,fold_heads_reference_only=P.read('mmd_r38_r39_v16.json')['heads'],
         thresholds=T,classes=CLASSES,cutoff=CUTOFF,top=100,wbf=.75,nms=.90,floor=.001))
    save('results.json',dict(domain='H600 P13E2 + HG1 HS',production_isomorphic=False,images=600,
        scenes=len(set(scenes.values())),GT=len(labels['class']),thresholds=T,
        raw=counts(cover['cache']),wrong_only=counts(any_hit&~cover['cache']),no_box=counts(~any_hit),
        matched=counts(final),unused=counts(cover['cache']&~final),new=counts(~cover['cache']&final),
        AP={k:dict(mAP=v['mAP50-95'],**v['by_iou']) for k,v in metrics.items() if '/' not in k},
        relaxed_bounds=ceilings(labels['class'],dict(O1=cover['O0'],O3=cover['cache'],O4=any_hit)),
        resources=resources()))
    save('resources.json',resources())

if __name__=='__main__':
    main()
