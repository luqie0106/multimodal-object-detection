"""Freeze route before image forward; after seal use original E05 point and paired scoring."""
import collections
import gzip
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

from common import (ROOT,SRC,JOB,Q,B,CK,RGB,OLD,PRIOR,FA,HASHES,ARMS,read,write,sha,stamp,windows)
assert os.environ['CUDA_VISIBLE_DEVICES']==''
source=Q/'src/score.py'
assert sha(source)==HASHES[source]
sys.path.insert(0,str(Q/'src'))
import score as ref
c=ref.c
s=ref.s
ledger=ref.ledger
T=ref.T
STRICT=ref.STRICT
Box=ref.Box
iou=ref.iou
top=ref.top_predictions
STAGES=('raw','after_edge','pre','wbf','top100','match')
SCENES_SHA='2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'


def plan():
    paths={}
    for p,d in {**HASHES,c.SCENES:SCENES_SHA}.items():
        a=stamp(p); assert sha(p)==d and stamp(p)==a, str(p)
        paths[str(p)]=dict(stat=a,sha256=d)
    raw=read(PRIOR/'B.json')['rows']
    old=read(PRIOR/'receipt.json')
    assert old['weights']==HASHES[CK] and old['raw']['B']['sha']==HASHES[PRIOR/'B.json']
    receipt=read(FA/'fa/run_receipt.json')
    train=receipt['attempts'][-1]
    assert receipt['status']=='passed' and train['final_checkpoint_sha256']==HASHES[CK]
    assert train['data_contract']['train']['sha256']==ref.ASHA
    assert read(FA/'split.json')['ann_hash']['B']==HASHES[B]
    md=read(Q/'B-images.json')
    assert not md['annotations'] and len(md['images'])==700
    f={Path(x['file_name']).stem:x for x in md['images']}
    assert len(f)==len(raw)==700 and set(f)==set(raw) and sum(map(len,raw.values()))==209996
    g=read(c.SCENES)['scene_groups']; assert len({g[n] for n in f})==290
    plans={};n=physical=0
    for name,v in f.items():
        w,h=v['width'],v['height']
        fn=Path(v['file_name'])
        assert w>0 and h>0 and not fn.is_absolute() and '..' not in fn.parts
        p=RGB/fn
        assert p.resolve().is_relative_to(RGB.resolve()) and p.is_file() and os.access(p,os.R_OK), name
        native=ref.tagged(raw[name],'F')
        kept=ref.nms(native)
        ids={id(b):tag[0][1] for b,tag in kept}
        chosen=min((b for b in top(ref.only(kept))
                    if b.confidence>=.05 and 16<=1024*max(b.xywh[2:])<=128),
                   key=lambda b:(-b.confidence,ids[id(b)]),default=None)
        if chosen is None: plans[name]=None;continue
        p=windows(w,h,chosen.xywh)
        plans[name]=dict(raw_index=ids[id(chosen)],box=s.row(chosen),dims=[w,h],windows=p)
        n+=1;physical+=len(set(p.values()))
    write(JOB/'windows.json',dict(frames=plans,routed=n,physical=physical,logical=n*2,annotation_payload_parsed=False))
    write(JOB/'identity.json',dict(verified=paths,plan_sha256=sha(JOB/'windows.json')))
    print('PLAN',n,physical,flush=True)


def member_rows(arm,n,bank,allboxes):
    ww=(2,4,4)
    sources=[allboxes,bank['R0'][n],bank['D'][n]]
    p,m,_=c.trace([ref.only(a) for a in sources],ww,verify=False)
    idx=[{s.coord_key(b,w):(b,tag) for b,tag in a} for a,w in zip(sources,ww)]
    assert all(len(i)==len(a) for i,a in zip(idx,sources)), f'nonunique cluster identity {arm} {n}'
    mm=[]
    for mat in m[:100]:
        values=[]
        for cl,conf,w,k,*xy in mat:
            j=int(k);assert w==ww[j]
            values.append(idx[j][(int(cl),conf,*xy)])
        mm.append(values)
    assert top(p[:100])==p[:100]
    return p,mm,collections.Counter(sum(int(k==0) for k in mat[:,3]) for mat in m)


def classify_stages(seqs,gt,names):
    """Geometry-only presence before the final consumption step, no presumed one-to-one."""
    out={t:set() for t in STRICT}
    for n in names:
        g=gt[n]
        t_idx=collections.defaultdict(list)
        for i,b in enumerate(g):t_idx[b.category].append(i)
        d=seqs[n]
        for cl,inds in t_idx.items():
            b=[v for v in d if v.category==cl]
            if not b:continue
            v=s.matrix(b,[g[i] for i in inds])
            for t,ss in out.items():
                ss.update((n,i) for i,z in zip(inds,(v>=t).any(0)) if z)
    return out


def duplicate_counts(pred,win,gt,names):
    out={}
    for t in STRICT:
        by_class=collections.Counter()
        assignment=collections.defaultdict(dict)
        for (n,j),row in win[t].items():assignment[n][row]=j
        for n in names:
            if not gt[n]:continue
            assigned=assignment[n]
            prior=collections.defaultdict(list)
            for i,b in enumerate(pred[n]):
                if i in assigned:
                    g=gt[n][assigned[i]]
                    assert g.category==b.category and iou(g.xyxy,b.xyxy)>=t
                    prior[b.category].append(g)
                elif any(iou(b.xyxy,g.xyxy)>=t for g in prior[b.category]):
                    by_class[ref.CLASSES[b.category]]+=1
        out[str(t)]=dict(total=sum(by_class.values()),by_class=dict(by_class))
    return out


def differences(z,b,m,others,scenes,gt,anchors,dims):
    ret={}; rowledger={}
    for t in STRICT:
        zp=z['winner'][t]; bp=b['winner'][t]
        added=zp.keys()-bp.keys(); lost=bp.keys()-zp.keys()
        az=z['availability'];ab=b['availability']; sh=others[t]
        iz=(added & az['pre'][t])-(ab['pre'][t]|sh)
        ib=(lost & ab['pre'][t])-(az['pre'][t]|sh)
        def describe(stages, other, si,j,win,t,valid,delta):
            g=gt[si][j]; n=win.get((si,j))
            local=bool(n is not None and any(tag[0][0] in ('K','Z') and bx.category==g.category and iou(bx.xyxy,g.xyxy)>=t
                     for bx,tag in stages['origins'][si][n]))
            x=min(g.xywh[2:])*1024
            return dict(stem=si,gt=j,scene=scenes[si],category=ref.CLASSES[g.category],t=t,direction=delta,
                        short_1024=('<16' if x<16 else '16-32' if x<32 else '>=32'),
                        size=list(dims[si]),target=('unknown' if (anc:=anchors[si]) is None else
                                                    'anchor' if anc==j else 'other'),
                        route=m[si] is not None,
                        rank=n,independent=valid,qualifying_crop_in_win=local,
                        stages=[(si,j) in stages['availability'][k][t] for k in STAGES],
                        other_stages=[(si,j) in other['availability'][k][t] for k in STAGES])
        data=[describe(z,b,*r,zp,t,r in iz,'gain') for r in sorted(added)]+[
                describe(b,z,*r,bp,t,r in ib,'loss') for r in sorted(lost)]
        rowledger[str(t)]=data
        nz=z['single_winner'][t]; nb=b['single_winner'][t]
        cand_stage={}
        # The stage funnel reports newly crop-supported evidence even when later lost.
        for k in STAGES:
            za=az[k][t]; ba=ab[k][t]
            cand_stage[k]=dict(z_covered=len(za),ref_covered=len(ba),z_only=len(za-ba),ref_only=len(ba-za))
        znew=(az['pre'][t]-ab['pre'][t])-sh
        ret[str(t)]=dict(gain=len(added),loss=len(lost),prior_tp=len(bp),z_tp=len(zp),loss_fraction=(len(lost)/len(bp) if bp else None),
                         independent_gain=len(iz),independent_loss=len(ib),
                         local_independent_gain=sum(x['direction']=='gain' and x['independent'] and x['qualifying_crop_in_win'] for x in data),
                         prior_geometry_present_and_win=len(added & (ab['pre'][t]|sh|ab['wbf'][t])),single_gain=len(nz.keys()-nb.keys()),
                         single_loss=len(nb.keys()-nz.keys()),single_net=len(nz)-len(nb),
                         independent_after_nms_no_final=len(znew-zp.keys()),availability=cand_stage)
    data=[r for d in rowledger.values() for r in d]
    independent=[r for r in data if r['direction']=='gain' and r['independent']]
    loss=[r for r in data if r['direction']=='loss' and r['independent']]
    summ=lambda rows:dict(count=len(rows),unique_gt=len({(d['stem'],d['gt']) for d in rows}),
                         scenes=len({d['scene'] for d in rows}),
                         short_size=dict(collections.Counter(d['short_1024'] for d in rows)),
                         source_resolution=dict(collections.Counter('x'.join(map(str,d['size'])) for d in rows)),
                         target=dict(collections.Counter(d['target'] for d in rows)))
    crops=collections.Counter((r['direction'],str(r['t']),r['target']) for r in data if r['route'])
    return dict(threshold=ret,independent_gain=summ(independent),independent_loss=summ(loss),
                routed_target_events={'/'.join(k):v for k,v in crops.items()}),rowledger


def run():
    assert read(JOB/'admission.json')['passed'] and read(JOB/'parity.json')['whole_image_new_forwards']==0
    proof=read(JOB/'identity.json')
    assert stamp(B)==proof['verified'][str(B)]['stat']
    assert sha(JOB/'windows.json')==proof['plan_sha256']
    plan=read(JOB/'windows.json')
    f=read(JOB/'forward.json')
    assert f['input_window_sha256']==proof['plan_sha256'] and f['crop_sha256']==sha(JOB/'crops.jsonl.gz')
    assert f['physical_forwards']==plan['physical'] and f['routed']==plan['routed'] and f['images']==700
    names,gt,dims=c.annotation('B')
    assert names==list(plan['frames']) and sum(map(len,gt.values()))==5296
    _,grp,draws,mask=c.partition(names,gt,'B')
    scenes=sorted(set(grp.values()))
    assert len(scenes)==290 and len(draws)==600 and len(mask)==5
    weights=np.vstack([np.ones(len(names),dtype=int),draws,*[mask[f'fold{i}'] for i in range(5)],
                       *[np.array([int(grp[n]!=g) for n in names]) for g in scenes]])
    with (OLD/'base.pkl').open('rb') as fh: bank,oldp,memo=pickle.load(fh)
    native=read(PRIOR/'B.json')['rows']
    with gzip.open(JOB/'crops.jsonl.gz','rt') as fh:
        crop_iter=iter(fh)
        pred={a:{k:{} for k in ('single','pool')} for a in ARMS}
        stages={a:{k:{} for k in STAGES[:-1]} for a in ARMS}
        origins={a:{} for a in ARMS}
        source_ids={a:{'single':{},'pre':{}} for a in ARMS}
        mult={a:collections.Counter() for a in ARMS}; anchor_rank={}
        for n in names:
            row=plan['frames'][n]
            if row:
                nt,crops=json.loads(next(crop_iter)); assert nt==n and set(crops)=={'K','Z'}
            else: crops={a:[] for a in ('K','Z')}
            raw=ref.tagged(native[n],'F')
            for arm in ARMS:
                extra=crops.get(arm,[])
                assert len(extra)==(300 if row and arm!='F0' else 0)
                assert len({x[0] for x in extra})==len(extra)
                def tagged(j,rr):
                    assert j%12==rr[0]
                    b=ref.tagged([rr],arm)[0][0]
                    return b,((arm,j),)
                decoded=[(tagged(j,r),status) for j,_,_,r,status in extra if r is not None]
                all_raw=raw+[a for a,tag in decoded]
                surviving=raw+[a for a,tag in decoded if tag=='kept']
                pr=ref.nms(surviving); nms=ref.only(pr); lids={id(b):tag[0] for b,tag in pr}
                single=top(nms)
                wbf,line,mo=member_rows(arm,n,bank,pr)
                pool=wbf[:100]
                if arm=='F0' or row is None:
                    assert nms==ref.only(bank['F'][n]) and pool==oldp[n]
                if arm=='F0' and row:
                    own=[i for i,b in enumerate(single) if lids[id(b)]==('F',row['raw_index'])]
                    assert len(own)==1
                    anchor_rank[n]=own[0]
                for k,val in zip(STAGES[:-1],(ref.only(all_raw),ref.only(surviving),nms,wbf,pool)):
                    stages[arm][k][n]=val
                origins[arm][n]=line
                mult[arm].update(mo)
                source_ids[arm]['single'][n]=[lids[id(b)] for b in single]
                source_ids[arm]['pre'][n]=[lids[id(b)] for b in nms]
                pred[arm]['single'][n]=single
                pred[arm]['pool'][n]=pool
        assert next(crop_iter,None) is None
    scores={}; classap={}; formal={}; dups={}; official={}
    for a in ARMS:
        for role,p in pred[a].items():
            k=f'{role}:{a}'
            formal[k]=ledger.eval_exact(gt,p)
            scores[k],classap[k]=ref.exact_arrays(p,gt,names,weights)
            official[k]=formal[k]['metrics']
            assert abs(scores[k][0,0,0]-100*official[k]['mAP50-95'])<1e-7
            dups[k]=duplicate_counts(p,formal[k]['winner'],gt,names)
            print('FORMAL',k,scores[k][0,0,0],flush=True)
    assert abs(scores['single:F0'][0,0,0]-42.0728)<=.000055
    assert abs(scores['pool:F0'][0,0,0]-43.30130565)<=1e-7
    aux={a:classify_stages({n:ref.only(bank[a][n]) for n in names},gt,names) for a in ('R0','D')}
    others={t:aux['R0'][t]|aux['D'][t] for t in STRICT}
    summary={}
    for a in ARMS:
        coverage={k:classify_stages(p,gt,names) for k,p in stages[a].items()}
        win=formal['pool:'+a]['winner']
        coverage['match']={t:set(win[t]) for t in STRICT}
        summary[a]=dict(availability=coverage,winner=win,single_winner=formal['single:'+a]['winner'],origins=origins[a])
    anchors={n:None for n in names}
    for (n,j),r in formal['single:F0']['winner'][.50].items():
        if anchor_rank.get(n)==r: anchors[n]=j
    delta={};common_len={}
    for a,b in (('Z','F0'),('Z','K'),('K','F0')):
        u,v=pred[a]['pool'],pred[b]['pool']
        m={n:min(len(u[n]),len(v[n])) for n in names}
        common_len[f'{a}-{b}']=float(100*(c.E.metrics(gt,{n:u[n][:m[n]] for n in names})['mAP50-95']-
                                         c.E.metrics(gt,{n:v[n][:m[n]] for n in names})['mAP50-95']))
        for role in ('single','pool'):
            x,y=role+':'+a,role+':'+b
            dd=ref.delta_summary(scores[x]-scores[y])
            by=classap[x]-classap[y]
            top2=np.argsort(-by,kind='stable')[:2]
            delta[x+'-'+b]=dict(dd,drop_classes=[ref.CLASSES[t] for t in top2],
                              without_two_largest_gain=float(np.delete(by,top2).mean()))
    choose=(scores['pool:K'][0,:,0]>scores['pool:F0'][0,:,0])[None,:,None]
    delta['pool:Z-best']=ref.delta_summary(scores['pool:Z']-np.where(choose,scores['pool:K'],scores['pool:F0']))
    ev={}; events={}
    for b in ('F0','K'):
        ev[b],events[b]=differences(summary['Z'],summary[b],plan['frames'],others,grp,gt,anchors,dims)
    best=delta['pool:Z-best']; base=delta['pool:Z-F0']
    passed={'pool_actual_gain':bool(base['point'][0]>=.10 and best['point'][0]>0),
            'best_pool_interval_and_folds':bool(best['ci95'][0][0]>0 and sum(x>0 for x in best['folds'][0])>=4)}
    for b in ('F0','K'):
        ss=delta['single:Z-'+b];ww=delta['pool:Z-'+b];readout=ev[b];th=readout['threshold']
        passed[b+':single_and_risk']=bool(ss['point'][0]>0 and ss['point'][9]+ss['point'][10]>=0 and
            ww['point'][9]+ww['point'][10]>=0 and ww['mAP10']>0 and ww['point'][1]>=-.10 and common_len['Z-'+b]>0)
        a=readout['independent_gain']; l=readout['independent_loss']
        passed[b+':strict_independent']=bool(sum(v['single_net'] for v in th.values())>0 and a['count']>l['count'] and a['scenes']>=5)
    th=ev['F0']['threshold']
    passed['F0:damage_limit']=all(th[t]['loss_fraction'] is not None and th[t]['loss_fraction']<=.05 for t in ('0.9','0.95'))
    passed['F0:strict_crop_link']=sum(th[t]['local_independent_gain'] for t in ('0.9','0.95'))>=1
    decision='MATURE_REVIEW_ONLY' if all(passed.values()) else 'STOP'
    write(JOB/'formal.json.gz', {a:{j:{n:[s.row(b) for b in p] for n,p in v.items()} for j,v in d.items()} for a,d in pred.items()})
    write(JOB/'lineage.json.gz',dict(
        members={a:{n:[[tag[0] for _,tag in z] for z in line] for n,line in d.items()} for a,d in origins.items()},
        ids=source_ids,anchors=anchors,
        matches={k:{str(t):[[n,j,i] for (n,j),i in v.items()] for t,v in z['winner'].items()} for k,z in formal.items()},
        stage_gt={a:{k:{str(t):sorted(vals) for t,vals in data.items()} for k,data in v['availability'].items()} for a,v in summary.items()},
        events=events))
    np.savez(JOB/'ap_arrays.npz',**scores)
    write(JOB/'report.json',dict(decision=decision,gates=passed,comparisons=delta,common_length_delta_pp=common_len,
          metrics=official,per_class_mAP_pp={k:v.tolist() for k,v in classap.items()},classes=list(ref.CLASSES),
          strict_evidence=ev,duplicate_fp=dups,same_F_family_cluster_multiplicity={k:dict(v) for k,v in mult.items()},
          scope='B700 reused development evidence, policy-level contrast only'))
    print('DECISION',decision,passed,flush=True)


if __name__=='__main__':
    {'plan':plan,'score':run}[sys.argv[1]]()
