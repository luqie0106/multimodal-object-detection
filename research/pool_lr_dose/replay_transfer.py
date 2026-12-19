"""One frozen L E6 transfer diagnosis. Invocation needs separately signed native CPU guard."""
import gzip
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from flat_ingress import native_ingress
from stage_trace import (paired_lineage, flags, one_member_tuple,
                         fixed_member_coordinates, exact_image_winners)

CPU=1080
WALL=1500
RAM=4<<30
DISK=int(.45*(1<<30))
THRS=(.50,.75,.90,.95)
ARMS=('NATIVE','FULL')
SOURCE='1c5ef9c156c7dfece7247d63b826276967b7bd9fc9b0ed2384f3a9100142525e'
PREV='ca2b9b4eaea77d653b91bde1a5738db7fd3e581ce027b601e1856cf8387cfa93'
RESULT='fe764b5b276d7586efa0cd101545171596628f0ec7a5f4f22559fb261e7c27ef'
EXPORT='ca50baa60a9a62d32c1389c9dbb0538d595cf46ae9002d1ace0e114a0ac4079a'
TERMINAL='e37ca1f92493bf1052fcc856d7874d452b2863ce283645766b42a5a4a4fb31c4'
AUTH='Sentinel_c37b5f04d5788191b45f0467196b8ee3'
SCORE_PY='0a7622d26b053961a130c8fce6ed5581c5222efb26254752f0ba39d452edfcc1'


def insist(ok,msg):
    if not ok: raise ValueError(msg)


def rd_gz(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def singleton_map(ms):
    d={}
    for i,m in enumerate(ms):
        k=one_member_tuple(m)
        if k is not None:
            insist(k not in d,'singleton original row appears in two clusters')
            d[k]=i
    return d


def classify(core,rec,gt,base,stages,native,full,iou):
    np=core.np
    nd,ng=stages['NATIVE'];fd,fg=stages['FULL']
    n=native;f=full
    nraw=set(rec['retained_query_flat_ids']['NATIVE'])
    fraw=set(rec['retained_query_flat_ids']['FULL'])
    dic=lambda rs:{sid:b for sid,b in rs}
    drops={'native_soft_kept':len(nraw),'full_soft_kept':len(fraw),
           'soft_id_gained':len(fraw-nraw),'soft_id_lost':len(nraw-fraw),
           'L70_id_gained':len(dic(fg).keys()-dic(ng).keys()),'L70_id_lost':len(dic(ng).keys()-dic(fg).keys())}
    sequence=('decode','L70','fused','pool','nms','eligible','final')
    cv={}
    old_both=flags(base,gt,np,THRS)[0]
    for a,ss,dd,gg in [('NATIVE',n,nd,ng),('FULL',f,fd,fg)]:
        cv[a]={k:flags(rs,gt,np,THRS)[0] for k,rs in zip(sequence,(
            list(dic(dd).values()),list(dic(gg).values()),*[ss[k] for k in sequence[2:]]),strict=True)}
    winner={a:{t:exact_image_winners(v['final'],gt,t,iou) for t in THRS} for a,v in [('NATIVE',n),('FULL',f)]}
    m=singleton_map(n['m']); fm=singleton_map(f['m'])
    old_ids,new_ids=dic(ng),dic(fg)
    ln=len(core.labels)
    owners={a:{u:i for i,u in enumerate(v['pool_owners']) if u>=0}
            for a,v in [('NATIVE',n),('FULL',f)]}
    before={i:j for j,i in enumerate(sorted(range(len(f['pool'])),key=lambda i:-f['pool'][i].confidence),1)}
    after={i:j for j,i in enumerate(sorted(range(len(f['credit'])),key=lambda i:-f['credit'][i].confidence),1)}
    finalids={id(b) for b in f['final']}
    per_l={flat:i for i,group in enumerate(f['m']) for ids in group
           if len(ids)==1 for stream,flat in ids if stream==ln}
    geo=Counter(); transitions=Counter(); local=[]; counts=Counter(drops)
    counts.update(ambiguous_clusters_NATIVE=len(n['m'])-len(m),ambiguous_clusters_FULL=len(f['m'])-len(fm),
                  unique_same_members=len(m.keys()&fm.keys()),gt=len(gt))
    for j,gtbox in enumerate(gt):
        xy=gtbox.xyxy
        full_l=[(flat,b,iou(b.xyxy,xy)) for flat,b in new_ids.items() if b.category==gtbox.category]
        for k,t in enumerate(THRS):
            root=f'{t:.2f}/{gtbox.category}'
            has=lambda a,s: bool(cv[a][s][j,k])
            n1=j in winner['NATIVE'][t];f1=j in winner['FULL'][t]
            counts[f'{root}/winner_native']+=n1;counts[f'{root}/winner_full']+=f1
            counts[f'{root}/match_rescue']+=f1 and not n1;counts[f'{root}/match_damage']+=n1 and not f1
            if n1!=f1:
                local.append((j,gtbox.category,t,'final_rescue' if f1 else 'final_damage'))
            for s in sequence:
                counts[f'{root}/{s}_rescue']+=has('FULL',s) and not has('NATIVE',s)
                counts[f'{root}/{s}_damage']+=has('NATIVE',s) and not has('FULL',s)
                counts[f'{root}/{s}_coverage_full']+=has('FULL',s)
            if not has('FULL','decode') or has('NATIVE','decode'):continue
            if old_both[j,k]:
                transitions[f'{root}/old_Bplus_fixed_covered']+=1
                continue
            transitions[f'{root}/L_decoded_new_vs_native_and_B_fixed']+=1
            stop_at=next((s for s in sequence[1:] if not has('FULL',s)),None)
            if stop_at is None and not f1:stop_at='one_to_one_competition'
            transitions[f'{root}/first_failure_{stop_at or "none"}']+=1
            if stop_at in ('pool','nms','eligible','final','one_to_one_competition'):
                # Raw pre/post rank is a diagnostic, not a no-credit scoring arm.
                linked_full=[(i,ix) for i,ix in owners['FULL'].items()
                             if f['fused'][i].category==gtbox.category
                             and any(len(z)==1 and z[0][0]==ln for z in f['m'][i])
                             and iou(f['fused'][i].xyxy,xy)>=t]
                if any(before[ix]<=100<after[ix] and id(f['credit'][ix]) not in finalids
                       for i,ix in linked_full):
                    transitions[f'{root}/linked_row_pre_rank100_lost_after_credit']+=1
                if any(after[ix]<=100 and id(f['credit'][ix]) not in finalids for i,ix in linked_full):
                    transitions[f'{root}/linked_row_post_rank100_still_lost']+=1
            if stop_at!='fused':continue
            # Scope: only true new FULL decoded presence, no native decoded or B-only coverage.
            eligible=[(flat,b,over) for flat,b,over in full_l if over>=t]
            cats=set()
            for flat,b,over in eligible:
                if flat not in per_l:
                    cats.add('not_unique_fused_source' if flat in new_ids else 'ingress_NMS70')
                    continue
                fi=per_l[flat]; key=one_member_tuple(f['m'][fi])
                if key is None:
                    cats.add('ambiguous_members')
                    continue
                ni=m.get(key)
                if ni is None:
                    cats.add('membership_different')
                    continue
                native_raw=iou(old_ids[flat].xyxy,xy) # identity is bound by fixed membership
                final_n=iou(n['fused'][ni].xyxy,xy); final_f=iou(f['fused'][fi].xyxy,xy)
                fixed=iou(fixed_member_coordinates(core,n,f,ni,fi,ln).xyxy,xy)
                if final_f<t and (over-native_raw)>(final_f-final_n):
                    cats.add('same_members_geometry_attenuation')
                    if fixed>=t:cats.add('native_score_geometry_crosses_t')
                else: cats.add('same_members_other')
            if cats:
                for c in cats:geo[f'{root}/{c}']+=1
                local.append((j,gtbox.category,t,'whole_pool_fusion_lost',sorted(cats)))
    return dict(counts=counts,first=transitions,geometry=geo,events=local)


def count_precise_totals(original,counts):
    actual=original['paired_vs_own_native']
    for i,t in zip((0,5,8,9),THRS,strict=True):
        want=tuple(actual[k][i] for k in ('old','new','loss'))
        got=tuple(sum(counts[f'{t:.2f}/{c}/{k}'] for c in range(12))
                  for k in ('winner_native','match_rescue','match_damage'))
        insist(got==want,f'official matching identity not reproduced for {t}: {got} != {want}')


def main(out,permit_path,s):
    from importlib.metadata import version
    from postproc_eval import above_cutoff
    from e05_competition_eval import iou
    from common import OUT,ROOT,HIST,MANIFEST,HOST,ASSET,POOL_ASSET,rd,ck,resources,cg,publish,sha,CORE,module
    import e6_mature_replay as old
    import lb_frozen_mature_replay as lb

    c=cg();started=time.monotonic()
    permit=rd(permit_path)
    core_aff=set(os.sched_getaffinity(0))
    insist(permit['approval']==AUTH and permit['source_bank_sha256']==SOURCE
           and permit['invocation']==os.environ.get('INVOCATION_ID') and len(permit['invocation'])==32
           and [permit[x] for x in ('cpu_seconds','wall_seconds','ram_bytes','disk_bytes','cuda')]
               ==[CPU,WALL,RAM,DISK,False]
           and core_aff=={6} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
           and 'MMD_GPU_LOCK_FD' not in os.environ
           and int((c/'memory.max').read_text())==RAM and int((c/'memory.swap.max').read_text())==0,
           'requires genuinely bound original isolated resource guard')
    Gd=module(ck(HOST,ASSET[HOST]),'approved_original_runtime_guard')
    guard=Gd.RuntimeGuard(lambda x:print(json.dumps(x),flush=True))
    def usage():
        q=resources(c)
        return dict(**q,active_wall_s=time.monotonic()-started,
                    disk_bytes=sum(p.stat().st_size for p in out.glob('*') if p.is_file()))
    def check(projected=0):
        guard.check();q=usage()
        active=rd(ROOT/'runs/ops/training-queue/state.json')
        insist(not active.get('release_fence') and not any(z['status']=='running' for z in active['tasks']),
               'higher-priority native FIFO resumed; preserve the CPU study evidence, do not occupy core/IO')
        insist(q['cpu_s']+projected<CPU-8 and q['active_wall_s']+projected<WALL-12
               and not q['swap_now'] and q['disk_bytes']<DISK,'frozen budget cannot cover the next phase')
    check()
    p=s.sealed()
    seal,bank,_=p
    insist(seal['bank_sha256']==SOURCE,'sealed L precision bank changed')
    ck(OUT/'export-seal.json',EXPORT)
    ck(OUT/'score-terminal.json',TERMINAL)
    result=rd(ck(OUT/'score-result.json',RESULT))
    previous=rd(ck(HIST/'complete.json',PREV))
    # GT hashes and scorer happen only after successful label-free parity gate.
    for f,h in POOL_ASSET.items():
        if f.name!='truth.json.gz':ck(f,h)
    env=old.read(old.MANIFEST)['environment']
    insist({k:version(k) for k in env}==env and sha(CORE)==old.CORE_SHA,'frozen mature runtime')
    core=old.mod(CORE,'exact_original_same_s0')
    e6,_=old.bank(core)
    b=lb.swb(core)
    b_raw=old.read(ck(lb.B/'export/fusion-raw300.json',lb.B_SHA))
    manifest=rd(MANIFEST)['images']
    insist(len(manifest)==600 and [Path(z['file_name']).stem for z in manifest]==core.stems,'actual manifest scope')
    keep={};full_blocks={};counts={}
    for pool in old.ANCHORS:
        keep[pool]={}
        for arm in ('B','LB'):
            gz=ck(HIST/'ledger'/f'{pool}-{arm}.json.gz',previous['pools'][pool]['arms'][arm]['prediction_sha256'])
            keep[pool][arm]=core.take(rd_gz(gz))
        counts[pool]={k:Counter() for k in ('counts','first','geometry')}
    out.mkdir(exist_ok=False)
    truth=None
    prefix_stages=[];prefix_events=[]
    def compare(block,offset,ledger):
        nonlocal truth
        local=[]
        for j,z in enumerate(block,offset):
            r=manifest[j];k=Path(r['file_name']).stem
            insist((z['image_id'],z['image'],z['width'],z['height'])==(r['id'],r['file_name'],r['width'],r['height']),
                   'archived frame identity')
            xs_by={}
            b_rows=b_raw['rows'][k]
            b_obj=[core.Box(int(rr[0]),tuple(rr[1:5]),float(rr[5])) for rr in b_rows]
            origin_b={id(q):rr[6]*12+rr[0] for rr,q in zip(b_rows,b_obj,strict=True)}
            traced_b=core.nms(b_obj,.7)
            insist(traced_b==b[k] and all(id(q) in origin_b for q in traced_b),
                   'B exact nms, identity or immutable stream mismatch')
            pending={}
            for arm in ARMS:
                xs_by[arm]=native_ingress(z,arm,px_rows=s.px_rows,unpack=core.E.unpack,nms=core.nms,
                                          old_ingress=e6[k] if arm=='NATIVE' else None)
            for name,(_,total,refsha) in old.ANCHORS.items():
                block_start=(j//30)*30
                if name not in full_blocks or full_blocks[name][0]!=block_start:
                    gz=OUT/'scoring'/f'{name}-FULL-{block_start:03}.json.gz'
                    st=rd(gz.with_suffix('.seal.json'))
                    insist(st['scope']==name+'-FULL' and st['source_bank_sha256']==SOURCE and
                           st['stems']==core.stems[block_start:block_start+30],'FULL legacy block identity')
                    full_blocks[name]=block_start,core.E.unpack(rd_gz(ck(gz,st['sha256'])))
                core.switch(name)
                insist(len(core.labels)==25 and float(core.ww.sum())==total and core.labels.count('C3')==1,
                       'mature source roles changed')
                original=core.ww
                try:
                    core.ww=core.np.r_[original,2.,2.]
                    paired={}
                    for arm in ARMS:
                        ll=xs_by[arm][1];ps=[v[k] for _,v,_ in core.streams]
                        ids=[list(range(len(v))) for v in ps]+[[i for i,_ in ll],[origin_b[id(r)] for r in traced_b]]
                        paired[arm]=paired_lineage(core,ps+[[r for _,r in ll],b[k]],ids,k,above_cutoff)
                        ref=(keep[name]['LB'][k] if arm=='NATIVE' else full_blocks[name][1][k])
                        insist(paired[arm]['final']==ref,
                               f'canonical S0 row mismatch {name} {arm} image index={j}')
                    if truth is not None:
                        stats=classify(core,z,truth[k],keep[name]['B'][k],xs_by,paired['NATIVE'],paired['FULL'],iou)
                        for field,q in counts[name].items():q.update(stats[field])
                        if stats['events']:
                            local.append([name,j,stats['events']])
                    else:
                        pending[name]=(xs_by,paired['NATIVE'],paired['FULL'])
                finally:core.ww=original
            if truth is None:prefix_stages.append((j,z,pending))
            if j%8==7:check()
        if ledger is not None:
            for row in local:ledger.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    with gzip.open(bank,'rt') as f:
        start=time.monotonic();c0=usage()['cpu_s']
        head=[json.loads(next(f)) for _ in range(32)]
        compare(head,0,None)
        d=usage()['cpu_s']-c0
        projected=max(d,time.monotonic()-start)*568/32*1.20+90
        check(projected)
        # Live gate physically and logically precedes the first GT read.
        publish(out/'admission.json',dict(outcome='PREFIX32_NO_LABELS_EXACT_ALL_FOUR',
                same_predictions=128,projected_remaining_s=projected,resource=usage(),gpu=0))
        gtpath=ROOT/'runs/val/mmd-r9b/joint-v1/truth.json.gz'
        ck(gtpath,POOL_ASSET[gtpath])
        truth,_=core.E.truth_inputs(ROOT,core.spec,core.stems)
        insist(list(truth)==core.stems and sum(map(len,truth.values()))==4028,'actual old truth changed')
        # Do not recompose the expensive prefix after labels: use kept labelled reconstruction only
        # if first-prefix traces were persisted in RAM by compare's caller.
        for j,z,stats in prefix_stages:
            for name,sx in stats.items():
                r=classify(core,z,truth[core.stems[j]],keep[name]['B'][core.stems[j]],*sx,iou)
                for field,q in counts[name].items():q.update(r[field])
                # prefix events result list is streamed with the single final writer below.
                if r['events']:prefix_events.append([name,j,r['events']])
        with gzip.open(out/'events.jsonl.gz','xt',compresslevel=1) as ledger:
            for row in prefix_events:ledger.write(json.dumps(row,separators=(',',':'))+'\n')
            prefix_stages.clear()
            for j in range(32,600,8):
                block=[json.loads(next(f)) for _ in range(min(8,600-j))]
                compare(block,j,ledger)
                check()
        insist(not f.read(),'extra row after sealed frame scope')
    for p,q in counts.items():count_precise_totals(result['pools'][p]['arms']['FULL'],q['counts'])
    check()
    publish(out/'complete.json',dict(outcome='COMPLETE_FROZEN_S0_LINEAGE',no_ap_rescore=True,
      assets=dict(full_bank=SOURCE,prior_lb=PREV,prior_metrics=RESULT),scope='native+FULL, two matched mature S0 pools',
      thresholds=THRS,counts=counts,resource=usage(),gpu=0,test1000=False,
      aggregate_published=True))


if __name__=='__main__':
    insist(len(sys.argv)==3 and os.environ.get('CUDA_VISIBLE_DEVICES')==''
           and os.environ.get('INVOCATION_ID') and os.sched_getaffinity(0)=={6},
           'no private standalone launch: native confined CPU service required')
    out,permit=map(Path,sys.argv[1:])
    insist(out.is_absolute() and permit.is_absolute() and permit.parent==out.parent
           and not out.exists(),'exact one-shot output/permit scope')
    root=Path.home()/'projects/mmd'
    prior=root/'runs/research/astra-swinl-e6-h600-precision-20261219a-r1/source'
    hist=root/'runs/research/astra-codetr-l6-b10-append-dual-20261218a'
    sys.path[:0]=[str(prior),str(hist),str(root)]
    from common import POOL_ASSET,ck,module,publish,resources,cg
    ck(prior/'score.py',SCORE_PY)
    ck(hist/'e6_mature_replay.py',POOL_ASSET[hist/'e6_mature_replay.py'])
    ck(hist/'lb_frozen_mature_replay.py',POOL_ASSET[hist/'lb_frozen_mature_replay.py'])
    s=module(prior/'score.py','actual_prior_cpu_scorer')
    try:
        main(out,permit,s)
    except BaseException as exc:
        if out.is_dir():
            publish(out/'stop.json',dict(outcome='ENGINEERING_STOP_NO_DIAGNOSTIC_INTERPRETATION',
                exception=repr(exc),resource=resources(cg()),gpu=0))
        raise
