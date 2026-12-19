"""Official S0/AP and resumable candidate-only readouts from one sealed GPU bank."""
from collections import Counter
import gzip
import json
from pathlib import Path

from pool_contract import THRESHOLDS,Row,lineage_replay,offline_relations,packet_rows
from seal_frame import digest,publish

NAMES=('REF','SLOT','BYPASS','ADD','SLOT_ATSS')
STEPS=('before_wbf','wbf_or_native','before_credit','credit_rank','nms90','top100')


def json_bytes(d):
    return (json.dumps(d,allow_nan=False,default=lambda v:v.tolist(),separators=(',',':'))+'\n').encode()


def read_block(p,prov,stems):
    seal=json.loads(p.with_suffix('.seal.json').read_bytes())
    if (seal['sha256']!=digest(p) or seal['provenance']!=prov or seal['stems']!=stems):
        raise ValueError('wrong exact CPU replay checkpoint identity')
    with gzip.open(p,'rt') as f:return json.load(f)


def write_block(p,d,prov,stems):
    if p.exists():
        raise FileExistsError('unsealed existing block cannot be silently replaced')
    b=gzip.compress(json_bytes(d),compresslevel=1,mtime=0)
    publish(p,lambda f:f.write(b))
    v=dict(sha256=digest(p),provenance=prov,stems=stems)
    publish(p.with_suffix('.seal.json'),lambda f:f.write(json_bytes(v)))


def evaluate_matching(core, ref_bank, treatment, expected_ref, release, guard, cache, provenance):
    from e05_competition_eval import Box,iou
    if release!='EXPLICIT_APPROVAL_FOR_EXACT_FOUR_ARM_CPU_REPLAY':
        raise PermissionError('requires original keeper and dedicated approved CPU phase')
    S,gt,scenes,count,keys=core.evaluation()
    stems=core.stems
    if len(stems)!=600 or any(set(x)!=set(stems) for x in (ref_bank,treatment,expected_ref)):
        raise ValueError('unsealed candidate or baseline identities')
    if 'Q32' not in core.labels or core.ww[core.labels.index('Q32')]!=2:
        raise ValueError('exact known Q32 mature x2 same-slot base required')
    B=core.labels.index('Q32')
    fixed={a:{} for a in NAMES}; matcher={a:{} for a in NAMES}
    tallies={a:Counter() for a in NAMES[1:]}
    cache=Path(cache);cache.mkdir(exist_ok=True)
    for k in range(0,len(stems),30):
        guard()
        chosen=list(stems[k:k+30])
        p=cache/f'{k:03}.json.gz'
        if not p.exists():
            bp={a:{} for a in NAMES}; ct={a:Counter() for a in NAMES[1:]}
            for i,s in enumerate(chosen,k):
                q,j=packet_rows(treatment[s],Box)
                shared={}
                stages={a:lineage_replay(core,ref_bank[s],s,B,j,q,a,shared=shared,verify=(i<32))
                        for a in NAMES}
                rf=stages['REF']
                if [r.box for r in rf['top100']]!=expected_ref[s]:
                    raise ValueError('frozen mature REF differs from archived exact final rows')
                for a in NAMES:
                    f=stages[a]['top100']
                    bp[a][s]=[[v.box.category,*v.box.xywh,v.box.confidence,list(v.ids)] for v in f]
                for a in NAMES[1:]:
                    x=stages[a]
                    counts=ct[a]
                    choices=j if a!='SLOT_ATSS' else [v for v in j if v.ids[0].startswith('J_ATSS:')]
                    counts['raw_J_rows']+=len(choices)
                    counts['exact_signature_collisions']+=x['unresolved_exact_duplicate_signature']
                    for step in STEPS:
                        counts[step+':rows']+=len(x[step])
                        inj=[r for r in x[step] if any(z.startswith('J_') for z in r.ids)]
                        counts[step+':held_J_identity']+=len({z for r in inj for z in r.ids if z.startswith('J_')})
                        data=offline_relations(rf[step],x[step],gt[s],iou)
                        raw=offline_relations(rf[step],choices,gt[s],iou)
                        for l,v in data.items():
                            for t in THRESHOLDS:
                                t=str(t)
                                counts[f'{step}:{t}:raw_J_opportunity']+=raw[l]['new_geometry'][t]
                                counts[f'{step}:{t}:J_geometry_retained']+=v['new_geometry'][t]
                                counts[f'{step}:{t}:any_joint_geometry_gain']+=v['joint_new'][t]
                                counts[f'{step}:{t}:any_joint_geometry_loss']+=v['lost'][t]
                            counts[f'{step}:conditional_existing_instance_improved']+=int(v['same_instance_kept_higher_iou'])
            d=dict(rows=bp,tallies=ct)
            write_block(p,d,provenance,chosen)
        else:d=read_block(p,provenance,chosen)
        for a in NAMES:
            if set(d['rows'][a])!=set(chosen):raise ValueError('sealed block candidate identity')
            for s,v in d['rows'][a].items():
                fixed[a][s]=[Box(int(r[0]),tuple(r[1:5]),r[5]) for r in v]
                matcher[a][s]=[r[6] for r in v]
        for a in NAMES[1:]:tallies[a].update(d['tallies'][a])

    all_ap={};risk={}
    for a in NAMES:
        guard()
        e=S.assess_arm(fixed[a],gt,stems,scenes,count,keys,None,'aux-query-'+a)
        wins=e['winners']
        witnesses=Counter()
        for (stem,j),id in keys.items():
            for b,row in enumerate(wins[id]):
                if int(row)>=0 and any(s.startswith('J_') for s in matcher[a][stem][int(row)]):
                    witnesses[f'{.50+b*.05:.2f}']+=1
        all_ap[a]=e
        risk[a]=witnesses
    return dict(geometry_attribution=tallies,formal_tp_with_J_lineage=risk,
                scores={a:dict(ap12=float(v['ap'][0,0]),ap12_iou=v['ap'][0,1:11].tolist(),
                     per_class=v['per_class'].tolist(),
                     **(dict(vs_original_Q32=core.delta(v,all_ap['REF'])) if a!='REF' else {}))
                     for a,v in all_ap.items()},
                atss_only_vs_paired_same_slot=core.delta(all_ap['SLOT_ATSS'],all_ap['SLOT']))


def evaluate_native(core,treatment,guard):
    from e05_competition_eval import Box,top_predictions,score_competition
    if set(treatment)!=set(core.stems):raise ValueError('incomplete same native AP universe')
    _,gt,*_=core.evaluation()
    banks={k:{} for k in ('Q_native','Q32','ATSS_native','RoI_native','J_ATSS','J_RoI','U','U_ATSS_ONLY')}
    for i,s in enumerate(core.stems):
        if i%30==0:guard()
        z=treatment[s];h,w,*_=z['valid_and_original_hw']
        def box(raw,c,p):
            x,y,X,Y=map(float,raw[:4])
            return Box(int(c),((x+X)/(2*w),(y+Y)/(2*h),(X-x)/w,(Y-y)/h),float(p))
        for k in ('Q_native','Q32','ATSS_native','RoI_native'):
            d=z[k+'__xyxy_score']
            banks[k][s]=top_predictions([box(v,c,v[-1]) for v,c in zip(d,z[k+'__labels'])])
        q,j=packet_rows(z,Box)
        for k in ('J_ATSS','J_RoI'):
            vals=[r.box for r in j if r.ids[0].startswith(k+':')]
            banks[k][s]=top_predictions(core.nms(vals,.7))
        qs=[r.box for r in q if r.box.confidence>=.001]
        for label,b in [('U',j),('U_ATSS_ONLY',[r for r in j if r.ids[0].startswith('J_ATSS:')])]:
            banks[label][s]=top_predictions(core.nms(qs+[r.box for r in b],.7))
    result={}
    for k,b in banks.items():
        guard()
        result[k]=score_competition(gt,b)
    return result
