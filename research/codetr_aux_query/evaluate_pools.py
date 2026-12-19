"""CPU scorer/attribution callable. Requires future owner-authorized exact pool/banks."""
from collections import Counter
from pool_contract import THRESHOLDS,Row,lineage_replay,offline_relations,packet_rows


def evaluate_matching(core, ref_bank, treatment, expected_ref, release, guard):
    """One fixed pool, four arms, same original scorer and pinned H600 stems.

    ref_bank[stem] is a list of original source streams of immutable Row objects.
    treatment[stem] is a previously sealed per-image array mapping. No detector
    can be imported/launched here. The authenticated release and resource guard
    are supplied by the existing CPU supervisor; no CLI auto-launch is exported.
    """
    from e05_competition_eval import Box,iou
    if release != 'EXPLICIT_APPROVAL_FOR_EXACT_FOUR_ARM_CPU_REPLAY':
        raise PermissionError('this infrastructure is not authorized to score')
    names=('REF','SLOT','ADD','BYPASS')
    S,gt,scenes,count,keys=core.evaluation()
    stems=core.stems
    if len(stems)!=600 or set(stems)!=set(ref_bank) or set(stems)!=set(treatment):
        raise ValueError('expected exact authorized H600 stem set')
    if set(ref_bank)!=set(treatment) or set(stems)!=set(expected_ref):
        raise ValueError('unsealed candidate or baseline identities')
    if 'Q32' not in core.labels:
        raise ValueError('exact known Q32 mature same-slot base required')
    B=core.labels.index('Q32')
    fixed={a:{} for a in names}
    matcher={a:{} for a in names}
    tallies={a:Counter() for a in names[1:]}
    for i,s in enumerate(stems):
        if i%30==0: guard()
        q,j=packet_rows(treatment[s],Box)
        stages={a:lineage_replay(core,ref_bank[s],s,B,j,q,a) for a in names}
        rf=stages['REF']
        if [r.box for r in rf['top100']]!=expected_ref[s]:
            raise ValueError('archived B+L/Q32 mature reference fails exact row equality')
        for a in names:
            f=stages[a]['top100']
            fixed[a][s]=[v.box for v in f]
            matcher[a][s]=[v.ids for v in f]
        for a in names[1:]:
            x=stages[a]
            counts=tallies[a]
            counts['raw_J_rows']+=len(j)
            counts['exact_signature_collisions']+=x['unresolved_exact_duplicate_signature']
            for step in ('before_wbf','wbf_or_native','before_credit','credit_rank','nms90','top100'):
                counts[step+':rows']+=len(x[step])
                inj=[r for r in x[step] if any(z.startswith('J_') for z in r.ids)]
                counts[step+':held_J_identity']+=len({z for r in inj for z in r.ids if z.startswith('J_')})
                read=offline_relations(rf[step],x[step],gt[s],iou)
                raw=offline_relations(rf[step],j,gt[s],iou)
                for l,v in read.items():
                    for t in THRESHOLDS:
                        t=str(t)
                        counts[f'{step}:{t}:raw_J_opportunity']+=raw[l]['new_geometry'][t]
                        counts[f'{step}:{t}:J_geometry_retained']+=v['new_geometry'][t]
                        counts[f'{step}:{t}:any_joint_geometry_gain']+=v['joint_new'][t]
                        counts[f'{step}:{t}:any_joint_geometry_loss']+=v['lost'][t]
                    counts[f'{step}:conditional_existing_instance_improved']+=int(v['same_instance_kept_higher_iou'])
    guard()
    all_ap={};risk={}
    for a in names:
        guard()
        e=S.assess_arm(fixed[a],gt,stems,scenes,count,keys,None,'aux-query-'+a)
        w=S.ledger.eval_exact(gt,fixed[a])['winner']
        witnesses={}
        for t,win in w.items():
            # Exact final scorer winner index + raw row lineage. No GT used
            # to re-rank rows or assign an injection candidate on the GPU.
            witnesses[str(t)]=sum(any(z.startswith('J_') for z in matcher[a][g[0]][j])
                                 for g,j in win.items())
        all_ap[a]=e
        risk[a]=witnesses
    return dict(geometry_attribution=tallies,formal_tp_with_J_lineage=risk,
                scores={a:dict(ap12=float(v['ap'][0,0]),ap12_iou=v['ap'][0,1:11].tolist(),
                     per_class=v['per_class'].tolist(),
                     **(dict(paired=core.delta(v,all_ap['REF'])) if a!='REF' else {}))
                     for a,v in all_ap.items()})


def evaluate_native(core, treatment, guard):
    """Signs and formal whole strict AP from the same immutable candidate bank."""
    from e05_competition_eval import Box,top_predictions,score_competition
    if set(treatment)!=set(core.stems):raise ValueError('incomplete same native AP universe')
    _,gt,*_=core.evaluation()
    banks={k:{} for k in ('Q_native','Q32','ATSS_native','RoI_native','J_ATSS','J_RoI','U')}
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
        banks['U'][s]=top_predictions(core.nms([r.box for r in q if r.box.confidence>=.001]+[r.box for r in j],.7))
    result={}
    for k,b in banks.items():
        guard()
        result[k]=score_competition(gt,b)
    return result
