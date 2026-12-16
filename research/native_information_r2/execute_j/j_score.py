"""J grading: reused Q/E05 scorer, frozen six arms and conditional effect gates."""
from pathlib import Path
import hashlib
import importlib.util
import os
import pickle
import sys
import numpy as np
from types import SimpleNamespace
from collections import Counter
from j_guide import ARMS

ROOT=Path.cwd().resolve()
JOB=Path(os.environ['J_JOB']).resolve()
Q=ROOT/'runs/research/native-q-20261216a/src/score.py'
QSHA='911010e8444888372f3fc680d5651cebab50935668b12193e14ebebb76e15acf'


def scorer():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('J grader must be CPU only')
    assert hashlib.sha256(Q.read_bytes()).hexdigest()==QSHA
    spec=importlib.util.spec_from_file_location('q_score_verified',Q)
    u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)
    u.JOB=JOB  # Q files and historical baselines are always read-only.
    return u


def shared_gates(ss,w,length_matched,readout):
    return dict(single=ss['point'][0]>0 and ss['point'][9]+ss['point'][10]>=0,
                pool=w['point'][0]>=.10 and w['ci95'][0][0]>0 and sum(x>0 for x in w['folds'][0])>=4,
                risk=w['mAP10']>0 and w['point'][1]>=-.10 and w['point'][9]+w['point'][10]>=0 and length_matched>0,
                new_geometry=(readout['single_net_strict']>0 and readout['independent_gain']>readout['independent_loss']
                              and readout['independent_scenes']>=5))


def score(u):
    c=u.c
    names,gt,_=c.annotation('B')
    assert len(names)==700
    _,grp,draws,masks=c.partition(names,gt,'B')
    weights=np.vstack([np.ones(700,dtype=int),draws,*[masks[f'fold{i}'] for i in range(5)],
                       *[np.array([int(grp[n]!=s) for n in names]) for s in sorted(set(grp.values()))]])
    ident=c.read(JOB/'inputs.json')
    meta=c.read(JOB/'native.json')
    assert c.read(JOB/'admission.json')['passed'] and meta['images']==700 and meta['checkpoint_sha']==u.CKSHA
    assert meta['depth_any'] and meta['actual_j_value_effect'] and ident['scenes_sha256']==c.sha(c.SCENES)
    p=JOB/'native.npz'
    assert meta['artifact_sha']==c.sha(p)
    z=np.load(p,allow_pickle=False)
    assert z['stems'].tolist()==names and tuple(z['arms'])==ARMS
    rr,ll,flat,grid,query,counts,fmt=[z[k] for k in ('rows','lens','flat','grid','query','counts','fmt')]
    z.close()
    assert rr.shape==(700,6,300,6) and flat.shape==(700,6,300) and grid.shape==(700,300)
    assert counts.shape==(700,5,4,7) and len(fmt)==700
    assert all(len(set(i))==300 for i in grid)
    assert np.isfinite(counts).all() and np.isfinite(rr).all() and np.isfinite(query).all()
    assert ident['base_pickle_sha256']==c.sha(u.OLD/'base.pkl')
    with (u.OLD/'base.pkl').open('rb') as fp:
        bank,oldp,memo=pickle.load(fp)
    historical=c.read(u.PRIOR['F0'][0])['rows']
    single={a:{} for a in ARMS}; pools={a:{} for a in ARMS}
    raw={a:{} for a in ARMS}; pre={a:{} for a in ARMS}
    origins={a:{} for a in ARMS}; flat_single={a:{} for a in ARMS}
    view=SimpleNamespace(c=SimpleNamespace(trace=lambda per,ww:c.trace(per,ww,verify=False)),top_predictions=u.top_predictions)
    other={x:{n:u.only(bank[x][n]) for n in names} for x in ('R0','D')}
    for i,n in enumerate(names):
        for k,a in enumerate(ARMS):
            num=int(ll[i,k]);flt=flat[i,k,:num]
            assert 0<=num<=300 and np.array_equal(rr[i,k,:num,0],flt%12)
            ar=u.tagged(historical[n] if a=='F0' else rr[i,k,:num].tolist(),a)
            pr=u.nms(ar); keep=u.only(pr)
            raw[a][n]=u.only(ar);pre[a][n]=keep
            pos={id(box):tag[0][1] for box,tag in pr}
            got=u.top_predictions(keep)
            single[a][n]=got
            flat_single[a][n]=[int(flt[pos[id(box)]]) for box in got]
            if a=='F0':
                assert keep==u.only(bank['F'][n])
                pools[a][n]=oldp[n]
                origins[a][n]=[u.s.sig(m) for m in memo[n]]
            else:
                pp,mm,_=u.s.pool(view,(pr,bank['R0'][n],bank['D'][n]))
                pools[a][n]=pp;origins[a][n]=[u.s.sig(m) for m in mm]

    aps={}; metrics={}; classap={}; led={}
    for role,d in (('single',single),('pool',pools)):
        for a,pred in d.items():
            k=f'{role}:{a}'; e=u.ledger.eval_exact(gt,pred)
            led[k]=e; metrics[k]=e['metrics']
            aps[k],classap[k]=u.exact_arrays(pred,gt,names,weights)
            assert abs(aps[k][0,0,0]-100*metrics[k]['mAP50-95'])<1e-7
            print('SCORE',k,aps[k][0,0,0],flush=True)
    assert abs(aps['single:F0'][0,0,0]-42.0728)<=.000055
    assert abs(aps['pool:F0'][0,0,0]-43.30130565)<=1e-7
    differences={}
    for role in ('single','pool'):
        p=role+':'
        for a,b in [(a,'F0') for a in ARMS[1:]] + [('J',a) for a in ('Rg','S','J-D','J-I')]:
            ar=aps[p+a]-aps[p+b]
            d=u.delta_summary(ar)
            by=classap[p+a]-classap[p+b]
            ids=np.argsort(-by,kind='stable')[:2]
            d.update(ci9833=np.quantile(ar[0,1:601],[.00835,.99165],axis=0).T.tolist(),
                     without_two_largest_gain=float(np.delete(by,ids).mean()),
                     drop_classes=[u.CLASSES[i] for i in ids])
            differences[p+a+'-'+b]=d
    # Compare to the stronger RGB/rotated control INSIDE each bootstrap draw, not fixed after seeing point scores.
    ctrl=aps['pool:J'][0,1:601,0]-np.maximum(aps['pool:Rg'][0,1:601,0],aps['pool:S'][0,1:601,0])
    cc=np.quantile(ctrl,[.025,.975]).tolist()
    keep={n:min(len(pools['F0'][n]),len(pools['J'][n])) for n in names}
    common=(c.E.metrics(gt,{n:pools['J'][n][:keep[n]] for n in names})['mAP50-95']-
            c.E.metrics(gt,{n:pools['F0'][n][:keep[n]] for n in names})['mAP50-95'])*100

    cf={}; caps={}
    for a in ARMS:
        for key,pred in (('raw',raw[a]),('pre',pre[a])):
            cf[key+':'+a],caps[key+':'+a]=u.threshold_coverage(pred,gt,names)
        for key in ('single','pool'):
            cf[key+':'+a]=led[key+':'+a]['coverage']
    for a in other:
        cf['pre:'+a],caps['pre:'+a]=u.threshold_coverage(other[a],gt,names)
    idx={n:i for i,n in enumerate(names)}
    df=counts[:,1,:,3].sum(axis=1)/(4*7200)
    tags={n:(fmt[i],('0' if df[i]==0 else '0-<.5' if df[i]<.5 else '>=.5')) for i,n in enumerate(names)}
    readouts={}
    for a in ARMS[1:]:
        proposed=led['pool:'+a]['winner'];reference=led['pool:F0']['winner']
        sp,s0=led['single:'+a]['winner'],led['single:F0']['winner']
        new=[];lost=[];allwins={};formal_by_strata=Counter()
        for t in u.STRICT:
            shared=cf['pre:R0'][t]|cf['pre:D'][t]
            add=proposed[t].keys()-reference[t].keys()
            sub=reference[t].keys()-proposed[t].keys()
            for mode,events in (('rescued',add),('lost',sub)):
                for n,g in events:
                    short=1024*min(gt[n][g].xywh[2:]); b='<16' if short<16 else '16-<32' if short<32 else '>=32'
                    fmt_n,ok_n=tags[n]
                    formal_by_strata.update(f'{t}:{mode}:{s}' for s in ('format:'+fmt_n,'valid:'+ok_n,'short_px:'+b))
            p0,pn=cf['pre:F0'][t],cf['pre:'+a][t]
            na=(add&pn)-(p0|shared); lo=(sub&p0)-(pn|shared)
            new.extend((n,g,t,any(v[0]==a for v in origins[a][n][proposed[t][n,g]])) for n,g in sorted(na))
            lost.extend((n,g,t,any(v[0]=='F' for v in origins['F0'][n][reference[t][n,g]])) for n,g in sorted(lo))
            allwins[str(t)]=dict(pool_new=len(add),pool_lost=len(sub),existing_edge_wins=len(add-na),
                     new_native_no_pool_win=len((pn-(p0|shared))-proposed[t].keys()),
                     old_tp_lost_but_remaining_edge=len(sub&cf['pool:'+a][t]),
                     single_new=len(sp[t].keys()-s0[t].keys()),single_lost=len(s0[t].keys()-sp[t].keys()))
        def strata(items):
            out=Counter()
            for n,g,t,_ in items:
                short=1024*min(gt[n][g].xywh[2:])
                s='<16' if short<16 else '16-<32' if short<32 else '>=32'
                fmt,valid=tags[n]
                out.update(('format:'+fmt,'valid:'+valid,'short_px:'+s))
            return dict(out)
        readouts[a]=dict(independent_gain=len(new),independent_loss=len(lost),independent_scenes=len({grp[k[0]] for k in new}),
                         unique_gt_new=len({(n,g) for n,g,t,b in new}),new_in_treatment_cluster=sum(x[-1] for x in new),
                         other_cluster_rescue=len(new)-sum(x[-1] for x in new),
                         single_net_strict=sum(len(sp[t])-len(s0[t]) for t in u.STRICT),
                         strict_thresholds=allwins,strata_new=strata(new),strata_lost=strata(lost),formal_by_strata=dict(formal_by_strata),
                         no_edge50_new_scenes=len({grp[n] for n,g in cf['pre:'+a][.5]-cf['pre:F0'][.5]}))
        u.save('ledger_'+a,dict(new=new,lost=lost))

    checks=shared_gates(differences['single:J-F0'],differences['pool:J-F0'],float(common),readouts['J'])
    checks['rgb_and_rotation']=cc[0]>0 and all(differences[f'{r}:J-{a}']['point'][0]>0
                                               for r in ('single','pool') for a in ('Rg','S'))
    checks['preserve_both_conditionals']=all(differences['pool:J-'+a]['point'][0]>=0 for a in ('J-D','J-I'))
    # Closure can recommend only the frozen J main arm, and does not authorize transfer.
    decision='MATURE_REVIEW_ONLY' if all(checks.values()) else 'STOP'
    u.save('origins_and_matches',{k:{'sources':origins[k],'flat':flat_single[k],
          'ledgers':{j:{str(t):[[n,i,r] for (n,i),r in m.items()] for t,m in led[j+':'+k]['winner'].items()}
                     for j in ('single','pool')}} for k in ARMS})
    np.savez(JOB/'ap_arrays.npz',**aps)
    c.write(JOB/'report.json',dict(scope='B700 development only',decision=decision,checks=checks,
       metrics=metrics,differences=differences,J_over_max_Rg_S_pool_ci95=cc,equal_length_J_pool_pp=float(common),
       independent_and_damage=readouts,
       arm_level_sums=counts.sum(axis=0).tolist(),
       stat_columns=['modified_interpolation','RGB_valid','IR_valid','Depth_valid','BL_L1',
                     'mean_channel_value_L1_total','actual_changed_values'],
       depth_format_hist=dict(Counter(fmt.tolist())),depth_vote_fraction_hist=dict(Counter(v for _,v in tags.values())),
       availability={k:{str(t):len(z) for t,z in v.items()} for k,v in cf.items()},
       max_same_class_match_capacity={k:{str(t):v for t,v in d.items()} for k,d in caps.items()}))


if __name__=='__main__':
    u=scorer()
    if sys.argv[1:] == ['admit']:
        u.admit()
    elif sys.argv[1:] == ['score']:
        score(u)
    else:
        raise SystemExit('admit or score only, approved B700 service')
