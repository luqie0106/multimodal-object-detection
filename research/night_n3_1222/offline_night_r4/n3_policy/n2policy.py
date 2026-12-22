"""Read-only N3 discovery of R4-authorized N2 pairs. Never schedules or mutates R5."""
from copy import deepcopy
from pathlib import Path
import json
import stat

from admission import checked_read, digest, pin
from receipts import stable, gpu_complete
from upstream import CONTRACT

AUTH='Sentinel_17421a51258c8191a5cd776a6cafdb85'
SMOKE='dot-night-1222-n2-mask-smoke-lock-r2'
SMOKE_SPEC='1984cdedfa78b819c62f90be25296d1c42a9bfb87c34f3c471e83eaedfb39747'
SMOKE_TERMINAL='95fa2da3fdd5ab155f965f471fe2ce38603913e0d06498858536d131f8fb1a6d'
PROFILE='dot-night-1222-n2-mask-density-profile-r3'
PROFILE_SPEC='d63ef20f7d70e3331cdf4388c8966dadc112884824b7adc0231b53c097de1921'
GROUP_SOURCE='19410af884a8d9b5b95cad92281e24facf369c8673e9fb11bd8cf8ea03648032'
PROFILE_SOURCE='544b878a82a0a22e72fbb56b1d2de820440c04c2f9463163403f162f817160f9'
CENSUS='c7c7808126b12d3dd2d6451ef2147f212dcc5930d9a54de2bcd6f65966b431fc'
SOURCES={'n2_entry.py':'8463feb64e4ce6afb3fd7f49d989934c69f6829dc96f52aa4c84407bc8d823c1',
         'n2_model.py':'56c5f3890af51cc66a72716134bbb3065f2e81edc8cdeedd121d59aa08a3c073',
         'n2_smoke.py':'27db8c1caf1108b70e773db5d9fb2cdcbd6ae49e4f14fe30dd9ad66be86714fd',
         'n2_export.py':'7dba36fa769a8c32f9b49cdaaa50eb2436b28e87a32c2d0fc61576e314d0c241',
         'n2_lifecycle.py':'cbcd6a1e148076ea3deed4beeb292a83dc096d199746d16600845be70774e5c8'}
PARENT='5dbd68eec9dd39a4bf3ec5100545016cac3cf46dda3ab31eb1fef800d915a9d1'
DONOR='73cbd0190fcbe3ba339921fbce2c3a0b6bb9126c9a133c85e43a2a8e060a109e'
TRAIN='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
PAIRS={'N2a':('O','C'),'N2b':('T','S')}

def require(ok,message):
    if not ok:
        raise ValueError(message)

def exact_native(q,task,expected_spec,expected_receipt,lock_file,expected_sha=None):
    """The inherited check verifies fresh digest, spec, zero exit and kernel reacquire."""
    h,t=gpu_complete(q,task,expected_spec,expected_sha)
    row=next(r for r in q['tasks'] if r['spec']['id']==task)
    k=row['release_proof']['kernel_gpu_lock']
    st=lock_file.lstat()
    require(stat.S_ISREG(st.st_mode) and row.get('pid') is None and
            k.get('inode')==[st.st_dev,st.st_ino] and
            expected_spec['terminal_receipt']==str(expected_receipt),
            'N2 prerequisite physical R5 lock inode or terminal custody mismatch: '+task)
    return h,t

def known_r4(d):
    # Execute the exact audited canonical source in memory, not a second file
    # read after checking SHA. Only its read-only booked() validator is called.
    src=d/'source-group-r3'/'n2_group_admission_r4.py'
    raw=checked_read(src)
    require(digest(raw)==GROUP_SOURCE,'N2 R4 canonical source mismatch')
    ns={'__name__':'mmd_n2_frozen_r4_group_reader','__file__':str(src)}
    exec(compile(raw,str(src),'exec'),ns)
    require(ns['D']==d and ns['SMOKE']==SMOKE and ns['PROFILE']==PROFILE and
            ns['SS']==SMOKE_SPEC and ns['PS']==PROFILE_SPEC and ns['P0']==SMOKE_TERMINAL,
            'N2 R4 canonical scope mismatch')
    return ns['booked']

def formal_spec(d,w,py,arm,p,pd,h,dh):
    t=d/'formal'/arm
    task='dot-night-1222-n2-mask-'+arm.lower()
    cuts={f'{arm}-fit':'train',f'{arm}-blind-H600':'export'}
    ent=d/'source-lock-r2'/'n2_entry.py'
    stages=[]
    for name,mode in cuts.items():
        def cmd(a):
            return [str(py),'-Bu',str(ent),mode,'--root',str(d),'--arm',arm,'--task-dir',str(t),'--task-id',task,
                    '--native-stage',name,'--permit',str(p),'--permit-sha',pd,'--action',a,'--arm-output',str(t)]
        s=dict(name=name,argv=cmd('start'),resume_argv=cmd('resume'))
        if mode=='train':
            s['restart_checkpoint']=dict(receipt='rolling.json',generation_prefix='rolling-',exit_codes=[-9])
        stages.append(s)
    requires=[dict(task_id=k,path=str(d/v),sha256=x,accepted_result='COMPLETED') for k,v,x in
              ((SMOKE,'gpu-smoke/T-lock-r2/smoke-complete.json',h),
               (PROFILE,'gpu-smoke/density-profile-r3/density-complete.json',dh))]
    spec=dict(id=task,authorized=True,authorization=AUTH,cwd=str(w),directory=str(t),gpu=True,after=[],
              requires_artifacts=requires,terminal_receipt=str(t/'terminal.json'),complete_outcomes=['N2_FORMAL_COMPLETE'],
              env=dict(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                       PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONPATH='',TMPDIR=str(d/'tmp')),
              stages=stages)
    return cuts,spec

def extend(q,policy,night_dir):
    result=deepcopy(policy)
    d=Path(night_dir)/'n2'; w=Path.home()/'projects/mmd'; py=Path.home()/'miniconda3/envs/fusion/bin/python'
    found={task:[x for x in q['tasks'] if x['spec']['id']==task] for task in (SMOKE,PROFILE)}
    require(all(len(x)<=1 for x in found.values()),'duplicate native N2 engineering identity')
    if not all(rows and rows[0]['status']=='done' for rows in found.values()):
        return result        # engineering missing/in-flight/failed is not a clean upstream closure
    sm=pin(d/'smoke-lock-r2-fifo-spec.json',SMOKE_SPEC)
    pr=pin(d/'density-profile-fifo-spec.json',PROFILE_SPEC)
    lock=w/'runs/ops/mmd-next-stage-20261209.gpu.lock'
    h,g=exact_native(q,SMOKE,sm,d/'gpu-smoke/T-lock-r2/smoke-complete.json',lock,SMOKE_TERMINAL)
    dh,depth=exact_native(q,PROFILE,pr,d/'gpu-smoke/density-profile-r3/density-complete.json',lock)
    require(g.get('outcome')=='N2_GPU_SMOKE_COMPLETE' and g.get('only_smoke') is True and
            g.get('fp32') is True and g.get('batch')==2 and g.get('engineering_restore_ticks')==[1,2] and
            g.get('loss_gradient_differ') is True and g.get('signal_identified') is True and
            g.get('raw_intervention_measured',0)>0 and sum(g.get('native_counts') or [])>0 and
            g.get('source_sha256')==SOURCES['n2_entry.py'] and 0<g.get('peak_reserved',0)<=int(7.6*2**30),
            'corrected N2 scratch not scientifically accepted')
    require(depth.get('outcome')=='N2_GPU_DENSITY_PROFILE_COMPLETE' and depth.get('only_engineering') is True and
            depth.get('no_formal_seed') is True and depth.get('fp32') is True and depth.get('train_only') is True and
            depth.get('canvas')==[2,3,576,1024] and depth.get('dose')==14 and
            depth.get('source_smoke_sha256')==h and depth.get('fixed_census_sha256')==CENSUS and
            depth.get('profile_source_sha256')==PROFILE_SOURCE and set(depth.get('paired') or {})=={'C','T'},
            'N2 density profile science/custody mismatch')
    source=d/'source-lock-r2'
    require(all(digest(checked_read(source/n))==hx for n,hx in SOURCES.items()),'N2 trainer source drift')
    verify_booked=None
    for group,arms in PAIRS.items():
        pending=[]
        for arm in arms:
            task='dot-night-1222-n2-mask-'+arm.lower()
            s=d/f'formal-{arm}-fifo-spec.json'; p=d/'permits'/(task+'.json')
            if s.is_file() and p.is_file():
                pending.append((task,arm,s,p))
        if not pending:
            continue        # no approved/rendered arm: no synthetic closure
        gp=d/f'formal-{group}-admission.json'
        group_sha,admitted=stable(gp)
        require(admitted.get('status')=='GO' and admitted.get('group')==group and admitted.get('arms')==list(arms) and
                admitted.get('smoke_terminal_sha256')==h and admitted.get('profile_terminal_sha256')==dh,
                'N2 formal arm is not pinned to this closed pair and engineering lineage')
        if verify_booked is None:
            verify_booked=known_r4(d)
        # Recompute the booked historical forecast solely using the actual
        # measurements/nomination timestamp. Does not reevaluate now-time.
        r4=verify_booked(group)
        require(r4==json.loads(checked_read(gp)) and digest(checked_read(gp))==group_sha,
                'N2 R4 booked pair cannot be independently verified')
        for task,arm,s,p in pending:
            sd,ss=stable(s); pd,perm=stable(p)
            t=d/'formal'/arm
            stages,expected_spec=formal_spec(d,w,py,arm,p,pd,h,dh)
            expected=dict(authorization=AUTH,task_id=task,arm=arm,stages=stages,task_dir=str(t),
                          sources=SOURCES,parent_sha256=PARENT,donor_sha256=DONOR,train_sha256=TRAIN,
                          scientific_contract=CONTRACT,smoke_terminal_sha256=h,profile_terminal_sha256=dh,
                          group_admission_sha256=group_sha,relative_updates=7000,
                          no_time_hard_limit=True,heldout_only_after_full=True)
            require(perm==expected and ss==expected_spec,'N2 R4 formal permit/spec or exact two-dependency custody differs')
            result['groups'][group]['arms'][arm]=dict(arm=arm,spec_path=str(s),spec_sha256=sd,task_id=task,
                    family='n2',score_path=str(t/'score/complete.json'),
                    scorer_exit_path=str(d.parent/'night-handoff-37f6df67'/'state'/('N2'+arm+'-score-exit.json')))
    return result
