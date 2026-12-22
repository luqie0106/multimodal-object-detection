"""Read-only discovery of actual approved N2 formal specs, after real corrected GPU smoke."""
from copy import deepcopy
from pathlib import Path

from admission import checked_read,digest,pin
from receipts import stable,gpu_complete
from upstream import CONTRACT

AUTH='Sentinel_17421a51258c8191a5cd776a6cafdb85'
SMOKE='dot-night-1222-n2-mask-smoke-lock-r2'
SMOKE_SPEC='1984cdedfa78b819c62f90be25296d1c42a9bfb87c34f3c471e83eaedfb39747'
SOURCES={'n2_entry.py':'8463feb64e4ce6afb3fd7f49d989934c69f6829dc96f52aa4c84407bc8d823c1',
         'n2_model.py':'56c5f3890af51cc66a72716134bbb3065f2e81edc8cdeedd121d59aa08a3c073',
         'n2_smoke.py':'27db8c1caf1108b70e773db5d9fb2cdcbd6ae49e4f14fe30dd9ad66be86714fd',
         'n2_export.py':'7dba36fa769a8c32f9b49cdaaa50eb2436b28e87a32c2d0fc61576e314d0c241',
         'n2_lifecycle.py':'cbcd6a1e148076ea3deed4beeb292a83dc096d199746d16600845be70774e5c8'}
PARENT='5dbd68eec9dd39a4bf3ec5100545016cac3cf46dda3ab31eb1fef800d915a9d1'
DONOR='73cbd0190fcbe3ba339921fbce2c3a0b6bb9126c9a133c85e43a2a8e060a109e'
TRAIN='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'


def extend(q,policy,night_dir):
    result=deepcopy(policy); d=Path(night_dir)/'n2'; w=Path.home()/'projects/mmd'
    if not any(r['spec']['id']==SMOKE and r['status']=='done' for r in q['tasks']):
        return result
    sp=pin(d/'smoke-lock-r2-fifo-spec.json',SMOKE_SPEC)
    h,g=gpu_complete(q,SMOKE,sp)
    if (g.get('outcome')!='N2_GPU_SMOKE_COMPLETE' or g.get('only_smoke') is not True
        or g.get('fp32') is not True or g.get('batch')!=2 or g.get('engineering_restore_ticks')!=[1,2]
        or g.get('loss_gradient_differ') is not True or g.get('signal_identified') is not True
        or g.get('source_sha256')!=SOURCES['n2_entry.py'] or not 0<g.get('peak_reserved',0)<=int(7.6*2**30)):
        raise ValueError('corrected N2 scratch not scientifically accepted')
    source=d/'source-lock-r2'
    for n,sha in SOURCES.items():
        if digest(checked_read(source/n))!=sha:raise ValueError('N2 trainer source drift')
    for group,arms in [('N2a','OC'),('N2b','TS')]:
        for arm in arms:
            task='dot-night-1222-n2-mask-'+arm.lower()
            s=d/f'formal-{arm}-fifo-spec.json'; p=d/'permits'/(task+'.json')
            if not s.is_file() or not p.is_file():
                continue # mandatory prereq absent is WAIT, not early plan closure
            sd,ss=stable(s); pd,perm=stable(p)
            t=d/'formal'/arm; py=Path.home()/'miniconda3/envs/fusion/bin/python'; ent=source/'n2_entry.py'
            stages={f'{arm}-fit':'train',f'{arm}-blind-H600':'export'}
            expected=dict(authorization=AUTH,task_id=task,arm=arm,stages=stages,task_dir=str(t),
                          sources=SOURCES,parent_sha256=PARENT,donor_sha256=DONOR,train_sha256=TRAIN,
                          scientific_contract=CONTRACT,smoke_terminal_sha256=h,relative_updates=7000,
                          no_time_hard_limit=True,heldout_only_after_full=True)
            if perm!=expected or ss.get('authorization')!=AUTH or ss.get('id')!=task or ss.get('gpu') is not True:
                raise ValueError('N2 formal permit/spec drift')
            if (ss.get('directory')!=str(t) or ss.get('cwd')!=str(w) or
                ss.get('terminal_receipt')!=str(t/'terminal.json') or ss.get('requires_artifacts')!=[
                    dict(task_id=SMOKE,path=sp['terminal_receipt'],sha256=h,accepted_result='COMPLETED')]):
                raise ValueError('N2 native custody/parent linkage mismatch')
            for stage,(name,mode) in zip(ss['stages'],stages.items()):
                def argv(a):
                    return [str(py),'-Bu',str(ent),mode,'--root',str(d),'--arm',arm,'--task-dir',str(t),'--task-id',task,
                            '--native-stage',name,'--permit',str(p),'--permit-sha',pd,'--action',a,'--arm-output',str(t)]
                if stage.get('name')!=name or stage.get('argv')!=argv('start') or stage.get('resume_argv')!=argv('resume'):
                    raise ValueError('N2 native phase argv mismatch')
            if len(ss['stages'])!=2:
                raise ValueError('N2 native has extra/missing stages')
            result['groups'][group]['arms'][arm]=dict(arm=arm,spec_path=str(s),spec_sha256=sd,task_id=task,
                    family='n2',score_path=str(t/'score/complete.json'))
    return result
