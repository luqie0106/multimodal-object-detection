"""One-time CPU recovery of R12's initial DEIM DataLoader configuration failure.

Create a successor plan with the current strict source identity. Reuse only the
verified RT TTA stages; leave the original failed job and partial run untouched.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re

from r11_deim import write_json

ROOT=Path(__file__).resolve().parent


def digest(path): return sha256(path.read_bytes()).hexdigest()


def code_identity(root):
    source=(root/'run_mmd_r12_windows.ps1').read_text(encoding='utf-8')
    files=[]
    for variable in ('commonFiles','deimFiles','rfFiles'):
        block=re.search(r'\$'+variable+r'=@\((.*?)\)',source,re.S)
        if not block: raise ValueError('Cannot read launcher identity list: '+variable)
        files.extend(re.findall(r"'([^']+)'",block[1]))
    joined='\n'.join(f'{name}={digest(root/name).upper()}' for name in files)
    return sha256(joined.encode('utf-8')).hexdigest().upper()


def recover(source_id,new_id,root=ROOT,dry_run=False,failure='loader-batch'):
    for value in (source_id,new_id):
        if not re.fullmatch(r'\d{8}-\d{6}',value): raise ValueError('Invalid JobId')
    if source_id==new_id: raise ValueError('Use a new successor ID; preserve the original failed job')
    jobs=root/'runs/val/mmd-r12-jobs';old=jobs/f'job-{source_id}';new=jobs/f'job-{new_id}'
    if new.exists(): raise FileExistsError(new)
    read=lambda path:json.loads(path.read_bytes())
    plan=read(old/'plan.json');stages=read(old/'stages.json')
    failed='deim-L-1024-b2-smoke1'
    allowed={'deim-cpu-preflight','rf-cpu-preflight','rt-views-collect','rt-views-score',
             'deim-L-1024-b2-preflight',failed}
    if (plan['kind']!='Queue' or not plan['auto_admit'] or set(stages)-allowed
            or (old/'exit_code.txt').read_text(encoding='utf-8').strip()!='80'
            or stages[failed]['success'] or stages[failed]['code']!=1):
        raise ValueError('This recovery is limited to the initial DEIM-L loader-config failure')
    failure_dir=root/stages[failed]['dir']
    process=read(failure_dir/'process.json')
    if not process['CleanupOk'] or process['ActiveProcessesAfterCleanup']!=0:
        raise ValueError('Original DEIM process tree was not cleaned up')
    traceback=(failure_dir/'stderr.log').read_text(encoding='utf-8')
    expected_trace = {
        'loader-batch': ('get_rank_batch_size','yaml_config.py',
                        '`batch_size` or `total_batch_size` should be choosed one'),
        'transform-api': ('coco_dataset.py','container.py','_transform.py','NotImplementedError'),
    }[failure]
    if not all(token in traceback for token in expected_trace):
        raise ValueError('Original traceback does not match this configuration failure')
    old_run=root/'runs/rgbdt'/f'mmd-r12-deim-L-1024-b2-{source_id}-smoke'
    checkpoints=[p for p in old_run.rglob('*') if p.suffix in ('.pth','.pt','.ckpt')] if old_run.exists() else []
    if checkpoints: raise ValueError('Unexpected checkpoint in pre-epoch failure; preserve and inspect it before restarting')
    reused={}
    for label in ('rt-views-collect','rt-views-score'):
        row=stages[label]
        if row['success'] is not True or row['code']!=0: raise ValueError('RT TTA stage did not succeed: '+label)
        stage_dir=root/row['dir']
        if (stage_dir/'exit_code.txt').read_text(encoding='utf-8').strip()!='0': raise ValueError('RT exit differs')
        if read(stage_dir/'process.json')['CleanupOk'] is not True: raise ValueError('RT process cleanup failed')
        reused[label]=deepcopy(row)
    rt=old/'rt-views'
    if not rt.exists():
        parent=read(old/'recovery.json')
        rt=Path(parent['rt_artifacts'])
        if digest(rt/'score.json')!=parent['source_score_sha256']:
            raise ValueError('Previously inherited RT evidence changed')
    score=read(rt/'score.json')
    if not score['baseline_parity']['passed'] or score['images']!=600:
        raise ValueError('RT TTA score is incomplete or failed frozen baseline parity')
    for name,expected in score['source_sha256'].items():
        if digest(root/name)!=expected: raise ValueError('RT TTA source changed: '+name)
    for name,expected in score['prediction_sha256'].items():
        if digest(rt/'predictions'/name)!=expected: raise ValueError('RT TTA prediction changed: '+name)
    for view,report in score['extra_views'].items():
        if digest(rt/view/'candidates.json.gz')!=report['candidate_sha256']:
            raise ValueError('RT raw cache changed: '+view)
    # Preflight uses a profile-specific fixed directory outside the Job. Preserve
    # its old effective_config rather than letting the strict config check reject
    # the corrected representation on the successor's preflight.
    archives=[]
    for profile in read(root/'mmd_r11_deim.json')['smoke_profiles']:
        folder=root/'runs/val/mmd-r11-deim-preflight'/profile['id']
        config_path=folder/'effective_config.yml'
        if not config_path.exists(): continue
        config=read(config_path)
        if failure=='loader-batch' and not any('batch_size' in config[k] for k in ('train_dataloader','val_dataloader')): continue
        for key,batch in (('train_dataloader',profile['batch']),('val_dataloader',1)):
            if config[key].get('batch_size',config[key].get('total_batch_size'))!=batch:
                raise ValueError('Old preflight has an unexpected batch recipe: '+profile['id'])
        target=folder.with_name(folder.name+'-before-'+failure+'-fix-'+source_id)
        if target.exists(): raise FileExistsError(target)
        archives.append((folder,target))
    next_plan=deepcopy(plan);next_plan.update(job_id=new_id,code_identity=code_identity(root))
    evidence={'source_job':source_id,'successor_job':new_id,'failure':failure,'source_plan_sha256':digest(old/'plan.json'),
        'source_stages_sha256':digest(old/'stages.json'),'source_score_sha256':digest(rt/'score.json'),
        'original_code_identity':plan['code_identity'],'current_code_identity':next_plan['code_identity'],
        'rt_artifacts':str(rt),'reuse_stages':list(reused),'old_smoke_run_exists':old_run.exists(),
        'old_smoke_checkpoint_count':len(checkpoints),'restart':'fresh DEIM smoke name under successor ID; no checkpoint identity bypass'}
    evidence['preserved_preflight_directories']=[{'from':str(a),'archive':str(b)} for a,b in archives]
    if not dry_run:
        for folder,target in archives: folder.rename(target)
        new.mkdir(parents=True)
        write_json(new/'plan.json',next_plan);write_json(new/'stages.json',reused)
        write_json(new/'recovery.json',evidence)
        write_json(new/'status.json',{'state':'prepared','kind':'Queue','job_id':new_id,
            'after_r10_job_id':plan['after_r10_job_id'],'source_job':source_id,
            'detail':'Prepared successor; waiting for manual launch; no GPU task launched'})
    return evidence


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-job',required=True);p.add_argument('--new-job',required=True)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--failure',choices=('loader-batch','transform-api'),default='loader-batch')
    a=p.parse_args();print(json.dumps(recover(a.source_job,a.new_job,dry_run=a.dry_run,failure=a.failure),indent=2))
