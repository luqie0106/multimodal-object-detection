"""One-off CPU successor for the known RF Lightning kth_value sentinel failure.

Reconstruct the exact previous global source identity using three pinned old
hashes. All other source bytes, DEIM inputs and its full checkpoint must still
match. Preserve original records; re-admit the unchanged DEIM result explicitly.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from r11_deim import write_json
from r12_deim_recover import code_identity, digest

ROOT=Path(__file__).resolve().parent
OLD_HASHES={
    'mmd_r12_rfdetr.json':'4662E9A6964C31AC33BAFC7565434E1B65F9E83FFF15B33470CD5CF22D5C62DE',
    'run_mmd_r12_windows.ps1':'A2184C0D4B79279DA7BA4EBF4D508FC300217B9A85E37D79B14C52F78B80275B',
    'r12_rf_runtime.py':'E3EAA6C32FBF4745AB103CB1E8FE58CE4326505E26CC8E4D374D0D8337B35DBC',
    'r12_rfdetr.py':'0B059FC1261C9259E9F86C0E0E5B630CB87FDC7D793C5D22A4827B5E5C940087',
}


def previous_identity(root):
    source=(root/'run_mmd_r12_windows.ps1').read_text(encoding='utf-8')
    files=[]
    for variable in ('commonFiles','deimFiles','rfFiles'):
        block=re.search(r'\$'+variable+r'=@\((.*?)\)',source,re.S)
        if not block: raise ValueError('Cannot read source identity list: '+variable)
        files.extend(re.findall(r"'([^']+)'",block[1]))
    if not set(OLD_HASHES)<=set(files): raise ValueError('Unexpected source identity contract')
    joined='\n'.join(f'{name}={OLD_HASHES.get(name) or digest(root/name).upper()}' for name in files)
    return sha256(joined.encode('utf-8')).hexdigest().upper()


def inspect_deim(root,name,profile):
    result=subprocess.run([sys.executable,str(root/'r11_deim.py'),'inspect','--name',name,'--profile',profile],
        cwd=root,text=True,encoding='utf-8',capture_output=True,
        env={**os.environ,'PYTHONIOENCODING':'utf-8'})
    if result.returncode:
        raise ValueError('DEIM checkpoint inspection failed:\n'+result.stdout+'\n'+result.stderr)
    rows=[line[len('R11_DEIM_CHECKPOINT '):] for line in result.stdout.splitlines() if line.startswith('R11_DEIM_CHECKPOINT ')]
    if len(rows)!=1: raise ValueError('Expected one DEIM checkpoint inspection record')
    return json.loads(rows[0])


def recover(source_id,new_id,root=ROOT,kind='Queue'):
    for value in (source_id,new_id):
        if not re.fullmatch(r'\d{8}-\d{6}',value): raise ValueError('Invalid JobId')
    if source_id==new_id: raise ValueError('Use a fresh successor JobId')
    if kind not in ('Queue','DEIMOnly'): raise ValueError('Unsupported successor kind')
    read=lambda p:json.loads(p.read_bytes())
    jobs=root/'runs/val/mmd-r12-jobs';old=jobs/f'job-{source_id}';new=jobs/f'job-{new_id}'
    if new.exists(): raise FileExistsError(new)
    plan=read(old/'plan.json');stages=read(old/'stages.json')
    if (plan['kind']!='Queue' or not plan['auto_admit'] or plan['code_identity']!=previous_identity(root)
            or (old/'exit_code.txt').read_text(encoding='utf-8').strip()!='80'):
        raise ValueError('Known RF failure source identity/kind/exit differs; no migration permitted')
    failed='rf-M-768-b2-a8-smoke1'
    if stages[failed]['success'] or stages[failed]['code']!=1:
        raise ValueError('Expected first RF smoke checkpoint failure')
    allowed={'deim-cpu-preflight','rf-cpu-preflight','rt-views-collect','rt-views-score',failed,
        'deim-L-1024-b2-preflight','deim-L-1024-b2-smoke1','deim-L-1024-b2-smoke2','deim-L-1024-b2-preview'}
    if any(label not in allowed and not re.fullmatch(r'deim-L-1024-b2-inspect-[0-9a-f]{8}',label) for label in stages):
        raise ValueError('Unexpected completed or failed stage outside the known RF first-save failure')
    failure=root/stages[failed]['dir']
    if (failure/'exit_code.txt').read_text(encoding='utf-8').strip()!='1':
        raise ValueError('RF failed stage exit record differs')
    process=read(failure/'process.json')
    if not process['CleanupOk'] or process['ActiveProcessesAfterCleanup']!=0:
        raise ValueError('RF child processes were not fully cleaned up')
    trace=(failure/'stderr.log').read_text(encoding='utf-8')
    if not all(x in trace for x in ('Nonfinite or non-FP32 resumable tensor','ModelCheckpoint','kth_value','torch.float32')):
        raise ValueError('Traceback is not the known kth_value sentinel failure')
    # The failing save hook raises before Lightning writes the new checkpoint.
    # Preserve any unexpected payload and stop rather than guess its completeness.
    rf_run=root/'runs/rgbdt'/f'mmd-r12-rf-M-768-b2-a8-{source_id}-smoke'
    if rf_run.exists() and any(p.suffix in ('.ckpt','.pth','.pt') for p in rf_run.rglob('*')):
        raise ValueError('Unexpected RF checkpoint payload; preserve and inspect before recovery')
    marker=read(old/'deim-admission.json');profile=marker['profile']
    identity_parts=[plan['code_identity'],profile,digest(root/'runs/data/mmd-r11-coco/manifest.json').upper(),
                    digest(root/'weights/pretrained/deim/registry.json').upper()]
    if marker['identity']!=':'.join(identity_parts): raise ValueError('Original DEIM admission identity differs')
    if marker['job_id']!=source_id: raise ValueError('DEIM admission was not produced by the failed source Job')
    for label,expected in ((f'deim-{profile}-smoke1',75),(f'deim-{profile}-smoke2',75),(f'deim-{profile}-preview',0)):
        row=stages[label];folder=root/row['dir'];proc=read(folder/'process.json')
        if not row['success'] or row['code']!=expected or (folder/'exit_code.txt').read_text(encoding='utf-8').strip()!=str(expected) or not proc['CleanupOk'] or proc['ActiveProcessesAfterCleanup']!=0:
            raise ValueError('Original DEIM smoke/export stage is not complete: '+label)
    checked=inspect_deim(root,marker['run'],profile)
    if checked!=marker['checkpoint'] or checked['completed_epochs']!=2:
        raise ValueError('DEIM full checkpoint differs from admitted state')
    # Stage logs live in a timestamped directory; the exported payload has the
    # fixed per-profile path used by SmokeDEIM.
    preview_dir=old/f'deim-{profile}-preview'
    report=read(preview_dir/'report.json')
    if (report!=marker['preview'] or report['images']!=24 or report['checkpoint_sha256']!=checked['checkpoint_sha256']
            or digest(preview_dir/'candidates.json.gz')!=report['candidate_sha256']):
        raise ValueError('DEIM preview/checkpoint candidate identity differs')
    reused={}
    for label in ('rt-views-collect','rt-views-score'):
        row=stages[label];folder=root/row['dir'];proc=read(folder/'process.json')
        if not row['success'] or row['code']!=0 or (folder/'exit_code.txt').read_text(encoding='utf-8').strip()!='0' or not proc['CleanupOk']:
            raise ValueError('RT stage is not successful: '+label)
        reused[label]=deepcopy(row)
    rt=old/'rt-views'
    if not rt.exists():
        inherited=read(old/'recovery.json');rt=Path(inherited['rt_artifacts'])
        if digest(rt/'score.json')!=inherited['source_score_sha256']: raise ValueError('Inherited RT score changed')
    score=read(rt/'score.json')
    if score['images']!=600 or not score['baseline_parity']['passed']: raise ValueError('Invalid RT score')
    for name,expected in score['source_sha256'].items():
        if digest(root/name)!=expected: raise ValueError('RT source changed: '+name)
    for name,expected in score['prediction_sha256'].items():
        if digest(rt/'predictions'/name)!=expected: raise ValueError('RT predictions changed: '+name)
    for view,report in score['extra_views'].items():
        if digest(rt/view/'candidates.json.gz')!=report['candidate_sha256']: raise ValueError('RT raw candidate changed: '+view)
    next_plan=deepcopy(plan);next_plan.update(job_id=new_id,kind=kind,rf_profile='',code_identity=code_identity(root))
    migrated=deepcopy(marker);identity_parts[0]=next_plan['code_identity'];migrated['identity']=':'.join(identity_parts)
    migrated['migration']={'source_job':source_id,'source_identity':marker['identity'],
        'reason':'Only pinned RF runtime/adapter/launcher and resolution recipe changes; unchanged DEIM checkpoint/inputs/source verified'}
    evidence={'source_job':source_id,'successor_job':new_id,'failure':'rf-modelcheckpoint-sentinel',
        'source_plan_sha256':digest(old/'plan.json'),'source_stages_sha256':digest(old/'stages.json'),
        'original_code_identity':plan['code_identity'],'current_code_identity':next_plan['code_identity'],
        'allowed_prior_source_sha256':OLD_HASHES,'source_deim_admission_sha256':digest(old/'deim-admission.json'),
        'verified_deim_checkpoint':checked,'rt_artifacts':str(rt),'source_score_sha256':digest(rt/'score.json'),
        'rf_restart':'fresh run name; no checkpoint exists; original run preserved'}
    new.mkdir(parents=True)
    write_json(new/'plan.json',next_plan);write_json(new/'stages.json',reused)
    write_json(new/'deim-admission.json',migrated);write_json(new/'recovery.json',evidence)
    write_json(new/'status.json',{'state':'prepared','kind':kind,'job_id':new_id,'source_job':source_id,
        'after_r10_job_id':plan['after_r10_job_id'],'detail':'Verified DEIM/RT reuse; waiting for manual launch'})
    return evidence


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-job',required=True);p.add_argument('--new-job',required=True)
    p.add_argument('--kind',choices=('Queue','DEIMOnly'),default='Queue')
    a=p.parse_args();print(json.dumps(recover(a.source_job,a.new_job,kind=a.kind),indent=2))
