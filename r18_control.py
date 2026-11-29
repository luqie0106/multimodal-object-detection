"""Stdlib R18 authorization, immutable execution identity and final sealing."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
FILES=['mmd_r18_cascade.json','r18_cascade.py','r18_ops.py','r18_control.py','r18_score.py',
       'r18_handoff.py','r18_c2.py','run_mmd_r18_windows.ps1','r18_windows_gpu.ps1','r5a_windows_process.ps1',
       'r15_verify_bundle.py','r15_score.py','r14_astra_research.py','e05_competition_eval.py',
       'postproc_eval.py','r11_deim.py','r4b_collect_candidates.py','train_bt.py',
       'r17_astra_deim.py','r17_astra_cpu.py','r17_astra_score.py','mmd_r17_astra_deim_tail.json',
       'r15_deimv2.py','r11_deim_runtime.py','r12_deim_transforms.py','mmd_r15_deimv2.json']
OPERATIONS=['cascade_smoke','cascade_train','c2_smoke','c2_train']


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)


def fingerprint():
    files={f:sha(ROOT/f) for f in FILES}
    source=ROOT/'external/mmdetection-r18'
    for p in sorted(source.rglob('*.py')):files[p.relative_to(ROOT).as_posix()]=sha(p)
    registry=ROOT/'runs/ops/r18-preparation/setup/registry.json'
    files[registry.relative_to(ROOT).as_posix()]=sha(registry)
    frozen=ROOT/'runs/ops/r18-preparation/setup/pip-freeze.txt'
    files[frozen.relative_to(ROOT).as_posix()]=sha(frozen)
    desktop=ROOT/'runs/ops/r18-preparation/desktop-gpu-allowlist.json'
    files[desktop.relative_to(ROOT).as_posix()]=sha(desktop)
    return files


def check_approval(path,operation=None):
    if path is None:raise PermissionError('Explicit user approval required')
    a=read(path)
    if (a.get('schema')!='mmd-r18-approval-v1' or a.get('approved') is not True or
        not str(a.get('approved_by_user','')).strip() or a.get('upstream_job')!='20261129-003315'):
        raise PermissionError('No explicit matching R18 user approval')
    if operation and operation not in a.get('operations',[]):raise PermissionError('Unapproved GPU operation: '+operation)
    if set(a.get('operations',[]))-set(OPERATIONS):raise PermissionError('Unexpected GPU operation')
    if a.get('files')!=fingerprint():raise PermissionError('Approved source/configuration identity differs')
    if a.get('profile')!='b1a8':raise PermissionError('Only one frozen Cascade profile is available')
    return a


def template(output):
    if output.exists():raise FileExistsError(output)
    write(output,{'schema':'mmd-r18-approval-v1','approved':False,'approved_by_user':'',
        'upstream_job':'20261129-003315','profile':'b1a8','operations':[],
        'allow_known_archive_recovery':False,'files':fingerprint(),
        'note':'User must explicitly select operations and recovery policy; no GPU registration performed'})


def seal(folder):
    target=folder/'artifact_index.json'
    if target.exists():raise FileExistsError(target)
    # Freeze completed workload stages before the launcher's own seal stage ends.
    write(folder/'completed-stages-snapshot.json',read(folder/'stages.json'))
    files={p.relative_to(folder).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)}
        for p in sorted(folder.rglob('*')) if p.is_file() and
        p.name not in ('artifact_index.json','status.json','stages.json','exit_code.txt','seal.stdout.log','seal.stderr.log')
        and not any(part.startswith('seal-') for part in p.relative_to(folder).parts[:-1])}
    if not files:raise ValueError('Refusing empty artifact seal')
    write(target,{'schema':'mmd-r18-artifacts-v1','files':files})
    verify(folder)


def verify(folder):
    files=read(folder/'artifact_index.json')['files']
    if not files:raise ValueError('Empty artifact index')
    for name,entry in files.items():
        p=(folder/name).resolve()
        if not p.is_relative_to(folder.resolve()) or p.stat().st_size!=entry['bytes'] or sha(p)!=entry['sha256']:
            raise ValueError('Sealed artifact differs: '+name)
    return {'verified':True,'index_sha256':sha(folder/'artifact_index.json')}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['template','check','seal','verify']);p.add_argument('--output',type=Path)
    p.add_argument('--approval',type=Path);p.add_argument('--operation');p.add_argument('--folder',type=Path);a=p.parse_args()
    if a.mode=='template':template(a.output)
    elif a.mode=='check':check_approval(a.approval,a.operation)
    elif a.mode=='seal':seal(a.folder)
    else:print(json.dumps(verify(a.folder)))
