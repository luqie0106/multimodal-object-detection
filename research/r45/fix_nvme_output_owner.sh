#!/usr/bin/env bash
# Only fixes ownership of the new NVMe training copy, then reruns its gate.
set -Eeuo pipefail
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
umask 077
[[ $EUID == 0 ]] || { echo 'Run the reviewed script with sudo.' >&2; exit 77; }
/usr/bin/python3 -I -S -B - "${BASH_SOURCE[0]}" <<'PY'
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
import traceback

script=Path(os.path.abspath(sys.argv[1]))
def protected(path):
    for p in (path,*path.parents):
        s=p.lstat()
        if stat.S_ISLNK(s.st_mode) or s.st_uid!=0 or s.st_mode & 0o022:
            raise RuntimeError('Unprotected root path: '+str(p))
protected(script)
logs=Path('/root/mmd-r45-nvme-logs');protected(logs)
log=logs/('ownership-'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'-'+str(os.getpid()))
log.mkdir(mode=0o700)
receipt={'passed':False,'changes':[],'source_asset_changes':False}
root=Path('/mnt/mmdtraining')
run=root/'r45-large-1616-01'
files='''accepted.json
preflight.json
exact-restore.json
worker-replay.json
original-assets.json
formal/request.json
formal/pause_complete.json
formal/PAUSE_REQUESTED
formal/best_record.json
formal/checkpoint_receipt.json
formal/restore_receipt.json
formal/best-optimizer-audit.json
formal/last-optimizer-audit.json
formal/data_identity.json
formal/pretrained.json
formal/optimizer_identity.json
formal/updates.jsonl
formal/load_receipts.jsonl
formal/native/train.log
formal/native/storage-integrity.jsonl
formal/native/checkpoints/last.ckpt
formal/native/checkpoints/best.ckpt
formal/native/checkpoints/last.r45-rng.pt
formal/native/checkpoints/best.r45-rng.pt
formal/native/exported_models/exported_last.pt
formal/native/exported_models/exported_best.pt
logs/storage-check.stdout.log
logs/storage-check.stderr.log'''.splitlines()
dirs={root,run}
for name in files:
    p=(run/name).parent
    while p!=root:
        dirs.add(p);p=p.parent
dirs.update(run/name for name in ('tmp','cache','cache/lightly','cache/cuda','cache/matplotlib','cache/torchinductor'))

def out(*args):
    return subprocess.check_output(args,text=True).strip()

try:
    assert out('systemctl','show','mmd-r45-nvme.service','-p','ActiveState','--value')=='inactive'
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal() or int(proc.name)==os.getpid():continue
        try:args=(proc/'cmdline').read_bytes().split(b'\0')
        except OSError:continue
        assert not any(Path(arg.decode(errors='replace')).name in
                       ('linux_admission.py','linux_runtime.py','runtime.py','archive_copy.py') for arg in args), 'Training/archiving is running'
    assert out('findmnt','-rn','-M',str(root),'-o','UUID')=='460EC9430EC92D2D'
    assert out('findmnt','-rn','-M',str(root),'-o','FSROOT')=='/MMD-Linux-Training'
    assert os.statvfs('/mnt/windows').f_flag & os.ST_RDONLY
    assert Path('/mnt/mmdprivate').stat().st_uid==0 and stat.S_IMODE(Path('/mnt/mmdprivate').stat().st_mode)==0o700
    assert not (run/'ntfs-acceptance').exists(), 'Acceptance already wrote data; inspect rather than retry'
    assert not (run/'nvme-storage-accepted.json').exists()
    pause=json.loads((run/'formal/pause_complete.json').read_text())
    assert pause['optimizer_steps']==1616 and pause['checkpoint_sha256']=='e0bcfcd078216c67b72bf4c624cecc42130d37e9c9bbc3b606f64ef1ce771d59'
    stderr=(run/'logs/storage-check.stderr.log').read_text()
    (log/'original-storage-check.stderr.log').write_text(stderr)
    print(stderr,flush=True)
    assert 'PermissionError' in stderr and '/mnt/mmdtraining' in stderr, 'Failure differs from reviewed ownership problem'
    # Validate the entire fixed scope before changing any ownership.
    for p in sorted(dirs)+[run/name for name in files]:
        assert p.resolve()==p and not p.is_symlink(), 'Unexpected symlink: '+str(p)
        s=p.lstat()
        assert stat.S_ISDIR(s.st_mode) if p in dirs else stat.S_ISREG(s.st_mode)
    for p in sorted(dirs,key=lambda x:len(x.parts))+[run/name for name in files]:
        before=p.stat();mode=0o700 if p in dirs else 0o600
        os.chown(p,1000,1000);os.chmod(p,mode)
        after=p.stat()
        assert (after.st_uid,after.st_gid,stat.S_IMODE(after.st_mode))==(1000,1000,mode)
        receipt['changes'].append({'path':str(p),'old_uid':before.st_uid,'old_gid':before.st_gid,
                                  'new_uid':1000,'new_gid':1000,'mode':oct(mode)})
    for service in ('mmd-r45-nvme-check.service','mmd-r45-nvme.service'):
        if service.endswith('check.service'):
            command=['systemctl','start',service]
        else:
            assert json.loads((run/'nvme-storage-accepted.json').read_text())['passed']
            command=['systemctl','start',service]
        result=subprocess.run(command,capture_output=True,text=True)
        (log/(service+'.stdout.log')).write_text(result.stdout)
        (log/(service+'.stderr.log')).write_text(result.stderr)
        result.check_returncode()
    receipt['passed']=True
except BaseException as exc:
    receipt['error']=str(exc);receipt['traceback']=traceback.format_exc()
    raise
finally:
    (log/'receipt.json').write_text(json.dumps(receipt,indent=2))
    (log/'exit_code.txt').write_text('0\n' if receipt['passed'] else '1\n')
    print('passed='+str(receipt['passed'])+' logs='+str(log),flush=True)
PY
