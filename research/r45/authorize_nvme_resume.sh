#!/usr/bin/env bash
# Review first. Only --apply changes mounts/configuration or starts training.
# No original asset is deleted, overwritten or moved. No archive job is started.
set -Eeuo pipefail
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
umask 077
MODE=${1:---dry-run}
[[ $# -le 1 && ( $MODE == --dry-run || $MODE == --apply ) ]] || { echo 'Usage: bash authorize_nvme_resume.sh [--dry-run|--apply]' >&2; exit 64; }
if [[ $MODE == --apply && $EUID != 0 ]]; then echo 'Run --apply yourself with sudo.' >&2; exit 77; fi
BASE=/home/luqie/projects/mmd/runs/ops/r45-linux-migration/nvme-authorization
if [[ $EUID == 0 ]]; then
    # Root must execute the SHA-reviewed copy in a root-controlled directory,
    # never the editable checkout. Validate before opening any root log files.
    BASE=/root/mmd-r45-nvme-logs
    /usr/bin/python3 -I -S -B - "${BASH_SOURCE[0]}" "$BASE" <<'ROOT_CHECK'
import os
from pathlib import Path
import stat
import sys

def root_controlled(path):
    for part in (path, *path.parents):
        info = part.lstat()
        if stat.S_ISLNK(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
            raise SystemExit('Refusing root execution: user-modifiable path: ' + str(part))

script = Path(os.path.abspath(sys.argv[1]))
root_controlled(script)
if not stat.S_ISREG(script.lstat().st_mode):
    raise SystemExit('Authorization snapshot must be a regular file')
log_root = Path(sys.argv[2])
root_controlled(log_root.parent)
if not log_root.exists() and not log_root.is_symlink():
    log_root.mkdir(mode=0o700)
root_controlled(log_root)
if not stat.S_ISDIR(log_root.lstat().st_mode):
    raise SystemExit('Root log path must be a directory')
ROOT_CHECK
fi
mkdir -p "$BASE"
LOG="$BASE/$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir "$LOG"
export R45_AUTH_LOG="$LOG"
exec > >(tee -a "$LOG/stdout.log") 2> >(tee -a "$LOG/stderr.log" >&2)
trap 'code=$?; printf "%s\n" "$code" >"$LOG/exit_code.txt"; printf "exit=%s logs=%s\n" "$code" "$LOG"' EXIT
trap 'printf "Shell failure line=%s command=%s\n" "$LINENO" "$BASH_COMMAND" >&2' ERR
/usr/bin/python3 -I -S -B - "$MODE" <<'PY'
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

APPLY = sys.argv[1] == '--apply'
LOG = Path(os.environ['R45_AUTH_LOG'])
ROOT = Path('/home/luqie/projects/mmd')
SOURCE = ROOT / 'runs/ops/r45/large-1024-linux-usb2-01'
UUID = '460EC9430EC92D2D'
DEVICE = '/dev/disk/by-uuid/' + UUID
PRIVATE = Path('/mnt/mmdprivate')
BACKING = PRIVATE / 'windows'
VIEW = Path('/mnt/windows')
OUTPUT = Path('/mnt/mmdtraining')
RUN = OUTPUT / 'r45-large-1616-01'
CONFIG = Path('/etc/mmd-r45-nvme')
SERVICE = 'mmd-r45-nvme.service'
PYTHON = ROOT / '.r45-envs/ltdetr/bin/python'
FSTAB_SHA = 'cc1b1d61d7b1b973566051a65da17fcf43dff50fd61d7631439b93ad47443e1a'
# Frozen copy list: relative path, bytes, SHA-256. None of these sources is removed.
MANIFEST = '''
accepted.json 2982 f2555cd3f9cab85291e2d498d0d3f9eecaed6e719ca4c121035c8192787c582d
preflight.json 1949 bf5105371510ab02991300a91d53a117142089a63a68007d1ed2c4fc99d37c32
exact-restore.json 221366 e1a5f37e71886ef7db92b0861a1c9cb882396599a7fa866977e6897094b7c5eb
worker-replay.json 68 e00b96678937994c013e138561344bb7199d4cb6f1829aff9ed82bb617617253
original-assets.json 678 33a7faeccf9ed507d374528e8a6ce729e8d946ae1e6418d67fd4a9d107be3ed5
formal/request.json 1601 468830a629fe429b5a2ab9d6c51cf6e8eddeebe773622c715ef4a9db08a12da1
formal/pause_complete.json 2976 5fe0ad5fce72048dc5c68a7519a59a3dbd6576ec1ae0d0ba1484eb97e0655a31
formal/PAUSE_REQUESTED 64 63eb4b73c2161f036f8569e39ce27f07f599071cd03625d5b576a9a85078c920
formal/best_record.json 1697 9a4ee05b9d1755d44b1976e4a5eaddcc998bbba28ff9a9781292595a7a914bf9
formal/checkpoint_receipt.json 18511 4d23242f860e5d7cb46862055ccf68c07fc5fb94999c05b741d1386525ea1e6d
formal/restore_receipt.json 810197 7cd950a345b7c3be276109efa112d420cef4561f1fb7cbf94e6162d582fd8614
formal/best-optimizer-audit.json 1631127 109c5615aac40c667b5be7bd18690a4011fdd2631ede020c42551fe27b480d60
formal/last-optimizer-audit.json 1579409 7ddee7dbb50a491c60733b4859f35dd9c3b4ef5431ad8bf268abddfbd856f24a
formal/data_identity.json 1736 23182e3c51040c471c105271ff2c7e28895eac26c54f7b06279e9ba3984f6983
formal/pretrained.json 332 dd8122f71f34b7b6d074885e5aa47a13a4bb5e15fed8fbbe967a30adf183ea3a
formal/optimizer_identity.json 2800 151ee305cd6e925409b105dd6bf9576153f0e58cbefa7215ca8517f69647e498
formal/updates.jsonl 3618695 f3656bb0fbf76a6ff9eafdeb28d85966458cd6daa453e3144c7d092ed26ef1a3
formal/load_receipts.jsonl 1422 e66ce68d148481fcf0a09d7fc3fac262b7eda1dd0d38038884d048bde48ddbb9
formal/native/train.log 945343 7132f133835bd6fb4f873a1f5db2abc0f3679e85a5d50cf665a1716846ba4da2
formal/native/storage-integrity.jsonl 412 d2c3e51cdec6c1ff101534ab31b8313cf94e208a79f679c7adc9229ae68fd281
formal/native/checkpoints/last.ckpt 3679801619 e0bcfcd078216c67b72bf4c624cecc42130d37e9c9bbc3b606f64ef1ce771d59
formal/native/checkpoints/best.ckpt 3679800403 e95ee5fe3398f42179e01d2e89cfbd42992413a8a808f05aacf30653b83a1698
formal/native/checkpoints/last.r45-rng.pt 1291 db251ccc209d26149cbcabb1fdc9c3f5603946f6d9abec9782fa7e15271f46f6
formal/native/checkpoints/best.r45-rng.pt 1291 f1db64b19118b2b09d305ce27fe0902c8970aa16b308d42334b1b0cb68f9aeeb
formal/native/exported_models/exported_last.pt 919975563 02153f93b8335af0e9a1ec216f0db72234cb3205f7f8a2eda8b7e9e745a55e3d
formal/native/exported_models/exported_best.pt 919975563 28c83c9f205cf94400123c6cf54052ad433eff671faa59857c23b8e6de77eaa5
'''
FILES = [(n, int(size), sha) for n, size, sha in (line.split() for line in MANIFEST.strip().splitlines())]
SCRIPT_HASHES = {
    'run_linux.sh': '6a5a5a0c7ceaf830e15a34acc1662a5fca36d97c2cdde23756903ba1487d4e36',
    'runtime.py': '2b9dff0264ad87b6ddac2d6e5fb560d0105b34346481743ff9ee5c3cb5d371b8',
    'linux_runtime.py': 'dddb70cdd5867448ebb7bf0ae58bcdc2dec133623b72daaa0dd4325ee6c40b24',
    'linux_checkpoint_integrity.py': '89a2fa4ddcb8e1ad775825475380137aa5d6ed5b08659fab3ee715bd9f3adcde',
    'linux_admission.py': 'bbefeb80114c17623aa0fbb7d56fc0eb388c21ed3d0a28c052ffe7826edbc4e3',
    'storage_recopy.py': '34d8d8426ecf082186f9d0c3838d5c21af3d6fe767de28a49714cf4a5049f8ba',
    'evaluate.py': '5e631eb31f220014725400035a452cd6446662bdab1d7bbca04d7ba7047ef69e',
}
stage = 'preflight'
old_mount_stopped = False

def check(condition, message):
    if not condition:
        raise RuntimeError(message)

def command(*args):
    print('+', ' '.join(map(str, args)), flush=True)
    return subprocess.run(list(map(str, args)), check=True, text=True)

def output(*args):
    return subprocess.check_output(list(map(str, args)), text=True).strip()

def digest(path, direct=False):
    """Standalone read-only SHA; no imports or execution from the project tree."""
    h = hashlib.sha256()
    size = path.stat().st_size
    total = 0
    if direct:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        try:
            with mmap.mmap(-1, 8 << 20) as buffer:
                view = memoryview(buffer)
                try:
                    while total < size:
                        count = os.readv(fd, [view])
                        check(count > 0, 'Short direct read: ' + str(path))
                        h.update(view[:count])
                        total += count
                finally:
                    view.release()
        finally:
            os.close(fd)
    else:
        with path.open('rb') as f:
            for data in iter(lambda: f.read(8 << 20), b''):
                h.update(data)
                total += len(data)
    check(total == size, 'Read size changed: ' + str(path))
    return h.hexdigest()

def sha(path):
    return digest(path)

def new_file(path, text, mode=0o644):
    with path.open('x', encoding='utf-8') as f:
        f.write(text); f.flush(); os.fsync(f.fileno())
    path.chmod(mode)

def safe_boundary():
    for p in Path('/proc').iterdir():
        if not p.name.isdecimal() or int(p.name) == os.getpid():
            continue
        try:
            args = (p / 'cmdline').read_bytes().split(b'\0')
        except OSError:
            continue
        check(not any(Path(x.decode(errors='replace')).name in
              ('linux_admission.py', 'linux_runtime.py', 'runtime.py', 'archive_copy.py') for x in args),
              'R45/admission/archive process is running; wait for a safe boundary')
    check(json.loads((SOURCE/'accepted.json').read_text())['passed'], 'Admission not accepted')
    pause = json.loads((SOURCE/'formal/pause_complete.json').read_text())
    check(pause['optimizer_steps'] == 1616 and pause['consumed_samples'] == 25856, 'Not at verified 1616 boundary')

# Mount guard runs before every fresh private NTFS mount, including after reboot.
mount_guard = f'''#!/bin/sh
set -eu
test "$(blkid -s UUID -o value {DEVICE})" = {UUID}
if findmnt -rn -S {DEVICE} >/dev/null; then
    # The apply transaction has already checked and mounted this exact backing.
    # On subsequent boots this branch is not taken before the first mount.
    test "$(findmnt -rn -M {BACKING} -o UUID)" = {UUID}
    test "$(findmnt -rn -M {BACKING} -o FSTYPE)" = ntfs3
    test "$(stat -c '%a:%u' {PRIVATE})" = 700:0
    exit 0
fi
ntfs-3g.probe --readwrite {DEVICE}
ntfsinfo -m {DEVICE}
'''
units = {
 'mmd-nvme-guard.service': f'''[Unit]
Description=Check Windows NTFS clean/non-hibernated before controlled RW mount
DefaultDependencies=no
Requires=dev-disk-by\\x2duuid-{UUID}.device
After=dev-disk-by\\x2duuid-{UUID}.device
Before=mnt-mmdprivate-windows.mount
PartOf=mnt-mmdprivate-windows.mount
Conflicts=shutdown.target
Before=shutdown.target
[Service]
Type=oneshot
ExecStart={CONFIG}/check-ntfs.sh
RemainAfterExit=yes
''',
 'mnt-mmdprivate-windows.mount': f'''[Unit]
Description=Private Windows NTFS backing mount
Requires=mmd-nvme-guard.service
After=mmd-nvme-guard.service
[Mount]
What={DEVICE}
Where={BACKING}
Type=ntfs3
Options=rw,nosuid,nodev,noexec,uid=1000,gid=1000,umask=0077
''',
 'mnt-windows.mount': f'''[Unit]
Description=Read-only Windows view (overrides fstab generated mount)
Requires=mnt-mmdprivate-windows.mount
After=mnt-mmdprivate-windows.mount
[Mount]
What={BACKING}
Where={VIEW}
Type=none
Options=bind,ro,nosuid,nodev,noexec
''',
 'mnt-mmdtraining.mount': f'''[Unit]
Description=Only Linux training output is writable to luqie
Requires=mnt-mmdprivate-windows.mount
After=mnt-mmdprivate-windows.mount
[Mount]
What={BACKING}/MMD-Linux-Training
Where={OUTPUT}
Type=none
Options=bind,rw,nosuid,nodev,noexec
''',
}
service_common = f'''User=luqie
Group=luqie
WorkingDirectory={ROOT}
Environment=PYTHONUNBUFFERED=1
Environment=PYTHONDONTWRITEBYTECODE=1
Environment=R45_LINUX_ADMISSION={SOURCE}
Environment=TMPDIR={RUN}/tmp
Environment=XDG_CACHE_HOME={RUN}/cache
Environment=MPLCONFIGDIR={RUN}/cache/matplotlib
Environment=CUDA_CACHE_PATH={RUN}/cache/cuda
Environment=TORCHINDUCTOR_CACHE_DIR={RUN}/cache/torchinductor
Environment=LIGHTLY_TRAIN_CACHE_DIR={RUN}/cache/lightly
Environment=OPENBLAS_NUM_THREADS=1
Environment=OMP_NUM_THREADS=2
Environment=MKL_NUM_THREADS=2
UMask=0077
ProtectSystem=strict
ProtectHome=read-only
ReadOnlyPaths={VIEW} {ROOT}
ReadWritePaths={RUN} /tmp /var/tmp
BindPaths={RUN}/tmp:/tmp {RUN}/tmp:/var/tmp
InaccessiblePaths={PRIVATE} -/run/media/luqie -/mnt/mmd-archive
NoNewPrivileges=yes
CapabilityBoundingSet=
RestrictSUIDSGID=yes
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectControlGroups=yes
CPUWeight=80
MemoryHigh=10G
MemoryMax=12G
MemorySwapMax=2G
TasksMax=512
OOMPolicy=stop
'''
units['mmd-r45-nvme-check.service'] = f'''[Unit]
Description=NTFS atomic save/fsync/read-path and namespace acceptance
Requires=mnt-mmdtraining.mount mnt-windows.mount
After=mnt-mmdtraining.mount mnt-windows.mount
[Service]
Type=oneshot
{service_common}
ExecStart={PYTHON} -B {CONFIG}/check-output.py
StandardOutput=append:{RUN}/logs/storage-check.stdout.log
StandardError=append:{RUN}/logs/storage-check.stderr.log
'''
units[SERVICE] = f'''[Unit]
Description=R45 resume from verified step1616 on isolated NVMe outputs
Requires=mnt-mmdtraining.mount mnt-windows.mount
After=mnt-mmdtraining.mount mnt-windows.mount
ConditionPathExists={RUN}/nvme-storage-accepted.json
[Service]
Type=exec
{service_common}
ExecStartPre={PYTHON} -B {CONFIG}/check-ready.py
ExecStart=/bin/bash {CONFIG}/run.sh {RUN} {ROOT}/datasets/Train2000 large resume
ExecStop={PYTHON} -B {ROOT}/research/r45/linux_service.py stop --run-dir {RUN} --pid $MAINPID
StandardOutput=append:{RUN}/logs/systemd.stdout.log
StandardError=append:{RUN}/logs/systemd.stderr.log
KillMode=control-group
TimeoutStopSec=900
SuccessExitStatus=75
Restart=no
'''
# Validate identical namespace permissions as training. Only new test files used.
output_check = f'''import hashlib,json,os,sys,time
from pathlib import Path
assert os.geteuid()==1000, 'Project imports must run as luqie, never root'
sys.path.insert(0,{str(ROOT)!r})
from research.r45.storage_recopy import digest
run=Path({str(RUN)!r})
assert os.geteuid()==1000
assert not os.access({str(PRIVATE)!r},os.X_OK)
assert os.statvfs({str(VIEW)!r}).f_flag & os.ST_RDONLY
assert os.statvfs({str(ROOT)!r}).f_flag & os.ST_RDONLY
assert not (os.statvfs(run).f_flag & os.ST_RDONLY)
folder=run/'ntfs-acceptance'
folder.mkdir(exist_ok=False)
old=folder/'atomic.bin';new=folder/'atomic.next'
old.write_bytes(b'old-sentinel')
data=hashlib.shake_256(b'MMD-NTFS-atomic-fsync-v1').digest(64<<20)
expected=hashlib.sha256(data).hexdigest()
with new.open('xb') as f:
    f.write(data);f.flush();os.fsync(f.fileno())
with old.open('rb') as held:
    os.replace(new,old)
    assert held.read()==b'old-sentinel'
fd=os.open(folder,os.O_RDONLY|os.O_DIRECTORY)
try:os.fsync(fd)
finally:os.close(fd)
assert digest(old)==digest(old,direct=True)==expected
(run/'nvme-storage-accepted.json').write_text(json.dumps(dict(passed=True,bytes=len(data),sha256=expected,atomic_replace=True,fsync=True,buffered_direct_match=True,windows_view_readonly=True,project_readonly=True,private_backing_inaccessible=True,uid=os.geteuid(),at=time.time()),indent=2))
print('NTFS namespace/atomic replacement/fsync/buffered/O_DIRECT passed')
'''
ready_check = f'''import json,os
from pathlib import Path
run=Path({str(RUN)!r})
assert json.loads((run/'nvme-storage-accepted.json').read_text())['passed']
s=os.statvfs(run)
assert s.f_bavail*s.f_frsize >= 12*(1<<30), 'Need at least 12GiB free for existing Best/Last save protocol'
assert os.statvfs({str(VIEW)!r}).f_flag & os.ST_RDONLY
assert not os.access({str(PRIVATE)!r},os.X_OK)
'''

try:
    safe_boundary()
    check(output('id','-u','luqie') == '1000', 'Unexpected luqie UID')
    check(sha(Path('/etc/fstab')) == FSTAB_SHA, '/etc/fstab changed since review')
    check(output('findmnt','-rn','-o','UUID','/') == '4ca2cbc6-4932-4d2d-9c4f-59fe7072377f', 'Wrong Linux root')
    for name, expected in SCRIPT_HASHES.items():
        check(sha(ROOT/'research/r45'/name) == expected, 'Source changed: '+name)
    for relative, size, expected in FILES:
        src = SOURCE/relative
        check(src.is_file() and not src.is_symlink() and src.resolve() == src and src.stat().st_size == size, 'Source identity: '+relative)
        if size < 16<<20:
            check(sha(src) == expected, 'Source SHA: '+relative)
    check(not (VIEW/'hiberfil.sys').exists(), 'Hibernation file exists; Windows must cleanly shut down first')
    check(not (VIEW/'MMD-Linux-Training').exists(), 'Dedicated Windows output directory already exists; refuse overwrite')
    for path in (PRIVATE, OUTPUT, CONFIG):
        check(not path.exists() and not path.is_symlink(), 'Destination already exists: '+str(path))
    for name in units:
        check(not (Path('/etc/systemd/system')/name).exists(), 'Existing unit would be overwritten: '+name)
    check(not (Path('/home/luqie/.config/systemd/user')/'mmd-r45.service').exists(), 'Existing R45 user service requires separate review')
    total = sum(size for _,size,_ in FILES)
    free = shutil.disk_usage(VIEW).free
    check(free >= total + (16<<30), 'Insufficient NVMe free space')
    plan = dict(mode='apply' if APPLY else 'dry-run',uuid=UUID,source=str(SOURCE),destination=str(RUN),
        files=[dict(source=str(SOURCE/n),destination=str(RUN/n),bytes=s,sha256=h) for n,s,h in FILES],
        copy_bytes=total,free_before=free,free_after_copy=free-total,
        existing_asset_deletions=[],expected_freed_bytes=0,fstab_modified=False,
        new_systemd_units=list(units),training_start_after_acceptance=True,training_auto_start_at_boot=False)
    (LOG/'plan.json').write_text(json.dumps(plan,indent=2))
    # Use the very bytes checked here, not a second read of a mutable file.
    runner_bytes = (ROOT/'research/r45/run_linux.sh').read_bytes()
    check(hashlib.sha256(runner_bytes).hexdigest()==SCRIPT_HASHES['run_linux.sh'], 'Runner changed after preflight')
    runner = runner_bytes.decode('utf-8')
    old_root='PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)'
    check(runner.count(old_root)==1, 'Runner root expression changed')
    runner=runner.replace(old_root,'PROJECT_ROOT='+str(ROOT)).replace(
        'export LIGHTLY_TRAIN_CACHE_DIR="$PROJECT_ROOT/cache/r45"',
        'export LIGHTLY_TRAIN_CACHE_DIR="${LIGHTLY_TRAIN_CACHE_DIR:?NVMe cache required}"')
    for name,text in units.items():
        (LOG/name).write_text(text)
    (LOG/'check-ntfs.sh').write_text(mount_guard)
    (LOG/'check-output.py').write_text(output_check)
    (LOG/'check-ready.py').write_text(ready_check)
    (LOG/'run.sh').write_text(runner)
    print(json.dumps({k:v for k,v in plan.items() if k!='files'},indent=2),flush=True)
    if not APPLY:
        print('DRY RUN ONLY: no mount, configuration, asset, or training changes. Full fixed file list: '+str(LOG/'plan.json'))
        sys.exit(0)
    stage='stop only read-only Windows automount (not training)'
    command('systemctl','stop','mnt-windows.automount','mnt-windows.mount')
    old_mount_stopped=True
    check(subprocess.run(['findmnt','-rn','-S',DEVICE],stdout=subprocess.DEVNULL).returncode==1,'Windows volume still mounted/in use')
    stage='offline NTFS safety check'
    command('ntfs-3g.probe','--readwrite',DEVICE)
    command('ntfsinfo','-m',DEVICE)
    stage='create private backing mount and isolated views'
    PRIVATE.mkdir(mode=0o700);BACKING.mkdir(mode=0o700);OUTPUT.mkdir(mode=0o755)
    OUTPUT.chmod(0o755)
    command('mount','-t','ntfs3','-o','rw,nosuid,nodev,noexec,uid=1000,gid=1000,umask=0077',DEVICE,BACKING)
    check(not (BACKING/'hiberfil.sys').exists(),'Unexpected hibernation file; stop')
    (BACKING/'MMD-Linux-Training').mkdir(mode=0o700)
    command('mount','--bind',BACKING,VIEW)
    command('mount','-o','remount,bind,ro,nosuid,nodev,noexec',VIEW)
    command('mount','--bind',BACKING/'MMD-Linux-Training',OUTPUT)
    check(os.statvfs(VIEW).f_flag & os.ST_RDONLY,'Windows view is not read-only')
    check(not os.statvfs(OUTPUT).f_flag & os.ST_RDONLY,'Output view is not writable')
    stage='copy fixed 1616 manifest, then buffered/direct verification'
    RUN.mkdir(mode=0o700)
    copied=[]
    for relative,size,expected in FILES:
        safe_boundary()
        src=SOURCE/relative;dst=RUN/relative
        dst.parent.mkdir(parents=True,exist_ok=True)
        before=src.stat();h=hashlib.sha256()
        with src.open('rb') as source,dst.open('xb') as target:
            for block in iter(lambda:source.read(8<<20),b''):
                h.update(block);check(target.write(block)==len(block),'Short copy write')
            target.flush();os.fsync(target.fileno())
        check(h.hexdigest()==expected,'Source SHA mismatch while copying: '+relative)
        now=src.stat()
        check((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==
              (now.st_dev,now.st_ino,now.st_size,now.st_mtime_ns,now.st_ctime_ns),'Source changed during copy')
        buffered=digest(dst);direct=digest(dst,direct=True)
        check(dst.stat().st_size==size and buffered==direct==expected,'NVMe copied SHA mismatch: '+relative)
        copied.append(dict(relative=relative,bytes=size,sha256=expected,buffered_sha256=buffered,direct_sha256=direct,source_retained=True))
        (LOG/'copy-checks.json').write_text(json.dumps(copied,indent=2))
        print('COPIED+VERIFIED',relative,size,flush=True)
    for directory,_,_ in os.walk(RUN):
        fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)
    for directory in ('logs','tmp','cache','cache/lightly','cache/cuda','cache/matplotlib','cache/torchinductor'):
        (RUN/directory).mkdir(parents=True,exist_ok=True)
    # Mount ownership is presented as uid1000/gid1000; only newly created output
    # paths exist here. No recursive chmod/chown of Windows or old assets.
    stage='publish new persistent mount/service configuration'
    CONFIG.mkdir(mode=0o755)
    CONFIG.chmod(0o755)
    for name,text,mode in [('check-ntfs.sh',mount_guard,0o755),('check-output.py',output_check,0o644),('check-ready.py',ready_check,0o644),('run.sh',runner,0o644)]:
        new_file(CONFIG/name,text,mode)
    for name,text in units.items():
        new_file(Path('/etc/systemd/system')/name,text)
    command('systemctl','daemon-reload')
    command('systemd-analyze','verify',*[Path('/etc/systemd/system')/name for name in units])
    # Confirm clean state now; subsequent fresh mounts run the same guard. The
    # currently mounted backing filesystem must not be probed as unmounted.
    stage='validate namespace and filesystem under training user'
    command('systemctl','start','mmd-r45-nvme-check.service')
    check(json.loads((RUN/'nvme-storage-accepted.json').read_text())['passed'],'NTFS acceptance missing')
    check(sha(Path('/etc/fstab'))==FSTAB_SHA,'fstab unexpectedly changed')
    stage='start formal resume from 1616'
    command('systemctl','start',SERVICE)
    (LOG/'accepted.json').write_text(json.dumps(dict(passed=True,source_preserved=True,copy_files=len(copied),
        checkpoint_sha256='e0bcfcd078216c67b72bf4c624cecc42130d37e9c9bbc3b606f64ef1ce771d59',
        resume_from_step=1616,output=str(RUN),service=SERVICE,service_started=True,at=time.time()),indent=2))
    print('CONFIGURATION ACCEPTED; FORMAL RESUME STARTED. Output: '+str(RUN),flush=True)
except BaseException as exc:
    if isinstance(exc,SystemExit) and exc.code==0:
        raise
    (LOG/'failed.json').write_text(json.dumps(dict(stage=stage,error=str(exc),traceback=traceback.format_exc()),indent=2))
    # Preserve new outputs and diagnostics on failure; no cleanup/deletion.
    # Restore a read-only Windows view if failure occurred before it was bound.
    if APPLY and old_mount_stopped and not os.path.ismount(VIEW):
        try:
            if os.path.ismount(BACKING):
                command('mount','--bind',BACKING,VIEW)
                command('mount','-o','remount,bind,ro,nosuid,nodev,noexec',VIEW)
            else:
                command('mount','-t','ntfs3','-o','ro,nodev,nosuid,noexec',DEVICE,VIEW)
        except BaseException:
            traceback.print_exc()
    print('FAILED at stage: '+stage,file=sys.stderr)
    raise
PY
