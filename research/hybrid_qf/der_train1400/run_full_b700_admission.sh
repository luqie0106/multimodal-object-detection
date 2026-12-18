#!/bin/bash
# Read-only B700 input identity after exact original-D + recovered-R terminal.
set -euo pipefail
cd "$HOME/projects/mmd"
J="$PWD/runs/research/v2-train1400-b700-admission-20261218a"
G="$PWD/runs/ops/cpu-sidecar-guard-20261217a"
PY="$PWD/.r45-envs/ltdetr/bin/python"
[[ "$CUDA_VISIBLE_DEVICES" = '' && -f "$J/v2_bank_admission.py" && ! -e "$J/started" ]]
[[ -f runs/research/hybrid-qf-dr457-r-only-recovery-20261218a/complete.json ]]
exec 9<>"$G/replay-heavy.lock"
flock -n 9
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
date -u +'%FT%TZ' > "$J/started"
t=$(date +%s)
g="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
set +e
/usr/bin/time -f '%U %S %e %M %x' -o "$J/process.time" "$PY" -Bu "$J/v2_bank_admission.py" --full-sha > "$J/identity.json.part" 2> "$J/identity.stderr"
rc=$?
set -e
if [ "$rc" -eq 0 ]; then mv "$J/identity.json.part" "$J/identity.json"; fi
/usr/bin/python3 - "$rc" "$J" "$g" "$t" <<'PY'
import hashlib,json,sys,time
from pathlib import Path
r=int(sys.argv[1]); j=Path(sys.argv[2]); g=Path(sys.argv[3]); t=int(sys.argv[4])
c=int(dict(s.split() for s in (g/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
q=dict(outcome='COMPLETE' if r==0 else 'ENGINEERING_STOP',exit_code=r,gpu_s=0,cpu_core_s=c,
       memory_peak=int((g/'memory.peak').read_text()),wall_s=time.time()-t)
if r==0:q['identity_sha256']=hashlib.sha256((j/'identity.json').read_bytes()).hexdigest()
p=j/'complete.part';p.write_text(json.dumps(q,indent=2)+'\n');p.rename(j/'complete.json')
PY
exit "$rc"
