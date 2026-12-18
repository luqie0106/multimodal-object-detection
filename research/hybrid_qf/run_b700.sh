#!/usr/bin/env bash
set -euo pipefail
J="$(realpath "$1")"
cd "$HOME/projects/mmd"
G="$PWD/runs/ops/cpu-sidecar-guard-20261217a"
PY="$PWD/.r45-envs/ltdetr/bin/python"
[[ "${CUDA_VISIBLE_DEVICES-unset}" == "" ]]
[[ ! -e "$J/report.json" && ! -e "$J/started" ]]
(
 cd "$J"
 sha256sum -c SHA256SUMS
)
# Reject contention before leaving any run marker.
exec 9<>"$G/replay-heavy.lock"
flock -n 9
# This is intentionally low priority. A standalone completion receipt is
# written even when the frozen data/coverage or hard budget stops the run.
date -u +'%FT%TZ' > "$J/started"
record() {
  local rc="$?" rel cg
  rel="$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup)"
  cg="/sys/fs/cgroup$rel"
  /usr/bin/python3 - "$rc" "$J" "$cg" <<'PY'
import json,sys,time
from pathlib import Path
exit_code=int(sys.argv[1]);out=Path(sys.argv[2]);cg=Path(sys.argv[3])
q=dict(exit_code=exit_code,scope='B700 only',outcome='COMPLETE' if exit_code==0 and (out/'report.json').exists() else 'STOP',gpu=0)
for k in ('memory.peak','memory.swap.peak'):
 f=cg/k
 if f.exists():q[k]=int(f.read_text())
q['cpu_core_s']=int(dict((x.split() for x in (cg/'cpu.stat').read_text().splitlines()))['usage_usec'])/1e6
q['finished']=time.time()
(out/'complete.json').write_text(json.dumps(q,indent=2)+'\n')
PY
  return "$rc"
}
trap record EXIT
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1   "$PY" -Bu "$J/b700_oof.py" "$J/report.json"

