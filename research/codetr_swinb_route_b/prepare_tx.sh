#!/usr/bin/env bash
# Only this one authorization and A attestation. Not a new queue or GPU launcher.
set -euo pipefail
umask 077
D="$(cd "$(dirname "$0")/.." && pwd)"
R="$HOME/projects/mmd"
cd "$D"
test "$D" = "$R/runs/research/astra-codetr-swinb-frozen-20261218a"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$D/tx-pure:$D/code" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
PY="$R/.r45-envs/ltdetr/bin/python"
PARITY='d15322b2658a984e9f5a67e498955ab132fe6373c6f9d91ad3ce5edc16bceab8'
START=$SECONDS
# Validate the actual success artifact before ever waiting on a transfer.
"$PY" -Bc "import dispatch_tx as g; print('A parity valid:',g.parity('$PARITY')['systemd_invocation'])"
printf '%s\n' 'WAITING_VERIFIED_OFFICIAL_WEIGHT_AND_CPU_READINESS'
while [[ ! -f input/official.pth ]]; do
  (( SECONDS-START<1800 )) || { echo 'HOLD: official private weight did not reach TX'; exit 1; }
  sleep 5
done
[[ $(stat -c %a input/official.pth) == 600 ]]
[[ $(stat -c %s input/official.pth) == 507000751 ]]
# Do not overlap a mature V2 scoring sidecar or pressure its cgroup.
while systemctl --user list-units --state=running --no-pager --plain 'mmd-*' | grep -Ei '^mmd-.*(open-set-v2|v2.*(score|tail)|score.*v2).*\.service' > /dev/null; do
  (( SECONDS-START<1800 )) || { echo 'HOLD: other CPU resources not isolated'; exit 1; }
  sleep 5
done
test ! -f result/complete.json
test ! -f queue.release.json && test ! -f owner-release.json
test ! -f cpu-readiness.json && test ! -f STAGED.json
TIMEOUT=80
/usr/bin/time -p timeout -s TERM "$TIMEOUT" "$PY" -Bu "$D/code/tx_probe.py" cpu "$D/upstream" "$D/input/official.pth" "$D/cpu-readiness.json" > "$D/cpu.stdout.log" 2> "$D/cpu.stderr.log"
"$PY" -B - "$D" <<'PY'
from pathlib import Path
import sys, hashlib, json, os
import dispatch_tx as q
d=Path(sys.argv[1]); c=q.read(d/"cpu-readiness.json")
assert c["outcome"]=="CPU_ONLY_READY" and c["cuda_or_mps"] is False and c["optimizer_updates"]==0
assert c["seconds"]["cpu"] < 75
files=("dispatch_tx.py","tx_probe.py","route_b.py","ops.py","prepare_tx.sh")
start_disk=sum(p.stat().st_size for p in d.rglob('*') if p.is_file() and not p.is_symlink())
assert start_disk+16*(1<<20)<int(1.2*(1<<30))
q.new(d/"STAGED.json",dict(job=q.ID,authorization=q.AUTH,code={v:q.sha(d/"code"/v) for v in files},
  staged_bytes=start_disk,cpu_sha256=q.sha(d/"cpu-readiness.json"),
  official_weight_sha256=c["model"]["weights_sha256"]))
PY
STAGED_SHA=$(sha256sum STAGED.json | awk '{print $1}')
"$PY" -Bu "$D/code/dispatch_tx.py" release "$STAGED_SHA" "$PARITY"
# Enrollment is through the unmodified existing FIFO and its own control lock.
"$R/runs/ops/training-queue/q" add "$D/queue.release.json"
"$PY" -B - "$R/runs/ops/training-queue/state.json" <<'PY' | tee "$D/queue-registration.json"
from pathlib import Path
import json,sys,time
from dispatch_tx import AUTH,ID,A,PAR,RELEASE,STAGED,sha
q=json.loads(Path(sys.argv[1]).read_bytes())
a,= [(k,t) for k,t in enumerate(q['tasks'],1) if t['spec']['id']==A.name]
b,= [(k,t) for k,t in enumerate(q['tasks'],1) if t['spec']['id']==ID]
assert a[0]<b[0] and a[1]['status'] in ('running','done') and b[1]['status'] in ('queued','running','done')
assert b[1]['spec']['authorization']==AUTH and b[1]['spec']['gpu']
print(json.dumps(dict(outcome="ACTUALLY_QUEUED",sequence=b[0],state=b[1]['status'],
    A_sequence=a[0],A_state=a[1]['status'],paused=q['paused'],
    staged_sha256=sha(STAGED),A_parity_sha256=sha(PAR),release_sha256=sha(RELEASE)),indent=2))
PY
