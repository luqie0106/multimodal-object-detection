#!/usr/bin/env bash
# Controller-side deployment: transfer source only; never transfer model/data caches.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REMOTE=/home/luqie/projects/mmd/runs/ops/r45-strong-pool-20261207
ATTEMPT=${1:-attempt-01}
UNIT="mmd-r45-strong-pool-20261207-$ATTEMPT"
DEST="$REMOTE/$ATTEMPT"
# Every attempt gets an immutable source snapshot and its own result/log paths.
ssh tx "test ! -e '$DEST/src/run.py' && mkdir -p '$DEST/src' '$DEST/logs'"
scp "$HERE/run.py" "$HERE/launch.sh" "$HERE/teammate_r44_rescore.py" "tx:$DEST/src/"
ssh tx "systemd-run --user --unit='$UNIT' --property=Type=exec --property=Restart=no --property=KillMode=control-group --property=Nice=19 --property=IOSchedulingClass=idle --property=MemoryHigh=8G --property=MemoryMax=9G /bin/bash '$DEST/src/launch.sh' '$DEST'; printf '%s\\n' 'stdout: $DEST/logs/stdout.log' 'stderr: $DEST/logs/stderr.log' 'exit: $DEST/exit_code.txt'"
