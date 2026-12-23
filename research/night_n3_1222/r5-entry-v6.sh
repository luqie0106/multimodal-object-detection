#!/bin/bash
set -euo pipefail
R="$HOME/projects/mmd"
D="$HOME/.local/share/mmd-q-ssd-20261221/cli-night-1222/n3-reppoints"
P="$HOME/miniconda3/envs/fusion/bin/python"
cd "$R"
findmnt -T "$D" -no SOURCE | grep -Fq '/dev/nvme0n1p3'
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$D/tmp" XDG_CACHE_HOME="$D/tmp"
phase="$1"; mode="$2"; action="$3"; task="$4"; stage="$5"; attempt="$6"
test -n "${MMD_QUEUE_RUN_TOKEN:?}" && test -n "${INVOCATION_ID:?}" && test -n "${MMD_GPU_LOCK_FD:?}"
[[ "$phase:$mode:$task:$attempt" == "a:smoke:dot-night-1222-n3-rp9-cuda-admit-a-r01:01" ]]
case "$mode:$action" in smoke:pilot1|smoke:pilot2|formal:fit|formal:fit-resume|formal:export|formal:export-resume) ;; *) exit 64;; esac
runtime="$D/$mode/$phase/attempt-r$attempt"
if [[ "$mode" == formal ]]; then
    test -s "$D/smoke/$phase/admission.json"
    stopfile="$runtime/gpu-terminal.json"
else
    stopfile="$runtime/admission.json"
fi
v=(--directory "$runtime" --terminal "$stopfile" --priority-file "$D/automation/priority.py")
exec "$P" -Bu "$D/code/n3-formal-v6.py" "$action" --mode "$mode" --phase "$phase" --task-id "$task" --stage "$stage" "${v[@]}"
