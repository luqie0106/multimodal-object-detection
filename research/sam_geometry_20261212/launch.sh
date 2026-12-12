#!/usr/bin/env bash
# SAM-G1 on Tianxuan (Linux). One stage per call; start it inside a transient user unit, e.g.
#   systemd-run --user --collect --unit mmd-sam-g1-probe -p RuntimeMaxSec=900 -p MemoryMax=8G \
#     bash <worktree>/research/sam_geometry_20261212/launch.sh probe
# Stages: probe | diagnose-probe | full | diagnose-full | evaluate
# stdout/stderr go to separate logs; the exit code is persisted next to them.
set -uo pipefail
stage=${1:?stage required: probe|diagnose-probe|full|diagnose-full|evaluate}
repo=/home/luqie/projects/mmd                                     # assets: runs/, datasets/, frozen spec
src=$(cd "$(dirname "$0")" && pwd)                                # this research directory (delivered commit)
run=$repo/runs/research/sam-geometry-20261212
evidence=$run/evidence
sam_py=${SAM_PY:-$repo/.sam-envs/sam2/bin/python}                 # torch + official sam2@2b90b9f (to be approved)
cpu_py=${CPU_PY:-$repo/runs/ops/r45-production-20261207/prodenv/bin/python}
ckpt=${CKPT:-$run/weights/sam2.1_hiera_large.pt}
logs=$run/logs
mkdir -p "$logs"
if [[ -e "$logs/$stage.exit_code.txt" ]]; then echo "stage already ran: $logs/$stage.exit_code.txt" >&2; exit 73; fi
git -C "$src" rev-parse HEAD > "$logs/$stage.commit.txt" 2>/dev/null || echo "not a git worktree" > "$logs/$stage.commit.txt"
date -Is > "$logs/$stage.started.txt"
cd "$src" || exit 72
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
case "$stage" in
  probe|full)
    cmd=(nice -n 5 "$sam_py" -B extract.py --root "$repo" --out "$evidence" --stage "$stage" --checkpoint "$ckpt" --device cuda) ;;
  diagnose-probe|diagnose-full)
    cmd=(nice -n 19 env CUDA_VISIBLE_DEVICES= "$cpu_py" -B diagnose.py --root "$repo" --evidence "$evidence" --stage "${stage#diagnose-}") ;;
  evaluate)
    cmd=(nice -n 19 env CUDA_VISIBLE_DEVICES= "$cpu_py" -B evaluate.py --root "$repo" --evidence "$evidence") ;;
  *) echo "unknown stage: $stage" >&2; exit 2 ;;
esac
"${cmd[@]}" > "$logs/$stage.stdout.log" 2> "$logs/$stage.stderr.log"
code=$?
echo "$code" > "$logs/$stage.exit_code.txt"
date -Is > "$logs/$stage.ended.txt"
printf 'stage=%s exit_code=%s stdout=%s\n' "$stage" "$code" "$logs/$stage.stdout.log"
exit "$code"
