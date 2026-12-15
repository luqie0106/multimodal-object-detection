#!/bin/bash
set -euo pipefail
umask 077
cd "$HOME/projects/mmd"
d="$PWD/runs/research/r21-a0-20261215"
py="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export R21_PROTOCOL=8a85555a53a292c5af43432d7e2352c87c2dd4c9
export R21_LITERATURE=d5d6f5a024e6f1e0bfbcac30c2bd6a1c6c61ff5f
exec > >(cat >>"$d/runner.log") 2>&1
exec 9>"$d/run.lock"
flock -n 9
[[ ! -s "$d/result.json" ]] || exit 0
shopt -s nullglob
prior=( "$d"/attempt-*.time )
for r in "$d"/attempt-*.start; do
  [[ -s "$r.exit" ]] || { echo "Unchecked prior run: $r"; exit 77; }
done
# An extra conservative 10 core seconds per attempt covers shell startup/telemetry,
# rounding and resource-limit delivery so the sum cannot reach the cap.
remaining=$(awk -v k="$((1+${#prior[@]}))" '/User time \(seconds\)|System time \(seconds\)/{x+=$NF}END{print int(4320-x-10*k)}' /dev/null "${prior[@]}")
export R21_CPU_AVAILABLE="$remaining"
(( remaining > 0 ))
stamp=$(date +%s)
receipt="$d/attempt-$stamp.start"
cgroup="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
{
  date -Is
  printf 'cgroup=%s cpu_allowed=%s cumulative_child_cpu_remaining=%s\n' "$cgroup" "$(cat "$cgroup/cpuset.cpus.effective")" "$remaining"
  cat "$cgroup/memory.max" "$cgroup/memory.swap.max" "$cgroup/cpu.max"
  echo "source"; sha256sum "$d/a0.py"
  echo "swap_before"; cat /proc/swaps
  echo "lscpu"; lscpu -p=CPU,CORE,SOCKET,ONLINE
} > "$receipt"
finish() {
  rc=$?
  set +e
  {
    date -Is
    printf 'exit=%s\n' "$rc"
    for x in cpu.stat memory.peak memory.swap.peak memory.events; do
      printf '[%s]\n' "$x"; cat "$cgroup/$x"
    done
    echo "swap_after"; cat /proc/swaps
  } > "$receipt.exit"
  exit "$rc"
}
trap finish EXIT
( ulimit -t "$remaining"; exec /usr/bin/time -v -o "$d/attempt-$stamp.time" "$py" -Bu "$d/a0.py" )
