#!/bin/bash
# Direct launch: bash stage.sh launch S1 <git-sha>; S2 additionally takes accepted S1 run path.
set -euo pipefail
umask 077
d=$(dirname "$(realpath "$0")")
cd "$HOME/projects/mmd"
stage=$2
case "$stage" in
 S1) mem=3221225472;;
 S2) mem=3865470566;test -s "$4/result.json";grep -qx 'exit 0' "$4/resource.txt";;
 *) exit 3;;
esac
if [[ "$1" == launch ]];then
    [[ ! -e "$d/start.txt" ]]
    u=mmd-$(basename "$d")
    exec systemd-run --user --unit="$u" --remain-after-exit --service-type=exec \
       -p MemoryMax="$mem" -p MemorySwapMax=0 -p CPUQuota=100% -p AllowedCPUs=0 \
       -p Nice=19 -p IOSchedulingClass=idle -p RuntimeMaxSec=428 -p LimitCPU=358 \
       -p Restart=no -p TimeoutStopSec=1 -p CPUAccounting=yes -p MemoryAccounting=yes \
       --setenv=CUDA_VISIBLE_DEVICES= /bin/bash "$d/stage.sh" execute "$stage" "$3" "${4:-}"
fi
exec 9>"$d/lock"; flock -n 9
[[ ! -e "$d/start.txt" ]]
cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
t0=$(date +%s%N)
finish(){
 code=$?
 set +e
 { date -Is;echo "exit $code";echo "elapsed_ns $(($(date +%s%N)-t0))"
   cat "$cg/cpu.stat"
   for key in memory.peak memory.swap.peak memory.events;do echo "$key";cat "$cg/$key";done
   echo bytes_used;du -sb "$d"
 } >"$d/resource.txt"
 exit "$code"
}
trap finish EXIT
exec >>"$d/execution.log" 2>&1
# User manager accepts AllowedCPUs without a delegated cpuset controller. Bind descendants explicitly.
taskset -cp 0 $$
export SRC="$3" CUDA_VISIBLE_DEVICES='' CPU_LEFT=355 WALL_LEFT=425 PYTHONPATH="$PWD"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
{ date -Is;echo "stage $stage source $SRC";echo "service $INVOCATION_ID";sha256sum "$d"/{ledger.py,stage.sh}
  echo 'mem,swap,cpu,cpu-set,Cuda,nice,io';cat "$cg"/{memory.max,memory.swap.max,cpu.max};grep Cpus_allowed_list /proc/self/status
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES";ps -p $$ -o ni=;ionice -p $$
  sha256sum e05_competition_eval.py runs/research/{r20-lgf-20261215a/src/{clusters,single}.py,r21-a0-20261215/a0.py,r22-kiro-20261215/r22.py}
} >"$d/start.txt"
[[ "$(cat "$cg/memory.max")" -le "$mem" && "$(cat "$cg/memory.swap.max")" == 0 && "$(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status)" == 0 ]]
# Each of locked, ledger, JSON and log is capped at 64MiB (S1 has no locked); no extra data products.
(ulimit -f 65536;ulimit -t "$CPU_LEFT";exec /usr/bin/time -v -o "$d/time.txt" timeout --signal=KILL "$WALL_LEFT" "$py" -Bu "$d/ledger.py" "$stage" "${4:-}")

