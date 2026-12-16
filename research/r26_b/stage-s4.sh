#!/bin/bash
# S4 only: bash stage-s4.sh launch <git-sha>. Do not rerun on nonzero result.
set -euo pipefail
umask 077
d=$(dirname "$(realpath "$0")")
cd "$HOME/projects/mmd"
mem=3221225472
if [[ "$1" == launch ]];then
    [[ ! -e "$d/start.txt" ]]
    u=mmd-$(basename "$d")
    exec systemd-run --user --unit="$u" --remain-after-exit --service-type=exec \
       -p MemoryMax="$mem" -p MemorySwapMax=0 -p CPUQuota=100% -p AllowedCPUs=0 \
       -p Nice=19 -p IOSchedulingClass=idle -p RuntimeMaxSec=284 -p LimitCPU=213 \
       -p Restart=no -p TimeoutStopSec=1 -p MemoryAccounting=yes \
       --setenv=CUDA_VISIBLE_DEVICES= /bin/bash "$d/stage-s4.sh" execute "$2"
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
export SRC="$2" CUDA_VISIBLE_DEVICES='' CPU_LEFT=211 WALL_LEFT=280 PYTHONPATH="$PWD"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
{ date -Is;echo "stage S4 source $SRC";echo "service $INVOCATION_ID";sha256sum "$d"/{ledger.py,s3.py,s4.py,stage-s4.sh}
  echo 'mem,swap,cpu,cpu-set,Cuda,nice,io';cat "$cg"/{memory.max,memory.swap.max,cpu.max};grep Cpus_allowed_list /proc/self/status
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES";ps -p $$ -o ni=;ionice -p $$; grep "^Cpus_allowed_list" /proc/self/status
  echo host_resource_pressure;cat /proc/pressure/{cpu,memory,io};free -m
  sha256sum e05_competition_eval.py runs/research/{r20-lgf-20261215a/src/{clusters,single}.py,r21-a0-20261215/a0.py,r22-kiro-20261215/r22.py}
} >"$d/start.txt"
[[ "$(cat "$cg/memory.max")" -le "$mem" && "$(cat "$cg/memory.swap.max")" == 0 && "$(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status)" == 0 ]]
# Per-file cap: locked ranks, ledger, JSON, and log together stay below .18 GiB.
(ulimit -f 32768;ulimit -t "$CPU_LEFT";exec /usr/bin/time -v -o "$d/time.txt" timeout --signal=KILL "$WALL_LEFT" "$py" -Bu "$d/s4.py" S4)
