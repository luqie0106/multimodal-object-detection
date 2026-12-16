#!/usr/bin/env bash
# Dedicated one-execution unit for frozen R32 B700. Run from TX MMD root.
set -eu
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd)
used=$(cat "$here/PRIOR_CORE_SEC_CEIL")
case "$used" in ''|*[!0-9]*) exit 64;; esac
max_s=$((1185-used))
test "$max_s" -gt 0
cf=mmd-r26a-cfmrc-stage1-1797392074.service
cfdir=runs/research/r26-a-cfmrc-20261216
cg=/sys/fs/cgroup$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup)
{
    date -Is
    gitsha=$(cat "$here/SOURCE")
    printf 'source %s prior_core_sec_ceil=%s process_guard_s=%s\n' "$gitsha" "$used" "$max_s"
    ( cd "$here"; sha256sum -c source.sha256 )
    ionice -p "$$"
    grep ^Cpus_allowed_list /proc/self/status
    cat "$cg"/cpu.max "$cg"/memory.max "$cg"/memory.swap.max
    ps -p "$$" -o pid,ni,psr,args
    df -h "$here"
    systemctl --user show "$cf" -p ActiveState -p AllowedCPUs -p MemoryCurrent -p MainPID
    cat /sys/devices/system/cpu/cpu6/topology/thread_siblings_list
    cat /proc/pressure/memory /proc/pressure/io
    grep ^MemAvailable /proc/meminfo
} > "$here/start.txt"
test "$(awk '$1=="Cpus_allowed_list:"{print $2}' /proc/self/status)" = 6
test "$(cat "$cg"/cpu.max)" = "100000 100000"
test "$(cat "$cg"/memory.max)" = 3221225472
test "$(cat "$cg"/memory.swap.max)" = 0
test "$(cat /sys/devices/system/cpu/cpu6/topology/thread_siblings_list)" = 6,14
cfon=0
if systemctl --user is-active --quiet "$cf"; then
    test "$(systemctl --user show "$cf" -p AllowedCPUs --value)" = "0-1"
    ctl="$(systemctl --user show "$cf" -p ControlGroup --value)"
    cpus="/sys/fs/cgroup$ctl/cgroup.procs"
    test -r "$cpus"
    seen=0
    while read -r proc; do
        comm="$(cat "/proc/$proc/comm" 2>/dev/null || true)"
        # The waiting bash/time/timeout orchestrators may have a wide affinity;
        # verify all actual trainer threads, not the nominal cgroup property.
        case "$comm" in
            python*)
                for thread in /proc/"$proc"/task/*/status; do
                    [ -r "$thread" ] || continue
                    awk '/^Cpus_allowed_list:/{if ($2 !~ /^(0|1|0-1)$/) exit 1;print FILENAME,$2}' "$thread" >> "$here/start.txt"
                    seen=1
                done ;;
        esac
    done < "$cpus"
    if [ "$seen" = 0 ]; then echo "CF trainer thread affinity not observed; park" >> "$here/guard.txt"; exit 75; fi
    cfon=1
fi
test ! -e "$here"/attempted
: > "$here"/attempted
export NUMBA_CACHE_DIR="$here/numba_cache" PYTHONNOUSERSITE=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 NPY_NUM_THREADS=1 PYTHONUNBUFFERED=1
start=$(date +%s)
pid=
memory_guard() {
    awk '/MemAvailable/ {if ($2<4194304) exit 1;ok=1} END {if (!ok) exit 1}' /proc/meminfo || return
    awk '/^some / {split($2,v,"="); if(v[2]>=1) exit 1}' /proc/pressure/memory || return
    awk '/^full / {split($2,v,"="); if(v[2]>=4) exit 1}' /proc/pressure/io
}
epochs() { find "$cfdir" -maxdepth 1 -name '*.jsonl' -type f -printf '%T@ %p\n' | sort -nr | head -n1 | cut -d' ' -f2-; }
epoch_duration() {
    tail -n7 "$1" | awk -F'"elapsed": ' 'NF>1 { split($2,a,","); t=a[1]+0; if(x>0 && t>x) printf "%.3f\n",t-x; x=t }'
}
finish() {
    ec=$?
    trap - EXIT INT TERM
    if [ -n "$pid" ]; then kill -TERM "$pid" 2>/dev/null || :; wait "$pid" 2>/dev/null || :; fi
    {
        date -Is
        echo "exit=$ec wall_seconds=$(($(date +%s)-start))"
        cat "$cg"/cpu.stat
        for k in memory.peak memory.swap.peak memory.events; do echo "$k"; cat "$cg/$k"; done
        echo 'final host pressure'; cat /proc/pressure/memory /proc/pressure/io
    } > "$here/receipt.txt" 2>&1
    exit "$ec"
}
trap finish EXIT
trap 'exit 143' INT TERM
p=""
median=0
if [ "$cfon" = 1 ]; then
    p="$(epochs)"
    if [ -n "$p" ]; then
        median="$(epoch_duration "$p" | sort -n | awk '{a[NR]=$1} END { if(NR>=3) print a[int((NR+1)/2)]; else print 0 }')"
        printf 'cf_baseline_log=%s cf_median_s=%s\n' "$p" "$median" >> "$here/start.txt"
        tail -n2 "$p" >> "$here/start.txt"
        age=$(( $(date +%s) - $(stat -c%Y "$p") ))
        if ! awk -v m="$median" -v a="$age" 'BEGIN{exit !(m>0 && a<=m*1.50)}'; then
            echo "CF progress cadence not established; park" >> "$here/guard.txt"; exit 75
        fi
    else
        echo "CF log unavailable; park" >> "$here/guard.txt"; exit 75
    fi
fi
if ! memory_guard; then printf 'pressure admission blocked\n' >> "$here/guard.txt"; exit 75; fi
# Require actual spare capacity on both threads of the nominated physical core.
for i in 1 2; do
    awk '/^cpu(6|14) /{print $1,$2+$3+$4+$5+$6+$7+$8+$9,$5}' /proc/stat >> "$here/core.txt"
    if [ "$i" = 1 ]; then sleep 2; fi
done
awk 'NR<=2{t[$1]=$2;i[$1]=$3;next}
     {if ($2<=t[$1] || ($3-i[$1])/($2-t[$1])<.80) exit 1}
     END{if(NR!=4) exit 1}' "$here/core.txt" || { echo "CPU sibling pressure" >> "$here/guard.txt"; exit 75; }
test "$(ionice -p "$$")" = idle
ulimit -t "$max_s"
runs/ops/r45-production-20261207/prodenv/bin/python -B "$here/r32.py" > "$here/run.log" 2>&1 &
pid=$!
k=0
while kill -0 "$pid" 2>/dev/null; do
    use=$(awk '$1=="usage_usec"{print $2}' "$cg/cpu.stat")
    test "$use" -lt "$((max_s*1000000))" || { echo "cumulative CPU guard" >> "$here/guard.txt"; exit 124; }
    if systemctl --user is-active --quiet "$cf"; then
        test "$(systemctl --user show "$cf" -p AllowedCPUs --value)" = "0-1" || { echo "CF affinity changed" >> "$here/guard.txt"; exit 75; }
    fi
    if ! memory_guard; then echo "shared memory/IO pressure guard" >> "$here/guard.txt"; exit 75; fi
    if [ "$cfon" = 1 ] && [ -n "$p" ] && [ -s "$p" ]; then
        # Empirical same-arm cadence; two completed epochs or a severe stall are required.
        newest=$(tail -n1 "$p")
        age=$(( $(date +%s) - $(stat -c%Y "$p") ))
        if [ "$age" -gt 0 ] && [ "$((k%15))" = 0 ]; then
            { date -Is; echo "cf_epoch_age_s=$age cpu_usec=$use"; echo "$newest"; } >> "$here/coexistence.log"
        fi
        if [ "$p" = "$(epochs)" ]; then
            recent=$(epoch_duration "$p" | tail -n2)
            if printf '%s\n' "$recent" | awk -v m="$median" 'NF>0{n++;if($1>m*1.20) b++} END{exit !(m>0 && n==2 && b==2)}'; then
                echo "CF two epochs >20% over same-arm baseline" >> "$here/guard.txt"; exit 75
            fi
            if awk -v m="$median" -v a="$age" 'BEGIN{exit !(m>0 && a>m*1.55 && a>160)}'; then
                echo "CF same-arm progress stall >55% over baseline" >> "$here/guard.txt"; exit 75
            fi
        fi
    fi
    k=$((k+1))
    sleep 2
done
set +e
wait "$pid"
rc=$?
pid=
if [ "$rc" -eq 0 ]; then
    ( cd "$here"; for f in *.npz; do sha256sum "$f"; stat -c '%n %s bytes' "$f"; done ) > "$here/assets.txt"
fi
exit "$rc"
