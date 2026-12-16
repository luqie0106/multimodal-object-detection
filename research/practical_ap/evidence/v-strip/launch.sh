#!/bin/bash
set -euo pipefail
cd "$HOME/projects/mmd"
d="$PWD/runs/research/v-strip-20261216a"
py="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
unit=mmd-v-strip-20261216a
echo "d8a19aed1f7123f1154ca529f02cbcb1828e9c9a2c06d136e4960f9abaea7d34  $d/v_strip.py" | sha256sum -c
test "$(systemctl --user show "$unit.service" -p LoadState --value)" = not-found
test ! -e "$d/service.receipt"
umask 077
cat >"$d/receipt.sh" <<'SH'
#!/bin/bash
set -eu
d="$(dirname "$0")"
c="/sys/fs/cgroup$(awk -F: '$1==0 {print $3}' /proc/self/cgroup)"
{
 date -Is
 printf 'service_result=%s\nexit_code=%s\nexit_status=%s\n' "$SERVICE_RESULT" "$EXIT_CODE" "$EXIT_STATUS"
 for f in cpu.stat cpu.max cpuset.cpus.effective memory.peak memory.max memory.swap.max io.stat; do
   printf '[%s]\n' "$f"
   if test -r "$c/$f"; then cat "$c/$f"; else printf 'not delegated\n'; fi
 done
 grep '^Cpus_allowed_list:' /proc/self/status
 du -sb "$d"
} >"$d/service.receipt"
SH
chmod 700 "$d/receipt.sh"
systemd-run --user --unit="$unit" --service-type=exec \
 --property="WorkingDirectory=$PWD" --property=Restart=no \
 --property=RuntimeMaxSec=1500s --property=TimeoutStopSec=2s \
 --property=AllowedCPUs=6 --property=CPUAffinity=6 --property=CPUQuota=100% \
 --property=MemoryMax=3221225472 --property=MemorySwapMax=0 --property=MemoryAccounting=yes \
 --property=Nice=19 --property=IOSchedulingClass=idle --property=LimitCPU=1170 --property=UMask=0077 \
 --property="StandardOutput=append:$d/run.log" --property="StandardError=append:$d/run.log" \
 --property="ExecStopPost=/bin/bash $d/receipt.sh" \
 --setenv=CUDA_VISIBLE_DEVICES= --setenv=PYTHONDONTWRITEBYTECODE=1 \
 --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
 --setenv=BLIS_NUM_THREADS=1 --setenv=NUMBA_NUM_THREADS=1 --setenv=NUMEXPR_NUM_THREADS=1 \
 "$py" -Bu "$d/v_strip.py"
systemctl --user show "$unit.service" -p ActiveState -p SubState -p MainPID -p InvocationID -p AllowedCPUs -p CPUAffinity -p Nice -p IOSchedulingClass -p MemoryMax -p MemorySwapMax -p RuntimeMaxUSec -p LimitCPU -p StandardOutput -p Environment >"$d/launch.txt"
cat "$d/launch.txt"
