#!/usr/bin/env bash
# Execute on tx after copying the reviewed source and plan; installs no packages.
set -euo pipefail
root=/home/luqie/projects/mmd
attempt=${1:-r47-prep-02}
[[ "$attempt" =~ ^r47-prep-[0-9][0-9]$ ]]
out=$root/runs/ops/$attempt
service=mmd-$attempt.service
unit=$HOME/.config/systemd/user/$service
test "$(hostname)" = luqie-TX-linux
test "$(cat /mnt/mmdtraining/r45-large-1616-01/logs/current_stage.txt)" = train
systemctl is-active --quiet mmd-r45-nvme.service
test ! -e "$unit"
test -f "$out/plan.json"
mkdir -p "$(dirname "$unit")" "$out/logs"
cat >"$unit" <<EOF
[Unit]
Description=MMD bounded R47 RPSB Depth CPU preparation

[Service]
Type=simple
WorkingDirectory=$root
ExecStart=$root/.r45-envs/ltdetr/bin/python -B $root/research/r47/supervisor.py --root $root --output $out --config $out/plan.json
ExecStopPost=$root/.r45-envs/ltdetr/bin/python -B $root/research/r47/supervisor.py --systemd-receipt --output $out
Restart=no
KillMode=control-group
TimeoutStopSec=25
Nice=19
IOSchedulingClass=idle
CPUAffinity=6 7 10 11
CPUQuota=400%
MemoryHigh=4G
MemoryMax=5G
TasksMax=128
UMask=0077
Environment=CUDA_VISIBLE_DEVICES=
Environment=PYTHONDONTWRITEBYTECODE=1
Environment=PYTHONUNBUFFERED=1
Environment=PYTHONPATH=$root
Environment=HF_HUB_OFFLINE=1
Environment=TRANSFORMERS_OFFLINE=1
Environment=OMP_NUM_THREADS=2
Environment=MKL_NUM_THREADS=2
Environment=OPENBLAS_NUM_THREADS=2
Environment=NUMEXPR_NUM_THREADS=2
Environment=NUMBA_NUM_THREADS=2
Environment=TORCH_HOME=$out/cache/torch
Environment=XDG_CACHE_HOME=$out/cache
StandardOutput=append:$out/logs/systemd.stdout.log
StandardError=append:$out/logs/systemd.stderr.log
EOF
systemd-analyze --user verify "$unit"
systemctl --user daemon-reload
systemctl --user start "$service"
systemctl --user show "$service" -p ActiveState -p SubState -p MainPID -p CPUQuotaPerSecUSec -p MemoryMax
printf 'Logs: %s\n' "$out/logs"
printf 'Final exit receipt: %s\n' "$out/exit_code.txt"
