#!/bin/bash
set -eu
D=$HOME/.local/share/mmd-q-ssd-20261221/astra-field-1222
test "$(findmnt -T "$D" -no SOURCE)" = '/dev/nvme0n1p3[/MMD-Astra-Q-20261221]'
cd "$D"
unit=af22-$1
shift
test ! -e "$unit.log"
systemd-run --user --unit="$unit" -p Nice=19 -p IOSchedulingClass=idle -p CPUWeight=1 -p CPUQuota=100% -p "StandardOutput=append:$D/$unit.log" -p StandardError=inherit -p RemainAfterExit=yes /bin/bash "$D/src/cond_h_run.sh" "$@"
