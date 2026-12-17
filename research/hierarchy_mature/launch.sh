#!/bin/bash
set -eu
D="$(realpath "$(dirname "$0")")"
cd "$D"; test ! -e "$D/run.log"
systemd-run --user --unit=mmd-hierarchy-mature-20261217a --service-type=exec \
 -p WorkingDirectory="$D" -p UMask=0077 -p Nice=19 -p IOSchedulingClass=idle \
 -p CPUAffinity=4 -p CPUWeight=1 -p CPUQuota=100% -p LimitCPU=3570:3580 \
 -p MemoryMax=4G -p MemoryHigh=3400M -p MemorySwapMax=0 -p RuntimeMaxSec=5380 \
 -p TimeoutStopSec=5 -p Restart=no -p RemainAfterExit=no \
 -p "ExecStopPost=/bin/bash $D/receipt.sh" -p "StandardOutput=append:$D/unit.log" \
 -p "StandardError=append:$D/unit.log" /bin/bash "$D/run.sh"
