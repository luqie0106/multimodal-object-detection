#!/bin/bash
# Mac-side one-way deployment. Only this independent service; never touch the training unit.
set -eu
branch=research/r29-opportunity-20261216
test "$(git branch --show-current)" = "$branch"
cd "$(git rev-parse --show-toplevel)/research/r29"
test -z "$(git status --porcelain -- r29.py run.sh PROTOCOL.md THEORY.md dispatch.sh)"
source_sha=$(git rev-parse HEAD)
test "$(git rev-parse origin/"$branch")" = "$source_sha"
suffix=$1
prior=$2
case "$suffix" in [a-z]) ;; *) exit 64;; esac
case "$prior" in ''|*[!0-9]*) exit 64;; esac
remote=runs/research/r29-opportunity-20261216$suffix
unit=mmd-r29-opportunity-20261216$suffix
ssh -oBatchMode=yes tx "cd ~/projects/mmd && umask 077 && mkdir '$remote'"
COPYFILE_DISABLE=1 tar -cf - r29.py run.sh PROTOCOL.md THEORY.md dispatch.sh | ssh tx "cd ~/projects/mmd/$remote && umask 077 && tar -xf -"
shasum -a 256 r29.py run.sh PROTOCOL.md THEORY.md dispatch.sh | ssh tx "cd ~/projects/mmd/$remote && umask 077 && cat > source.sha256"
ssh tx bash -s "$remote" "$source_sha" "$prior" "$unit" <<'START'
set -eu
cd ~/projects/mmd
out=$PWD/$1
umask 077
cd "$out"
sha256sum -c source.sha256
printf '%s\n' "$2" > SOURCE
printf '%s\n' "$3" > PRIOR_CORE_SEC_CEIL
cd ~/projects/mmd
systemd-run --user --unit="$4" --remain-after-exit -p WorkingDirectory="$PWD" \
  -p CPUAffinity=6 -p AllowedCPUs=6 -p CPUQuota=100% -p CPUAccounting=yes -p Nice=19 \
  -p MemoryAccounting=yes -p MemoryMax=3G -p MemorySwapMax=0 -p RuntimeMaxSec=25min \
  -p IOSchedulingClass=idle -p UMask=0077 -p Restart=no --setenv=LC_ALL=C \
  --setenv=CUDA_VISIBLE_DEVICES= -- /bin/bash "$out/run.sh"
START
