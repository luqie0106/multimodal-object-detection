#!/bin/sh
# Materialize the two pinned implementations into a NEW local directory only.
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
out=${1:?Pass an unused staging directory}
mkdir "$out"
for file in admission_core.py pretrained_init.py train_admission.py gpu_budget.py formal_loop.py ecdet_adapter.py export_final_h600.py train_formal.py; do
  git show "c34efe246a6994235a71146c901543675c0091f4:research/ecdet_x/$file" > "$out/$file"
done
git show aac09748f3fa4837768bf323597157d34e1d5107:research/ap_preservation/dense_head.py > "$out/dense_head.py"
cp "$here/dense1400.py" "$here/train.sh" "$out/"
patch -s -d "$out" -p0 < "$here/dense.patch"
git show 6941e957a4277a6b0d61a2a26bcf4bae9ce569f5:research/ecdet_long_20261211/fixed_pool.py > "$out/fixed_pool.py"
patch -s -d "$out" -p0 < "$here/pools.patch"
cp "$here/cpu_probe.py" "$out/"
