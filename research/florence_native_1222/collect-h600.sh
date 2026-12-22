#!/bin/bash
# Run from research/florence_native_1222 after server PID exits. Transfer only aggregate evidence.
set -euo pipefail
[ "$(git branch --show-current)" = "research/dot-florence-native-20261222" ]
d=.local/share/mmd-q-ssd-20261221/dot-florence-native-1222
mkdir -p h600-evidence
ssh -o ConnectTimeout=12 tx "cd $d; test -s score/verified.json && test -s score/result.json && tar -cf - official/h600-complete.json official/independent-native.json score/before-labels.json score/verified.json score/result.json" | tar -x -f - --strip-components 1 -C h600-evidence
python3 h600_report.py h600-evidence > H600_RESULT.md.tmp
test -s H600_RESULT.md.tmp
mv H600_RESULT.md.tmp H600_RESULT.md
git add -- H600_RESULT.md h600-evidence/h600-complete.json h600-evidence/independent-native.json h600-evidence/before-labels.json h600-evidence/verified.json h600-evidence/result.json
git diff --cached --quiet || git commit -m 'Florence fixed H600 T/S: archive actual official two-pool AP, new-scene and per-target outcomes'
git push origin HEAD:research/dot-florence-native-20261222
h=$(git rev-parse HEAD); actual=$(git ls-remote origin refs/heads/research/dot-florence-native-20261222 | cut -f1)
test "$h" = "$actual"; echo VERIFIED "$h"
