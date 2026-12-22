#!/bin/bash
# Launch after af22-replay3 exits successfully. The shared lock is acquired in continuation.
set -euo pipefail
D="$HOME/.local/share/mmd-q-ssd-20261221/astra-field-1222"
test -f "$D/out/partsH/pool/summary.json"
test -f "$D/out/$1/single/diagnostic.json"
bash "$D/src/env.sh" continuation "$@"
bash "$D/src/env.sh" mature "$1"
