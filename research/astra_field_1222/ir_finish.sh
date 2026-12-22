#!/bin/bash
set -euo pipefail
D="$HOME/.local/share/mmd-q-ssd-20261221/astra-field-1222"
bash "$D/src/env.sh" ir_seal
bash "$D/src/env.sh" native_h irH
