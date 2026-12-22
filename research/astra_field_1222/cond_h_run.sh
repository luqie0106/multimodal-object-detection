#!/bin/bash
set -eu
D="$HOME/.local/share/mmd-q-ssd-20261221/astra-field-1222"
bash "$D/src/env.sh" conditional_h fit 0 1
bash "$D/src/env.sh" conditional_h fit 1 10
bash "$D/src/env.sh" conditional_h export
