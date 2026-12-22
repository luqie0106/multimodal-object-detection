#!/bin/bash
set -eu
cd "$HOME/.local/share/mmd-q-ssd-20261221/astra-field-1222"
bash "$PWD/src/env.sh" field "$1" "$2" fit 0 1
bash "$PWD/src/env.sh" field "$1" "$2" fit 1 5
bash "$PWD/src/env.sh" field "$1" "$2" export
