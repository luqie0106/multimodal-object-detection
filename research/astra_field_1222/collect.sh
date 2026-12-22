#!/bin/bash
# Copy only named aggregate files, never raw banks, tensors, identities or process logs.
set -euo pipefail
D=/home/luqie/.local/share/mmd-q-ssd-20261221/astra-field-1222
ssh tx "cd $D && tar -cf - $*" | tar -xf - -C evidence
