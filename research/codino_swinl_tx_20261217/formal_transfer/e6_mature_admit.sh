#!/bin/bash
# One CPU-only unit. Wait here for the existing shared guard; do not touch FIFO.
set -euo pipefail
umask 077
D=runs/research/astra-codino-l-e6-mature-20261218a
GUARD=runs/ops/cpu-sidecar-guard-20261217a/control.py
UNIT=mmd-astra-codino-l-e6-mature-20261218a.service
PY="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
p() { awk '$1=="some" {sub("avg10=","",$2);print $2;exit}' /proc/pressure/"$1"; }
touch "$D/admission-wait.log"
until (( SECONDS>=1740 )); do
  printf '%s cpu=%s memory=%s io=%s\n' "$(date -Is)" "$(p cpu)" "$(p memory)" "$(p io)" >>"$D/admission-wait.log"
  if awk '$1=="some" {sub("avg10=","",$2);if($2+0<4)exit 0;exit 1}' /proc/pressure/cpu; then
    if python3 -B "$GUARD" reserve "$UNIT" 7 6 4096 0 >"$D/admission-candidate.tmp" 2>>"$D/admission-wait.log"; then
      mv "$D/admission-candidate.tmp" "$D/admission-accepted.json"
      exec "$PY" -Bu "$PWD/$D/e6_mature_replay.py"
    else
      rm -f "$D/admission-candidate.tmp"
    fi
  fi
  sleep 15
done
printf '%s\n' '{"outcome":"DEFERRED_NO_RESOURCE_WINDOW","scoring_started":false,"profile":"existing shared guards; no overlap concession"}' >"$D/deferred.json"
