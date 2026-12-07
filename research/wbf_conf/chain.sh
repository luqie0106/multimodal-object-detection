#!/usr/bin/env bash
# Sequential chain on one low-priority CPU. A failed step does not skip the next; each step keeps its own exit_code.txt.
src=/home/luqie/projects/mmd/runs/ops/wbf-conf-20261207/src
# Step A: the V35/V37 conf_type isolation (all seven types) at tau=cut=0.001; V36/V38 are reused from phase1-01.
ATTEMPT=phase1b-v35-v37 VERSIONS=V35,V37 GRID=0.001:0.001 "$src/launch.sh"
# Step B: threshold study, AVG vs library MAX, on all four versions.
# tau = skip_box_thr (== per-stream floor after NMS), cut = final fused-score cutoff.
# Single-factor sweeps from the frozen reference (.001:.001) plus the joint diagonal tau=cut.
GRID="0.001:0.001,0.001:0.005,0.001:0.01,0.001:0.02,0.001:0.05,0.001:0.1,\
0.005:0.001,0.005:0.005,0.01:0.001,0.01:0.01,0.02:0.001,0.02:0.02,0.05:0.001,0.05:0.05,0.1:0.001,0.1:0.1"
ATTEMPT=thr-01 VERSIONS=V36,V38,V35,V37 TYPES=avg,max_lib GRID="$GRID" "$src/launch.sh"
