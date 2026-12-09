# Query IR residual and Corners follow-up

This directory adds a frozen-parent sidecar; it does not modify the admitted
training/export modules, P0/P1/P2 files, production models, or their services.
All numerical commands enforce tx Linux. Mac is editing/control only.

`model.py` preserves RGB Final60 parameters **and buffers** in eval mode. It
captures original query embeddings/FDR state with read-only hooks, uses the last
frozen DINOv3 tap, and trains query-conditioned IR attention plus a null option.
The image-level weak class head receives no RGB query or null gate. The class
output and optional four-edge distribution output start at zero. `source=rgb`
uses the same module/validity metadata for the capacity control. `off`,
`zero_keepmask`, and explicit cross-scene `shuffle_keepmask` are supported.

The optional corner extension updates native FDR logits and LQE consistently.
It is prepared for an early high-IoU follow-up, not enabled in the initial config.
`attention_bias` is the local-cost insertion point. Top-block LoRA is **not
implemented**: the extractor is explicitly frozen and fails closed if an
unadmitted adapter is attached. P1 can change the next implementation decision;
its negative result does not automatically reject every IR approach.

Reuse: RPSB source staging, paired dataset, verified Final60 identity, native
criterion/matcher/postprocessor, EMA class, RNG/checkpoint helpers, scorer and
TX Monitor-compatible `status.json`. A single-stage shell wrapper redirects both
logs and persists exits; there is no replacement pipeline/orchestrator.

The new optimizer/EMA contain **only the head**. EMA starts at zero updates with
its own decay/warmup; raw is the primary output. Checkpoints record head, optimizer,
EMA, RNG and consumed sample cursor; deterministic per-epoch order/flip and no
prefetch make resume possible at successful update boundaries. Mother weights
are a checked external dependency, not duplicated into every checkpoint.

## 2026-12-09 continuation

The paired score-only 3000-update experiment is complete and reused by SHA.
`night.py` is now a receipt-only recovery entrypoint; it cannot restart that
screen. `audit_existing.py` validates its Final checkpoints, candidates and score
references. The 12000 score-only branch is disabled.

`phase2.py` runs only the admitted Corners pair: IR then RGB, each 3000 updates,
1024, batch2, accumulate1. Each train is followed immediately by export and
three CPU score/archives (full, fixed mother boxes with new scores, fixed mother
scores with new boxes). Native query/class identity is retained before top300.
`continue_launch.sh` runs a single phase with separate stdout/stderr and exit file.
No global deadline is imposed; each training/export retains its stage budget.

`diagnose.py` reads the two historical score-only Finals on the fixed first eight
validation images, with no optimization. `summarize.py` consumes the completed
corner candidate scores and matched-edge records; it does not redo inference.

The Corners batch2 GPU admission includes the maximum-GT fit image, zero output
parity in FP32/BF16, corner gradients, frozen mother and native output coordinate
checks. CUDA grid_sample backward is not bitwise deterministic. The receipt
separates exact restored state and same-gradient optimizer/EMA replay from
measured fresh-backward next-update differences; do not call the latter exact.
CPU unit admission was already completed and is reused.

## Original single-stage command reference

`CODE` below is the isolated deployed copy, not the shared project source.

```bash
CODE=/home/luqie/projects/mmd/runs/research/query_ir_code_20261208
OUT=/home/luqie/projects/mmd/runs/research/query_ir_20261208/admission-01
systemd-run --user --unit=mmd-query-ir-cpu-20261208 --collect \
  -p Nice=19 -p CPUQuota=100% -p AllowedCPUs=6,7 \
  -p MemoryHigh=3G -p MemoryMax=4G -p RuntimeMaxSec=900 \
  /bin/bash "$CODE/research/query_ir/launch.sh" "$CODE" "$OUT" cpu-admit admit --device cpu
```

GPU stages consume completed P0/P1/P2 receipts, active MMD units and compute
processes. Zero utilization alone is insufficient: P1/P2 may have a reserved
window. If the owner explicitly releases the remaining P2 reservation, an optional
`--release /path/to/release.json` containing
`{"released":true,"owner":"current GPU experiment owner"}` records that handoff.
Do not manufacture it. This is resource coordination, not an extra approval for
already authorized work. CPU admission does not require GPU release.

Once the owner releases the GPU, first run `admit --device cuda` under the same
single-stage wrapper, then `train --source ir` and the matched `--source rgb`.
Supply `--corners` to admit/train the distribution extension. The fold is unseen only by the new head; the RGB mother saw its labels. Screening config
is 3000 updates, batch2, accumulate1, Train1400 fold0 held out, no H600 best selection.
`--split all --updates N --wall-seconds S` is available for a separately agreed
adequate-training budget derived from P1 and measured throughput. It is not
automatically scheduled. `--resume` restores a stopped run; config/source hashes
must match and completed final outputs must not be overwritten.

`export --checkpoint .../final.pt --weights raw --export-split train-valid`
exports real/off/zero/shuffle. `--export-split h600` is only for the frozen
diagnostic endpoint. All donors are cross-scene and within the evaluated split.

For H600, reuse `research/rpsb_v2/score.py --root ... --exports ... --arm QIR
--ref rgb60=/.../rgb-candidates.json.gz --out ...` in the existing CPU scoring
environment. Capacity comparison is another named reference. This scorer
reports descriptive 95% scene intervals; the old report's all-98.75%-positive
requirement is not a hard screening gate under the latest user instruction.
No training choice uses Test1000 or online scores.

Do not confuse a CPU update/resume receipt with measured GPU memory/throughput,
convergence, calibration, AP or competition acceptance. Formal plans should
allocate enough training to the chosen architecture rather than enumerate tiny
gate/activation ablations; keep the matched RGB control and one early corner
follow-up if IR content proves useful.
