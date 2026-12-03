# R39 C4 — executable handoff to teammate Claude

## Task and scheduling decision

Implementer prepared this branch on **2026-12-03**, from main `343140f`, in
`/Users/hualaiwu/Documents/mmd-r39-c4`, branch **`handoff/r39-c4`**. This document
is a complete execution prompt. The branch includes the shared portable scorer
from parent commits `340d252`, `a3e7e6d`, `bf9e3e6` (cherry-pick equivalents in
this branch), plus `b831739` (actual eight-image V16 replay evidence). No R38
working tree or uncommitted main files are needed.

**Before any server/GPU work, confirm both:**

1. Your current **1280 multimodal training, inference, and scoring have all
   finished**, all processes have exited, and the full endpoint evidence is
   delivered. Do not interrupt or change that experiment or its environment.
2. The user/teammate has **explicitly authorized C4** and its GPU admission and
   training budget. Engineering preparation is not permission to start it.

Read the 1280 result before deciding whether to spend the next GPU window on
C4. If it identifies a more valuable continuation, leave C4 **ready/pending**
and return that decision. Do not silently schedule all prepared routes. This
handoff makes no claim about the server's current Python, CUDA, free VRAM, or
training status; torch2.1.2+cu121 / torchvision0.16.2+cu121 / RTX2080Ti11GB are
**historical observations**, to be checked on the actual machine.

## Frozen experiment

Exactly **DEIM-D-FINE-X HGNetv2-B5**, official
`deim_dfine_hgnetv2_x_obj2coco_24e.pth`,
252,173,726 bytes, SHA256
`f240a1128280eb6ce0fff911e8811a8dff669e18be25f5160db7b4263452277d`.
Official config:
`configs/deim_dfine/object365/deim_hgnetv2_x_obj2coco_24e.yml`.
Official DEIM source commit `09d35d53d39ee3145a1e61e3a989b28b9468d1dd`;
ZIP SHA256 `dd55f0a9f15cae0d72c0a65ac0a370ef652099b51fd52beba477c664c68223b5`.

Train1400 / H600, RGB square1024, complete100 epochs, **Final100 EMA**, seed0.
The official C4 backbone frozen stem/BN, ReLU decoder, encoder384/decoder256,
six decoder layers, MAL/FGL/DDF, AdamW betas .9/.999,
weight decay .000125 and lr_gamma1 are retained. R11 adaptation: effective16
LR scaling from32, warmup3 / flat50 / noaug12, no multiscale, no validation
rollback. At effective16, global LR **.000125**, backbone LR **.00000125**.
The official C4 lr_gamma1 means no LR decay after warmup; do not accidentally
substitute DEIMv2's .5. Native input is **RGB[0,1], no ImageNet normalization**.

Default b1/a16; choose b2/a8 or b4/a4 only after the same real admission.
Freeze the selected physical batch before starting the formal run. Resume
rejects batch/recipe/runtime/source changes. Accumulation does not reproduce
larger-batch BN/MixUp. **Physical b1 explicitly disables MixUp (probability0)**
to prevent self-mixing and duplicated boxes/labels; Mosaic remains enabled.
Physical batch>=2 retains official MixUp probability.5. This derives from the
physical batch, never effective16. No automatic batch,
resolution, epoch, backbone, or augmentation fallback is implemented.

**Explicit accumulation/LR contract (R39 correction to historical R11):** the
scheduler clock is consumed microbatches, advanced before each microbatch;
stored `last_iter` is zero-based. At b1/a16 the first optimizer boundary uses
global LR `.000125*(16/4200)^2 = 1.8140589569160997e-9`; backbone is100×smaller.
There is no accidental first update at the un-warmed baseLR and no zeroLR
first update. A zero-warmup schedule is safe because the upstream formula is
called with consumed count>=1. Warmup3, flat50, stop88/100 are MMD100 choices,
not copied24epoch counters. With C4 gamma1 the flat/cosine/tail LR is constant
after warmup, while augmentation still changes at4/50/88.

EMA uses the **official existing ModelEMA `.9999/warmups1000`**, from the base
optimizer recipe, explicitly replacing C4 fine-tuning's warmups0 for newly
initialized MMD heads. Constant .9999 would retain about41.5% of initialization
after8800updates. This is frozen before training, not selected by H600.

Each normal boundary averages16 source images. Final8 images are normalized
by8 and committed before the epoch closes:1400images→88 attempts. FP16 loss
is divided before scaling; unscale/clip/step/update happen only at boundaries.
EMA advances **only when the optimizer update actually succeeds**, detected
by scaler scale not decreasing after `update()`. Overflow attempts are
counted separately; scheduler time follows consumed images even on a skip.
Saved model/EMA/AdamW moments are FP32; optimizer state/scaler/LRs, scheduler
clock, actual step/EMA counts and Python/NumPy/CPU/CUDA RNG are restored.
Native criterion loss is normalized per microbatch before accumulation; GT,
matching and DN normalizers plus HybridEncoder BN mean this is **not
mathematically equal to physical batch16**. Physical batch, accumulation and
the8image tail are recorded/frozen; arbitrary cross-batch resume is rejected.
H600 full diagnostics run only at predeclared25/50/75/100; they do not control
stages, saves, EMA, LR, stopping or checkpoint selection.

The official checkpoint carries O365→COCO pretraining lineage; MMD gradients
use only the official Train1400 annotations. Record that lineage with the
existing user authorization. Do not download external labels or datasets.

## 1. Fetch into your own worktree

The preparation is published on personal origin as **`handoff/r39-c4`**. The captain's final delivery report supplies the exact published SHA. Verify it after fetch before execution. Run the following only within the scheduling authorization above. Do not reset/switch your 1280 worktree.

```bash
REPO=/root/autodl-tmp/mmd
WORK=/root/autodl-tmp/mmd-r39-c4
git -C "$REPO" fetch origin refs/heads/handoff/r39-c4:refs/remotes/origin/handoff/r39-c4
git -C "$REPO" worktree add -b teammate/r39-c4 "$WORK" origin/handoff/r39-c4
git -C "$WORK" rev-parse HEAD
git -C "$WORK" status --short
```

If the worktree already exists, inspect it and reuse its exact approved commit;
do not overwrite local repairs. Keep upstream pointing to
`Hongyao-Chen/MMD_baseline` and publish project changes only to personal origin.

## 2. Inspect actual environment, then repair minimally if necessary

Example paths below are explicit proposed R39 paths; replace them with the
actual asset/interpreter paths after inventory. The old server used
`/root/miniconda3/bin/python`; it is not assumed valid now.

```bash
cd /root/autodl-tmp/mmd-r39-c4
PY=/root/miniconda3/bin/python
OPS=/root/autodl-tmp/r39-ops
mkdir -p "$OPS/logs"
"$PY" -c 'import sys,torch,torchvision; print(sys.executable); print(sys.version); print(torch.__version__,torchvision.__version__,torch.version.cuda)' \
  > "$OPS/logs/environment.stdout.log" 2> "$OPS/logs/environment.stderr.log"
"$PY" -m pip freeze > "$OPS/logs/pip-freeze-before.txt" 2> "$OPS/logs/pip-freeze-before.stderr.log"
nvidia-smi > "$OPS/logs/nvidia-smi.txt" 2> "$OPS/logs/nvidia-smi.stderr.log"
"$PY" -c 'import tensorboard,faster_coco_eval,calflops,scipy,yaml,PIL; print("C4 dependencies importable")' \
  > "$OPS/logs/dependencies.stdout.log" 2> "$OPS/logs/dependencies.stderr.log"
```

C4 uses `torch.cuda.amp.GradScaler` and explicit CUDA `autocast(dtype=float16)`;
weights, EMA, and AdamW moments stay FP32. Turing is not assumed to support BF16
or TF32. Both TF32 settings are disabled by the entry. There is no compile
requirement. Source verification rejects modified official files.

Local preparation did **not** install anything. Missing Mac packages were
tensorboard, faster-coco-eval, calflops, plus calflops' Transformers dependency.
`r39_requirements.txt` describes ordinary dependencies without torch wheels.
If the server lacks them, use the smallest necessary fixes **after permission**;
prefer an independent R39 environment if a fix would affect multimodal1280.
Pin the actual torch/torchvision pair with a constraints file. Example only for
an actually confirmed historical pair:

```bash
# Only after actual inspection and installation authorization:
"$PY" -c 'from pathlib import Path; Path("/root/autodl-tmp/r39-ops/torch-constraints.txt").write_text("torch==2.1.2+cu121\ntorchvision==0.16.2+cu121\n")'
"$PY" -m pip install -c "$OPS/torch-constraints.txt" -r r39_requirements.txt \
  > "$OPS/logs/install.stdout.log" 2> "$OPS/logs/install.stderr.log"
"$PY" -m pip check > "$OPS/logs/pip-check.stdout.log" 2> "$OPS/logs/pip-check.stderr.log"
"$PY" -m pip freeze > "$OPS/logs/pip-freeze-after.txt" 2> "$OPS/logs/pip-freeze-after.stderr.log"
```

Do not blindly run this against a different installed pair. The existing
torchvision0.16.2 native transform hooks and proven R12 torchvision0.22.1 hook
aliases are supported. Other versions require checking the actual API, then a
small specific repair and affected checks, not a generic compatibility shim.

Historical teammate `block.py` SHA
`d8b1419414ead3f652dd35763005befb121e9cc374925876e81ded34d9f3f0fe`
guarded only DINOv3's `torch._dynamo.config.accumulated_cache_size_limit` with
`try/except AttributeError`. C4 has no DINOv3 block and does not need that patch.
Its own `is_compile()` explicitly imports `torch._dynamo`; this passed on
local torch2.1.2. Do not copy the old server patch into unrelated C4 source.

## 3. Stage pinned assets and official MMD data

```bash
SRC=/root/autodl-tmp/r39-assets/DEIM
ARCHIVE=/root/autodl-tmp/r39-assets/DEIM-09d35d53d39ee3145a1e61e3a989b28b9468d1dd.zip
WEIGHT=/root/autodl-tmp/r39-assets/deim_dfine_hgnetv2_x_obj2coco_24e.pth
DATA=/root/autodl-tmp/mmd/datasets/Train2000
ANN=/root/autodl-tmp/r39-assets/coco
RUN=/root/autodl-tmp/r39-runs/c4-rgb1024
EXPORT=/root/autodl-tmp/r39-exports/c4-final100-H600

# Offline when the captain has transferred the two exact files:
"$PY" r39_assets.py --src "$SRC" --archive "$ARCHIVE" --weights "$WEIGHT" \
  > "$OPS/logs/assets.stdout.log" 2> "$OPS/logs/assets.stderr.log"
# If necessary and explicitly requested: same command plus --download fetches
# only the pinned source ZIP and official pretrained weight; never MMD data.

# Use existing validated COCO annotations if available by setting ANN to them.
# Otherwise create a new R11 conversion from local official labels, once:
"$PY" r39_c4.py prepare_data --dataset "$DATA" --data-root "$ANN" \
  > "$OPS/logs/data.stdout.log" 2> "$OPS/logs/data.stderr.log"

COMMON=(--src "$SRC" --archive "$ARCHIVE" --weights "$WEIGHT" \
  --images "$DATA/visible" --train-ann "$ANN/train.json" --val-ann "$ANN/val.json" \
  --run "$RUN" --batch-size 1 --accumulate 16 --workers 2 --threads 2)
```

Use a dedicated source directory. Existing modified teammate D-FINE/DEIMv2
trees cannot be relabeled as this DEIM pin. `r39_assets.py` verifies every
archive member against the deployed tree, never overwriting changed source.
R39 accepts R11 or teammate COCO files with the frozen split/12class mapping;
exact JSON bytes and every RGB image hash enter the training identity. Keep
annotations unchanged during a run. Unified scoring uses original YOLO labels,
not the possibly clipped COCO training representation.

The original Mac source ZIP and weight already exist at:

- `/Users/hualaiwu/Documents/mmd/DEIM-09d35d53d39ee3145a1e61e3a989b28b9468d1dd.zip`
- `/Users/hualaiwu/Documents/mmd/runs/ops/r28-research/dfine/deim_dfine_hgnetv2_x_obj2coco_24e.pth`

## 4. CPU check, real GPU admission, then complete training

Mac model evidence and a bounded Windows official-loader acceptance receipt
already exist in `docs/evidence/r39/`. They do not establish the current Linux
environment. Confirm the actual target's loader/dependency path with the
low-resource loader-only option, which constructs no model:

```bash
"$PY" r39_c4.py check_loader "${COMMON[@]}" --workers 0 --threads 1 \
  --output "$OPS/loader-check" > "$OPS/logs/loader.stdout.log" 2> "$OPS/logs/loader.stderr.log"
```

If a full fresh-object CPU preparation is necessary on the target after a
dependency/API repair, `prepare` runs actual one-image1024 forward and tiny128
backward/resume, CPU only. It is heavier than `check_loader`; run it only in
the agreed resource window:

```bash
"$PY" r39_c4.py prepare "${COMMON[@]}" --workers 0 \
  --output "$OPS/full-cpu" > "$OPS/logs/cpu.stdout.log" 2> "$OPS/logs/cpu.stderr.log"
```

After the scheduling/authorization decision at the top, run a disposable real
GPU pressure check. It uses128 highest-original-density source images in each
phase4/50/88 with actual augmentation, loss, FP16 AMP, gradient accumulation,
optimizer and EMA. It requires at least2 actual optimizer steps per phase and
real Mosaic coverage in the first phase and MixUp coverage only for physical
batch>=2; b1 must show zero MixUp. Record peak allocated/reserved,
minimum observed free VRAM, density, skip/EMA counts and throughput. A successful
bounded probe is not a worst-case-memory guarantee. Decide the safe physical
batch once, before the formal run; failed probes remain as evidence.

On real CUDA specifically verify first actual update LR, unscale/clip order,
the final8image group, optimizer88attempt accounting, any overflow skips and
EMA=actual optimizer updates. The CPU overflow-control test uses an explicitly
labeled scaler fixture; it does not replace this actual AMP check. Record the
actual torch/torchvision/CUDA build together with those results.
Include sparse and dense examples and the actual8image tail when reviewing
loss/AMP skips. On one real non-square H600 image, compare same-machine,
same-EMA validation-loader and exporter RGB tensors, class/coordinate mapping
and `orig_size=[width,height]`. This is a pipeline parity check, not a cross-GPU
exact-row gate. Reuse parent eight-image V16 receipt; no extra fusion matrix.

```bash
"$PY" r39_c4.py memory_probe "${COMMON[@]}" --device cuda:0 \
  --output "$OPS/probe-b1a16" > "$OPS/logs/probe.stdout.log" 2> "$OPS/logs/probe.stderr.log"
```

Then use the real100epoch schedule for epoch1 → durable exit75 → fresh process
resume epoch2 → durable exit75, inspect states, and export the fixed24-image
preview. These two complete epochs count toward100; do not start over after
success. Choose a new run directory if there is no valid committed epoch after
a failure; preserve the failed directory. `--resume` never resets state.

```bash
"$PY" r39_c4.py fit "${COMMON[@]}" --device cuda:0 --stop-after-epoch 1 \
  > "$OPS/logs/epoch1.stdout.log" 2> "$OPS/logs/epoch1.stderr.log"
# Expected workload exit75; inspect before resuming.
"$PY" r39_c4.py inspect --run "$RUN" > "$OPS/logs/inspect1.json" 2> "$OPS/logs/inspect1.stderr.log"
"$PY" r39_c4.py fit "${COMMON[@]}" --device cuda:0 --resume --stop-after-epoch 2 \
  > "$OPS/logs/epoch2.stdout.log" 2> "$OPS/logs/epoch2.stderr.log"
"$PY" r39_c4.py inspect --run "$RUN" > "$OPS/logs/inspect2.json" 2> "$OPS/logs/inspect2.stderr.log"
"$PY" r39_c4.py collect "${COMMON[@]}" --device cuda:0 --preview \
  --output "$OPS/preview24" > "$OPS/logs/preview.stdout.log" 2> "$OPS/logs/preview.stderr.log"
"$PY" r39_c4.py native_score --output "$OPS/preview24" \
  > "$OPS/logs/preview-score.stdout.log" 2> "$OPS/logs/preview-score.stderr.log"
```

Scorer rejects previews as formal endpoints. Use full-epoch timings, dense
probe throughput and actual device memory to estimate the remaining98epochs
plus inference/scoring, and confirm the authorized budget. Historical25–40h
was an estimate on a different context, not server acceptance. If the fixed
endpoint cannot fit, report pending; do not lower1024, stop early, or replace
the official C4 recipe with DEIMv2-X/crop settings.

## 5. Detached execution and immediate endpoint export/scoring

Use your existing SSH-independent `tmux`/`nohup` execution practice. No Windows
scheduling dependency exists. The shell below is an example detached final
stage after admission; all paths/args must be frozen in the job record. It
does not implement a new scheduler. Persist each stage's exit code. Stdout and
stderr go directly to separate files; do not stream progress bars through SSH.

Before training, the asset owner can preflight the frozen V16 scoring bank:

```bash
SCOREPY=/path/to/existing/fusion/python
"$SCOREPY" r38_r39_evaluate.py --check --asset-root /path/to/mmd-assets \
  --output /path/to/new/r39-v16-asset-check \
  > "$OPS/logs/scoring-assets.stdout.log" 2> "$OPS/logs/scoring-assets.stderr.log"
```

Example detached continuation (run within the R39 worktree; export variables
for the child). It stops at a failed stage; rerun only that failed stage.
Inspection and native scoring do not initialize CUDA.

```bash
export PY OPS SRC ARCHIVE WEIGHT DATA ANN RUN EXPORT
export SCOREPY=/path/to/existing/fusion/python
nohup bash -c '
  common=(--src "$SRC" --archive "$ARCHIVE" --weights "$WEIGHT" --images "$DATA/visible"
    --train-ann "$ANN/train.json" --val-ann "$ANN/val.json" --run "$RUN"
    --batch-size 1 --accumulate 16 --workers 2 --threads 2)
  stage() {
    name="$1"; shift
    "$@" > "$OPS/logs/$name.stdout.log" 2> "$OPS/logs/$name.stderr.log"
    rc=$?
    echo "$rc" > "$OPS/logs/$name.exit_code.txt"
    if [ "$rc" -ne 0 ]; then echo "$rc" > "$OPS/final_exit_code.txt"; exit "$rc"; fi
  }
  stage train-final "$PY" r39_c4.py fit "${common[@]}" --device cuda:0 --resume
  stage inspect-final "$PY" r39_c4.py inspect --run "$RUN"
  stage export-final "$PY" r39_c4.py collect "${common[@]}" --device cuda:0 --output "$EXPORT"
  stage native-final "$PY" r39_c4.py native_score --output "$EXPORT"
  stage unified-final "$SCOREPY" r38_r39_evaluate.py --candidates "$EXPORT" --output "$OPS/score-single-final" \
    --single-only --labels-dir "$DATA/labels" --dimensions-from-coco "$ANN/val.json"
  echo 0 > "$OPS/final_exit_code.txt"
' > "$OPS/logs/launcher.stdout.log" 2> "$OPS/logs/launcher.stderr.log" < /dev/null &
echo "launched PID=$! logs=$OPS/logs final_exit=$OPS/final_exit_code.txt"
```

After a crash, inspect `last.pth` and resume training at the committed epoch;
partial epochs are replayed. `--stop-file PATH` requests an epoch-boundary
checkpoint then exit75. Remove only that acknowledged request before resume.
There is no automatic OOM retry loop. Preserve logs/state and make the smallest
specific repair; checkpoint identity rejects changed code/runtime/recipe.
Do not bypass it by relabeling a checkpoint. An explicit, reviewed migration is
needed if a genuine repair changes the identity after training begins.

Partial export: preserve `index.json` and `shards/`, rerun the same collect
command with `--resume`; already complete shards are verified and reused. A
complete matching export is returned without rewriting candidate bytes. A
different checkpoint/runtime/device needs a new export directory.

At **each accepted training endpoint**, immediately infer, score, and record
it. The only formal candidate here is Final100. Retained25/50/75 snapshots
serve recovery/audit, not H600 selection. Epoch2 preview is engineering only.

Copy the export directory to the scoring asset owner; no checkpoint file is
required there. Frozen V16/add4 and coverage:

```bash
"$SCOREPY" r38_r39_evaluate.py --candidates /path/to/incoming/c4-final100-H600 \
  --output /path/to/new/r39-v16-add4 --asset-root /path/to/mmd-assets
```

Default is complete V16 + new native full-image source×4. Original thresholds,
OOF heads and R6/R7 witnesses stay frozen. No weight search. If a new baseline
was explicitly approved, pass its separately frozen `--baseline-spec JSON`;
R34 training-overlap H600 is not an automatically promoted baseline. The
shared scorer exposes single raw/NMS70, mAP/AP75/AP90/AP95, per-class metrics,
GT size coverage and new high-IoU coverage retained through actual fusion.
Coverage is descriptive, not AP or causal attribution.

## 6. Explicit production Test1000 interface

Only after separate production selection, with a1000-line basename list:

```bash
"$PY" r39_c4.py collect "${COMMON[@]}" --device cuda:0 \
  --images /data/Test1000/visible --split Test1000 --production \
  --test-list /data/Test1000/official-visible-filenames.txt \
  --output /root/autodl-tmp/r39-exports/c4-final100-Test1000 \
  > "$OPS/logs/test-export.stdout.log" 2> "$OPS/logs/test-export.stderr.log"
```

This reads images only. Native order remains intact; no cross-GPU exact-row
equality gate or forced reorder is imposed. Scoring rejects Test1000. The
frozen production hook is `r38_r39_credit.add_parent`; it accepts existing
V16 streams, native candidate rows and the frozen full RealCredit deployment
head. Production assembly/packaging remains the captain's explicit selected
recipe, not automatic research submission.

## Delivery checklist and stopping rule

Deliver one coherent endpoint record: Git SHA and any reviewed repairs; exact
source/config/weight hashes; actual interpreter/CUDA/GPU/dependencies; dataset
split and image/annotation identity; effective configuration; all stdout,
stderr and final exit codes; pressure and resume evidence; epoch timing/VRAM;
Final100 checkpoint/EMA fingerprint; H600 candidate hash/cache/report/native
posts; native/unified/frozen-add4 metrics, AP75/AP90 and coverage retention.
Report failures and pending stages truthfully. Keep large assets outside Git.

No new end-to-end Final100 endpoint exists yet. Local tests prove specified
CPU behavior only. If1280 is more valuable or C4 is not authorized, finish by
reporting **C4 ready/pending**, without starting the GPU.

Closeout receipts are under `docs/evidence/r39/`. Reuse them within their stated scope: `windows_loader_cpu.json` is paired with attempt03 `windows03_monitor.json` (exit0, actual-child peakRSS594.477MiB, minimum freeRAM6079.996MiB,8.063s). Earlier path-separator/output-directory launch failures are disclosed separately. Four stochastic loader batches happened to observe no Mosaic; dense augmentation remains a GPU admission item. `final_checks.json` records the last narrow EMA/MixUp/epoch checks and CPU-safe RNG correction. Do not repeat completed CPU model research. Only fill target-side environment/GPU/parity gaps after explicit authorization. The final shared scorer includes the native EMA/RGB contract and label/dimension override fix from main `7159c8c`.
