# R38 C3-X engineering and CPU admission

2026-12-03. **R38 is an independent, fixed Final100 training/export/evaluation implementation. Local CPU component admission passed10/10 in26.05s; the two final AMP-overflow/EMA-resume and distinct-partner MixUp regressions also passed. Real Windows loader admission is a separate bounded command and is not yet claimed passed. No GPU work or task registration has occurred.** [Local receipt](evidence/r38/local_cpu.json), [final regressions](evidence/r38/final_fix_cpu.json).

## Frozen experiment

- Original public COCO **DEIMv2-X** initialization, SHA `c15e1860118e6841f8f803219507dbfb630c2aa0164ab723c339b94e554bae7f`; no R34/MMD checkpoint initialization.
- Original Train1400/H600 split, RGB straight-resize1024 + ImageNet normalization; natural100 epochs, b2/a8 effective16, workers2, seed0, full backbone, native AMP, fixed Final100 EMA.
- Exact R28 recipe SHA `62e5895001626f01ed8453d6d8dd3962f444056635b76b853aaef106d3db015b`. Original model/loss/matcher/AdamW/global LR2.5e-4/DINO LR5e-6, warmup3, flat50, noaug92, matcher83, EMA .99995/2000 unchanged. R33/R34's augmentation cutoff99 is **not** imported.
- Every epoch is 1400 unique source presentations, 700 microbatches, 88 accumulation boundaries (87×16 + final8 images); 8800 boundaries at Final100, actual Adam updates may be lower through native AMP skips. No new schedule based on a changed epoch length.
- Exactly350 crop samples and1050 native samples each epoch. Every fourth b2 minibatch is reserved, phase rotated by epoch. The source order is seeded per epoch using a local RNG; no GT/label/score-dependent selection. Four corners cycle independently of labels; counts differ by at most1 per epoch and are exactly8750 each over100 epochs.
- Native minibatches use the unchanged original dataset Compose **and full b2 native collator**. Crop minibatches use R37 `.625` ceil windows; retain every intersecting GT whose clipped width and height are≥1 native crop pixel, including truncated targets; empty windows stay empty. Crop preprocessing is only Resize/ConvertPILImage/Normalize/ConvertBoxes. No Mosaic, affine, ZoomOut, IoUCrop, horizontal flip, MixUp, CopyBlend, multiscale, or target-aware retry on these slots.

Batch-aligned slots preserve the original two-image collator pool on native batches. This is a new whole training recipe; historical R28 is not a matched control or evidence of a causal crop-only gain. Final100 is the sole primary readout; no H600 Best selection, rollback or early stop. H600 retains historical-selection/shared-scene limitations.

## Files and reuse

| File | Responsibility |
|---|---|
| `mmd_r38_c3.json` | Frozen C3 additions to hash-bound R28 recipe |
| `r38_data.py` | Epoch/token sampler, spawned-worker-safe dataset/collator, exact25% crop slots |
| `r38_train.py` | R28 config/model/epoch reuse; R33/R34-style complete-state checkpoints, dense smoke, natural fit |
| `r38_cpu.py` | Real bounded loader admission; tiny native epoch/restore; optional full-X CPU path |
| `r38_export.py` | Final100 EMA native full-image H600 export, atomic portable sidecar |
| `run_mmd_r38_windows.ps1` | Explicit manual Start, serial scoring-check→dense smoke→epoch1→restore epoch2→fit→export→score |
| `r38_manual_task.xml` | Disabled, no-trigger template; no task is registered by delivery |
| `r38_local_admission.py`, `tests/test_r38_admission.py` | Local CPU checks/logging; full native component bodies isolated from absent model packages |

Reuse: `r28_deimv2`, `r15_deimv2`, `r11_deim_runtime`, `r12_deim_transforms`, R37 crop prototype, existing `r5a_windows_process.ps1` Job Object and `r18_windows_gpu.ps1` GPU guard. All R34 source, runtime assets and shared files remain outside this change. Consulted R30 (including final appendix), R28 implementation/execution, R35, R37 scale/decision, R33/R34 handoff, R32 near-tie contract, and teammate RGB+IR training code; no teammate architecture redesign imported.

## State and recovery

Each completed epoch atomically publishes `runs/ops/r38-c3/train/last.pth`, retaining live FP32 model, FP32 EMA and update count, FP32 AdamW moments/native step type, full tracked FlatCosine scheduler, native warmup scheduler, GradScaler, Python/NumPy/torch CPU/CUDA RNG, source/recipe/data identity and telemetry. Restore checks epoch, LRs, scheduler, EMA, scaler and optimizer clocks, plus DINO masks. Fresh spawned workers inherit each restored epoch's RNG; slot schedule derives solely from seed+epoch. No half-state conversion or automatic batch/input changes.

Initial GPU launch first runs three disposable dense128-source pressure phases at epoch indices4/50/92, exercising native augmentation and crop slots with eight accumulated boundaries each. It then fits full epoch1, exits the worker, restores full epoch2 in a new worker, and proceeds to100. These first2 epochs count toward the100, and their full-epoch timings are retained. Smoke allocated/reserved/free memory is recorded without an automatic free-memory threshold or b1 fallback.

**Required future GPU admission checklist (not executed now):** one physical b2 batch containing two real empty crop windows, and one real dense crop batch; native matcher/FGL/full backward with finite losses and unscaled gradients; actual DN query count and peak VRAM recorded. Keep every valid intersecting GT and all empty windows. This checklist is for the next explicitly authorized GPU stage, not a claim of CPU validation of CUDA behavior.

`Stop` requests a committed-epoch pause (exit75); `Start -Resume` retains all previous successful smoke/fit/export outputs and resumes the last complete epoch. Score outputs are attempt-specific. Export validates/reuses an existing complete endpoint. Failed partial export directories remain as evidence. If failure occurred before the first complete epoch, preserve the failed `train` directory under a timestamped sibling before an explicit fresh Start; never silently discard it. Non-OOM errors and OOM both stop for user resource decisions. No automatic retries or model changes.

The fit worker requests an epoch-boundary pause around its50h allowance, leaving the intended endpoint at100. Task Scheduler/Job Object have a bounded cleanup grace. Resume is a new explicit authorization, not an implicit unlimited budget. Actual30–50h feasibility is determined by the measured GPU stages and user; no automatic epoch/input/batch reduction.

## CPU admission and its limits

Local test command (existing environment; no package installation):

```zsh
/Users/hualaiwu/.conda/envs/py311/bin/python r38_local_admission.py \
  --source-root /Users/hualaiwu/Documents/mmd/runs/ops/r15-research/deimv2/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035 \
  --output runs/ops/r38-c3/local-admission-final
```

This exercises actual torch DataLoader and two spawn workers, exact native collator/Compose bodies, clipping/empty targets, production crop conversions, and tiny-model native epoch/accumulation/EMA/AdamW/scheduler/CPU GradScaler save/restore. The epoch3→4 resumed branch must equal the uninterrupted branch in tensors and RNG. AST isolation only removes imports/decorators and supplies logging/distributed-identity fixtures; it does not replace tested algorithms. Local torch2.13.0/torchvision0.28.0 differs from pinned Windows2.7.1+cu128/0.22.1+cu128. Missing real local COCO/RGB and full engine dependencies prevent claiming local full-X/real-data admission.

**Coordinated Windows CPU admission** (only after parent grants a bounded slot):

```powershell
Set-Location C:/Users/96451/projects/mmd
pwsh -NoProfile -File ./run_mmd_r38_windows.ps1 -Mode Prepare
```

Prepare now uses `r38_train.py prepare-loader`: CUDA disabled,1 thread, BelowNormal, no X model allocation, checkpoint load or detector forward. It verifies public-init/source/split bytes;8 real RGB sources pass through the actual R38/native loader at4/50/92. CPU fixture selection explicitly includes two real empty crop windows; formal training selection remains label-independent. Tiny-model state evidence is inherited from the local CPU receipt, not rerun in this loader-only entry. No R38 Windows real-data receipt was found in the retained artifacts, so this check remains pending. Optional `prepare-bounded` retains the tiny native-state check, and `prepare` is the original full-X CPU path; neither is the current `Prepare` launcher target.

Final correction: `r38_runtime.py` preserves R28's data-progress LR and actual tail-group normalization, but EMA advances only with successful optimizer updates. Checkpoints/export record attempted boundaries, successful updates, AMP skips and EMA updates; Final100 requires8800 attempts, not8800 successful EMA updates. The existing MixUp and real CPU GradScaler overflow/restore tests passed in a two-test closeout run; see [final_fix_cpu.json](evidence/r38/final_fix_cpu.json). The original10-test [local receipt](evidence/r38/local_cpu.json) is preserved unchanged. The helper now correctly lists12 available tests and hashes the new runtime; no full suite was rerun during closeout.

## Manual Windows commands

**Start requires both explicit acknowledgements:** R34's entire production chain has completed, including production selection, Test1000, submission delivery and GPU completion; and the user authorizes R38 GPU use. R34 training/H600 completion alone is insufficient. These switches never infer permission. No watcher automatically follows R34.

```powershell
Set-Location C:/Users/96451/projects/mmd
# Only after both decisions above and the real CPU receipt:
pwsh -NoProfile -File ./run_mmd_r38_windows.ps1 -Mode Start -GpuAuthorized -R34EntireProductionCompleted
pwsh -NoProfile -File ./run_mmd_r38_windows.ps1 -Mode Status
pwsh -NoProfile -File ./run_mmd_r38_windows.ps1 -Mode Wait
pwsh -NoProfile -File ./run_mmd_r38_windows.ps1 -Mode Stop
# Explicit continuation after a safe pause/failure with a committed last.pth:
pwsh -NoProfile -File ./run_mmd_r38_windows.ps1 -Mode Start -Resume -GpuAuthorized -R34EntireProductionCompleted
```

Optional `-FusionPython C:/Users/96451/.conda/envs/fusion/python.exe` identifies the separate CPU scoring environment. Optional `-BaselineSpec C:/.../frozen-approved-baseline.json` is only for an explicitly frozen later baseline; the default is V16. Shared evaluator/credit/spec SHA bind the attempt. Before any CUDA stage the shared evaluator's `--check` verifies required scoring asset bytes. No AP or fitting is performed by this preflight.

PowerShell local scheduled task owns the detached pipeline; private Job Objects own children, shared `Local\MMD-R5A-GPU` mutex and task/Python/GPU guards reject contention. Interactive Windows principal requires the user remain logged in. stdout/stderr go directly to separate files, no progress is streamed to SSH. Final workload exit code and per-stage cleanup/exit records persist under `runs/ops/r38-c3/attempts/<attempt>/`. Launcher output is launch state, paths and final code only.

## Native export and immediate scoring

After Final100, the pipeline immediately calls `r38_export.py`, then `r38_r39_evaluate.py` in the fusion environment. Main endpoint: whole-image RGB1024 FP32 EMA, official flattened query×class top300, threshold0, clipped normalized boxes, no NMS in export, original row order. Serialization is `[class,cx,cy,w,h,confidence]`. `report.json` contains H600/1400/epoch100, candidate/checkpoint SHA, full identity, inference, dimensions/classes/stems and no checkpoint dependency for scoring. Frozen V16+new4 and single raw/NMS70 are scored, including AP75/90 and coverage/retention. See [shared contract](MMD_R38_R39_evaluation.md). No crop-window search, downstream tuning, Test1000 or submission task is added here.

Exact Mac commands after the native endpoint exists (from an authorized launch):

```zsh
ssh -n -o ConnectTimeout=30 tianxuan '"C:/Program Files/PowerShell/7/pwsh.exe" -NoProfile -File C:/Users/96451/projects/mmd/run_mmd_r38_windows.ps1 -Mode Status'
mkdir -p runs/incoming/r38
scp -r tianxuan:C:/Users/96451/projects/mmd/runs/ops/r38-c3/endpoint runs/incoming/r38/
scp -r tianxuan:C:/Users/96451/projects/mmd/runs/ops/r38-c3/evaluations runs/incoming/r38/
/Users/hualaiwu/.conda/envs/fusion/bin/python r38_r39_evaluate.py \
  --candidates runs/incoming/r38/endpoint --output runs/ops/r38-c3/mac-score-01 \
  --asset-root /Users/hualaiwu/Documents/mmd
```

The Mac scorer requires its local frozen V16 candidates/OOF heads. It does not require the training checkpoint, Windows drive letters to exist, or cross-device row-by-row equality. The exporter hash remains the model evidence; native order and reasonable near-tie numerical differences are retained.
