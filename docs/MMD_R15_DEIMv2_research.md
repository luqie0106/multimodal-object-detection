# R15: pinned DEIMv2-L source and implementation recommendation

Research date: **2026-11-28**. Scope: official source/config, public checkpoint metadata/header, and existing R11/R12 adapter comparison. No model execution, GPU work, installation, or environment changes were performed. The complete checkpoint payload has **not** been downloaded or numerically validated. Main agent owns implementation and execution.

**Revised user requirement:** **1024, 100 full epochs**, retaining25/50/75/100 and separate Best. Implemented in `r15_deimv2.py` and `mmd_r15_deimv2.json`, using official **DEIMv2-DINOv3-L** plus the verified R11 lifecycle helpers and R12 torchvision fix. The official Large recipe is68 epochs; the100-epoch schedule below is an explicit retiming, not an upstream preset. Windows save/resume/export and memory admission remain outstanding. Healthy training has **no forced36-hour cutoff**. RF Large100 runs first; this DEIMv2 adapter imposes no RF Medium-full prerequisite.

## 1. Exact source and license

| Item | Verified value |
| --- | --- |
| Official repository | <https://github.com/Intellindust-AI-Lab/DEIMv2> |
| `main` at research time | `f005f50ce565e63f6c298feccb51901a98c3d035` |
| Commit date/message | 2026-10-23 10:47:06 UTC; `docs: fix FLOPs in DEIMv2` |
| Source archive | <https://codeload.github.com/Intellindust-AI-Lab/DEIMv2/zip/f005f50ce565e63f6c298feccb51901a98c3d035> |
| Downloaded archive | 1,590,262 bytes; SHA-256 `cb9ad7c72b25ab22388c30631ded5a2ffaf54e897bdd421777d3a482923e5a9e` |
| Large config | `configs/deimv2/deimv2_dinov3_l_coco.yml` |

All upstream paths below refer to that commit, accessible as `https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/<path>`. Local source evidence is under `runs/ops/r15-research/deimv2/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035/`; the archive and API/header evidence are in its parent. `runs/` is already ignored.

**License is the custom DEIMv2 License, not Apache-2.0.** [Pinned `LICENSE.md`](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/LICENSE.md), §§1–6: code, architectures, configs and released weights permit non-commercial research/evaluation/fine-tuning; commercial use requires a separate license. Redistribution retains the license, attribution and modification notices. “Non-commercial” excludes uses primarily intended for monetary compensation; this source alone cannot resolve a prize competition's terms. Record the applicable competition/use basis rather than marking it permissively licensed. No additional blanket approval workflow is proposed.

DINOv3 third-party code/weights retain their own terms, explicitly acknowledged by DEIMv2 §6 and headers in `engine/backbone/dinov3/`. [DINOv3 license](https://github.com/facebookresearch/dinov3/blob/ffb4bb89c6558ca3244655c25a3955d01788b732/LICENSE.md) is also custom; retain its redistribution/research attribution terms. A copy is saved as `runs/ops/r15-research/deimv2/DINOv3_LICENSE.md`.

## 2. Public pretrained weights: actionable pin

The pinned README's model zoo (line 103) lists **L: COCO AP 56.0, 32.2M parameters, 144.5 GFLOPs, 10.47 ms**. These are upstream benchmark figures, not 1024 training measurements. Large means a **DINOv3 ViT-S/16 backbone**, not ViT-L. Do not select the similarly named `deimv2_hgnetv2_l_coco.yml` or the old `deim_dfine` recipe.

Official public links:

- Google Drive full checkpoint: <https://drive.google.com/file/d/1dRJfVHr9HtpdvaHlnQP460yPVHynMray/view?usp=sharing>; download form `https://drive.google.com/uc?id=1dRJfVHr9HtpdvaHlnQP460yPVHynMray`. The page probe returned a sign-in link; full download/hash was not verified.
- Quark mirror: <https://pan.quark.cn/s/966b7ef89bdf> (README-listed; payload unverified).
- **Recommended reproducible initialization:** official, ungated Hugging Face repo <https://huggingface.co/Intellindust/DEIMv2_DINOv3_L_COCO>, revision **`6ce90ce18c14271c8ce145c35626d9a6544f881b`**.
  - Weights: <https://huggingface.co/Intellindust/DEIMv2_DINOv3_L_COCO/resolve/6ce90ce18c14271c8ce145c35626d9a6544f881b/model.safetensors>
  - Config: <https://huggingface.co/Intellindust/DEIMv2_DINOv3_L_COCO/resolve/6ce90ce18c14271c8ce145c35626d9a6544f881b/config.json>
  - Published LFS SHA-256: **`c0d0f45fa62b785126db5b40f5530866fecaab2d340cea812d2ba5f0f5646163`**; size **130,596,044 bytes**. This is repository metadata, not a locally computed whole-payload hash. Verify after acquisition.

A public HTTP range request returned 206. Only the safetensors header was inspected: 807 tensor entries plus metadata; backbone patch embedding `[384,3,16,16]`; COCO classifier weights `[80,224]` for encoder and decoder layers 0–3; denoising embedding `[81,224]`; anchors `[1,8400,4]` and valid mask `[1,8400,1]`. Header evidence is `hf_model_header.json`; API records are `hf_repo.json` and `hf_tree.json`. The file contains model tensors, **not optimizer/scaler/RNG/EMA-history resume state**; its precise equality to the Drive checkpoint's EMA is unverified.

**Important loading detail:** safetensors metadata maps omitted aliases `decoder.up → decoder.decoder.up` and `decoder.reg_scale → decoder.decoder.reg_scale`. Restore these two aliases explicitly before applying the R11-style strict transfer allowlist (or use a shared-tensor-aware loader). Plain `load_file()` followed by the current R11 missing-key check will reject the artifact. Do not broadly ignore missing tensors. Preserve the scalar dtypes in the model: YAML `reg_scale: 4` creates an integer parameter; not every tensor should be converted to FP32.

For 12-class/1024 transfer, regenerate only `decoder.anchors`/`decoder.valid_mask`; reinitialize only `decoder.denoising_class_embed.weight`, encoder classifier weight/bias, and four decoder classifier weight/bias pairs. The expected new anchor count is **21,504** (`128²+64²+32²`), and class heads are 12 rows. Check every other tensor's key/shape. Load the entire detector before EMA creation.

Set **`DINOv3STAs.weights_path: null`** when transferring the full detector. `engine/backbone/dinov3_adapter.py:88–101` otherwise optionally loads a relative backbone path, and silently prints “from scratch” if absent. A full detector checkpoint supplies the DINOv3 weights, so a separate gated Meta download is unnecessary; a failed full transfer must not silently become scratch training. The official standalone backbone filename is `ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth`.

## 3. Actual official Large configuration

Include chain: `configs/deimv2/deimv2_dinov3_l_coco.yml` → `configs/dataset/coco_detection.yml`, `configs/runtime.yml`, `configs/base/dataloader.yml`, `configs/base/optimizer.yml`, `configs/base/deimv2.yml`.

| Component | Effective official setting |
| --- | --- |
| Model | `DEIM(backbone=DINOv3STAs, encoder=HybridEncoder, decoder=DEIMTransformer)` |
| Backbone | `dinov3_vits16`, 384-dimensional ViT, 12 blocks, 6 heads, patch16, 4 storage tokens; trainable; interactions `[5,8,11]` |
| Spatial adapter | `conv_inplane: 32`, `hidden_dim: 224`, 3 scales at strides 8/16/32 |
| Encoder | channels `[224,224,224]`, width224, FFN896, 8 heads, one encoder layer on level2 |
| Decoder | width224, 4 layers, FFN1792, 300 queries, 100 denoising queries, reg_max32, points `[3,6,3]` |
| Input | RGB square resize640; `/255`, then mean `[.485,.456,.406]`, std `[.229,.224,.225]` **in both train and val/inference** |
| Optimizer | AdamW LR `5e-4`; both DINOv3 parameter groups LR `1.25e-5`; betas `[.9,.999]`; WD `.000125`; norm/bias exclusions from Large config; clip `.1` |
| Batch/schedule | train total32; val64; `epoches: 68`, `flat_epoch: 34`, `no_aug_epoch: 8`, warmup2000 iterations, minimum LR factor `.5` |
| Augmentation | policy `[4,34,60]`; Mosaic512 only after adapting to1024 (official output320); MixUp `.5` in `[4,34)`; CopyBlend `.5` in `[4,60)`; multiscale repeat3 |
| Loss/matcher | MAL1, L1bbox5, GIoU2, FGL.15, DDF1.5; matcher switches at epoch index50 to score×IoU⁴ matching |
| EMA/AMP | enabled by optimizer include; EMA decay `.9999`, warmups1000, start0; AMP forward and FP32 loss |

The inline comment beside `epoches: 68` is stale; use the actual value. Relevant model implementation: `engine/backbone/dinov3_adapter.py`, `engine/backbone/dinov3/vision_transformer.py`, `engine/deim/hybrid_encoder.py`, `engine/deim/deim_decoder.py`, `engine/deim/deim_criterion.py`, `engine/deim/matcher.py`.

## 4. Implemented fixed100-epoch adaptation

The user's revised schedule is100 **total full** epochs, retaining an eight-epoch low-augmentation tail. It is not100 plus8 or100 truncated epochs. Initialize from full COCO detector weights with new12-class heads; freeze the schedule before outcome inspection and do not terminate a healthy run for an elapsed-time estimate.

Exact overrides after resolving includes:

```yaml
num_classes: 12
remap_mscoco_category: false
device: cuda
use_amp: true
use_ema: true
sync_bn: false
seed: 0
eval_spatial_size: [1024, 1024]
DINOv3STAs:
  weights_path: null
  finetune: true
epoches: 100
lrsheduler: flatcosine  # upstream spelling
flat_epoch: 50
no_aug_epoch: 8
lr_gamma: 0.5
DEIMCriterion:
  matcher:
    matcher_change_epoch: 77
```

Additional mandatory nested edits (retain the rest of the official recipe):

- Both loader `Resize.size=[1024,1024]`; training Mosaic `output_size=512`; **retain Normalize**. Images come from `visible/` as RGB; this is a 3-channel branch, not RGB/IR/depth concatenation.
- Training `total_batch_size=2`, accumulation8 (**effective16**); validation/export batch1. Set `num_workers=2`, keep nonpersistent workers for epoch-state propagation, and install the R12 hooks in spawned workers.
- Collator `base_size=1024`, **`base_size_repeat=null`** to disable accidental768–1280 multiscale; `mixup_epochs=[4,50]`, `copyblend_epochs=[4,92]`, `stop_epoch=92`; transform policy `epoch=[4,50,92]`. Preserve upstream probabilities/CopyBlend parameters and Mosaic cache. Use a run-local `vis_save` with `data_vis=false`: the collator constructor deletes existing files in its `vis_save` directory when these augmentations are enabled (`engine/data/dataloader.py:130–134`).
- Matcher77 scales the actual Large switch50 by `92/60`, rounded, preserving its relation to the end of the augmentation phase. The README's generic approximate90% example is not the Large config's actual50/60 ratio. Flat50 follows `4+92/2`.
- Scale **all configured LRs** by effective batch/32, not just global LR. At effective16: global **`2.5e-4`**, both DINOv3 groups **`6.25e-6`**. Keep WD and group regexes from the Large config. This follows upstream linear scaling; it is a fixed quality-oriented choice, not a proven MMD optimum or a new experiment grid.
- Use R11's three-epoch warmup: `warmup_iter=3*len(train_loader)` (2100 microbatches for b2,4200 for b1). Scheduler progression remains image/epoch-based. Apply README§3.2's EMA batch rule at16/32: **decay `.99995`, warmups2000**, updated on accumulation boundaries. Both b2/a8 and b1/a16 yield88 boundaries per1400-image epoch, including the final8-image group, or8800 over100 epochs; AMP skips can reduce successful optimizer steps. The full100 duration is user-fixed; no evidence establishes it as the optimum for this new effective batch.
- Save resumable `last.pth` every epoch; retain **`epoch025.pth`, `epoch050.pth`, `epoch075.pth`, `epoch100.pth`** and **`best.pth`**. Primary checkpoint is fixed final100 EMA. Best is selected on native H600 COCO AP across all epochs and explicitly marked `checkpoint_selection_bias=true`; final isfalse. Evaluate EMA each epoch without rollback/EMA-decay search. Current adapter is exactly Train1400/H600; no Train2000 training overlap.

The four early low-augmentation epochs are not a sufficient memory admission for the complete run. Exercise the epoch4 Mosaic/MixUp and CopyBlend regimes with real high-object-count samples before committing the full run. This also catches denoising-query memory spikes.

## 5. 1024 on 8 GB: conditional, measurable admission

The ViT sees **4096 image tokens +5 special tokens** at1024 versus1600+5 at640. Spatial feature storage is roughly2.56×, while a materialized global attention matrix is roughly6.53×. One six-head attention matrix at1024/b1 is about192.5 MiB FP16 or385 MiB FP32, before gradients/workspace; twelve blocks and b2 make math attention expensive. Parameter+gradient+Adam moments+EMA FP32 storage alone is roughly0.6 GiB, not a training peak estimate.

`engine/backbone/dinov3/layers/attention.py:106–118` uses **PyTorch SDPA**, with RoPE computed in FP32 and q/k cast back. Efficient CUDA SDPA availability on the actual Windows/Torch/GPU combination matters. Do not claim FlashAttention is being used merely because SDPA is called. `engine/backbone/dinov3/vision_transformer.py:332–346` runs all blocks without activation checkpointing; the adapter's `torch.utils.checkpoint` import is unused. There is no working config switch for gradient checkpointing in this path.

**Primary admission:**1024/b2/a8 AMP, full model trainable, real augmented step, optimizer initialized, EMA present, and final native export. Measure allocated/reserved peak, free device memory and epoch time; retain the project's512 MiB minimum reserve in the admission probe. Formal training logs headroom but does not terminate a healthy run solely for crossing this telemetry threshold. R12 HGNetv2-L's recorded4430 MiB at1024/b2 (`mmd_r13_deim_full_proposal.json`) does **not** establish DEIMv2 fit.

If b2 truly OOMs or misses the reserve,1024/b1/a16 is the bounded memory fallback at the same effective LR/EMA. Accumulation does not reproduce b2 BN or augmentation: batch1 MixUp duplicates the same image/labels; CopyBlend has only a single image's object pool. Explicitly freeze/document that recipe difference rather than labeling it equivalent. If even b1 fails, a separately verified non-reentrant per-ViT-block checkpoint wrapper is the next implementation option; do not pretend an upstream flag enables it, or silently switch model/resolution. Runtime estimates guide scheduling, not a forced stop.

Avoid the stock solver's pre-training profiler for admission: `engine/misc/profiler_utils.py:28–37` deep-copies the model and **forces math SDPA**, creating an unnecessary peak unlike the training backend.

## 6. Windows dependencies and verified reuse

Official `requirements.txt`: torch2.5.1, torchvision0.20.1, faster-coco-eval≥1.6.7, PyYAML, tensorboard, scipy, calflops, transformers. README recommends Python3.11 and reports2.4.1/2.5.1 testing; this is not Windows validation. Existing project setup pins **torch2.7.1+cu128 / torchvision0.22.1+cu128 / transformers4.51.3**, plus Pillow, NumPy<2.3, gdown and ensemble-boxes. Prefer testing the existing isolated DEIM interpreter before any install; do not blindly apply upstream requirements and downgrade the project's CUDA pair. HF safetensors loading needs the `safetensors` package already commonly supplied with transformers; verify its presence/version. Plain HTTPS acquisition does not require Hugging Face login or `from_pretrained()`.

The active Large path is PyTorch SDPA + grid_sample deformable attention (`engine/deim/utils.py:73–143`): no custom CUDA extension build, flash-attn, Triton or xformers install is required by that path. An unused `dinov3/layers/sparse_linear.py` imports xformers; `layers/__init__.py` does not import it. The included FP8 helper uses torch and is not selected by Large. Windows wheel/import compatibility of faster-coco-eval and the exact existing environment remain execution checks.

Use one ordinary Python CUDA process, not the README's Linux `CUDA_VISIBLE_DEVICES=... torchrun` launcher. `sync_bn=false` avoids distributed conversion but **does not remove the explicit SyncBatchNorm layers** constructed by DINOv3STAs. At uninitialized distributed/world-size1 they should take the local BN path; verify that in the Windows smoke. DataLoader worker functions must be module-level/picklable and the launcher guarded by `if __name__ == '__main__'`.

Comparison against the local official R11 source ZIP (`09d35d53d39ee3145a1e61e3a989b28b9468d1dd`) found these files **byte-identical**, not merely similar:

| DEIMv2 source path | SHA-256 | Reuse |
| --- | --- | --- |
| `engine/solver/det_engine.py` | `075ff7f5d07d3f159d590d249c612196ced95046779cc996c6aa4ee2050b9a8d` | `r11_deim_runtime.epoch_function` patch anchors match |
| `engine/optim/lr_scheduler.py` | `e02199d51be78a434771ff51ce4d22f11f7c83756d62f3104263568206a15374` | `tracked_schedule` |
| `engine/optim/ema.py` | `bdd8ab69529b086f4ff4f229328a79e2153cbf6bda1c09fd015d7cb447bf208a` | FP32 EMA lifecycle |
| `engine/data/transforms/_transforms.py` | `c58f6528f01e40b5827a6ed4df5a348c67ab0ef600cdbc4efa83a6d43fb207d2` | `r12_deim_transforms.install/configure_workers` |

This is static compatibility evidence; Windows execution is still required. Reuse `cpu_state`, `assert_fp32` (including intentional invalid-anchor +inf exception), `capture_rng`, `restore_rng`, and atomic write/candidate serialization. Preserve FP32 floating model/EMA/Adam state and integer/bool buffers. Do not reuse `r11_deim_setup.prepare_source()` or `r11_deim.runtime()` unchanged: they enforce the old archive/path/registry and 100-epoch recipe. Register a distinct DEIMv2 source and weights identity. Both repositories expose a top-level `engine`; use a fresh process with one pinned source root and verify `engine.__file__`.

## 7. Train, EMA, resume and export pitfalls

**Stock CLI:** `train.py -c <config> --use-amp --seed 0 -t <checkpoint.pth>` fine-tunes; `-r <last.pth>` resumes; `--test-only -r <checkpoint.pth>` evaluates. `-t`/`-r` are mutually exclusive. These accept native dict checkpoints, not the HF safetensors file directly. For MMD, use the R11-style `BaseSolver` adapter and strict transfer rather than stock `DetSolver.fit()`.

- `engine/solver/_solver.py:164–250` silently tolerates arbitrary missing/mismatched tensors and tries an Objects365→COCO class map; use the explicit12-class allowlist instead.
- `engine/solver/det_solver.py:78–83,108–114,159–163` rolls back to `best_stg1.pth`, saves `last.pth` only before the last phase, and can roll back again while changing EMA decay. This does not meet a fixed final-epoch protocol.
- `engine/optim/lr_scheduler.py` has no state serialization; the solver reconstructs it after native resume. Keep `r11_deim_runtime.tracked_schedule`, construct it before `load_state_dict`, and verify `last_iter`, LRs and recipe.
- `engine/optim/ema.py:33–78` saves module+updates, not decay/warmup/start. Pin these in run identity. Its decay lambda captures constructor decay; assigning `ema.decay` alone does not change the update lambda. Avoid native decay-search behavior.
- R11's epoch patch updates EMA on accumulation boundaries, including an AMP step skipped for overflow. Record actual optimizer steps separately; do not equate `ema.updates` to successful updates. Its scheduler is stepped after the batch, so retaining it also retains upstream warmup ordering.
- For known local native checkpoints containing NumPy RNG, load with explicit `weights_only=False` as R11 does; newer torch's default differs from the upstream2.5-era calls. Model-only HF safetensors needs no pickle loading.
- Epoch-boundary resume must restore model/EMA/optimizer/scaler/scheduler, Python/NumPy/CPU/CUDA RNG and identity. Keep nonpersistent workers, reset loader epoch, and verify actual next-epoch progress. Worker caches/prefetch are not independently serialized, so do not claim arbitrary mid-batch bitwise replay.

**Candidate export:** adapt `r11_deim.collect()` and add **ImageNet Normalize** after square RGB resize/to_tensor. Load `last.pth['ema']['module']` strictly with the exact effective1024 config. Expect `[B,300,12]` logits and `[B,300,4]` normalized cxcywh. The official `engine/deim/postprocessor.py:50–64` applies sigmoid then flattened query/class top300, with original target size **`[width,height]`**, no NMS. Preserve that native branch as the primary protocol; one-best-class-per-query is a different export. Existing R11 collection code already writes both but lacks DINO normalization. Verify inference preprocessing against val transforms and candidate serialization before full collection.

**ONNX, if requested later:** `tools/deployment/export_onnx.py -c <effective.yml> -r <last.pth> --check`, opset17, loads EMA preferentially and deploys model/postprocessor; outputs labels/boxes/scores with dynamic batch only. The stock script creates **batch32** dummy images at the configured resolution (`:58–61`) and runs a forward without an inference-mode guard; use a separate batch1/inference-mode exporter for this hardware. Preprocessing normalization is outside the graph. Native PyTorch candidate export does not need ONNX/TensorRT. README specifies TensorRT≥10.6 for stable FP16 and reports incorrect results with10.4; deploy parity remains a separate validation.

## 8. Implementation handoff / outstanding blockers

Implemented distinct R15 recipe and adapter around the official **Large YAML + BaseSolver**, with archive byte verification, HF alias restoration, strict transfer, DINO parameter groups, official val normalization, CopyBlend/matcher retiming, EMA evaluation and resumable checkpoints. Source/evidence stays under already ignored `runs/`; weights stay under ignored `weights/`. `prepare` is CPU-only verification/model transfer, not a downloader or environment installer.

Outstanding admission evidence: (1) full public checkpoint hash and strict CPU transfer, including aliases and finite DINO qkv bias masks; (2) installed Windows imports/worker transforms and real1024 AMP forward/backward with augmentation; (3) ≥512 MiB memory reserve including optimizer/EMA and native inference; (4) epoch1 save→epoch2 resume plus native candidate export parity. The DINO qkv bias masks are initialized to NaN by the constructor (`layers/attention.py:30–40`) and supplied by pretrained state: reject missing/nonfinite masks rather than exempting them like derived anchors.

### Exact deployment contract and commands

- Interpreter: reuse the isolated `.r11-envs/deim/Scripts/python.exe` after import checks. Frozen runtime versions are in JSON; `safetensors`, faster-coco-eval, PyYAML, Pillow, NumPy, scipy and tensorboard must import. No custom CUDA compilation. Main agent owns any missing dependency deployment.
- Source ZIP: `runs/ops/r15-research/deimv2/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035.zip`; extract beside it, preserving the archive's `DEIMv2-<commit>/` root. URL/hash are in §1 and JSON. Adapter requires both ZIP and byte-identical extracted tree.
- Pretrained file: `weights/pretrained/deimv2/deimv2_dinov3_l_coco.safetensors`; URL/hash/size are in §2 and JSON. No further backbone assets.
- Data: existing verified `runs/data/mmd-r11-coco/{manifest.json,train.json,val.json}`, referencing local Train2000 visible images. Transfer source files `r15_deimv2.py`, JSON, and existing imported R11/R12/project helpers.
- Runs: `runs/rgbdt/<name>/`; CPU preparation report: `runs/ops/r15-deimv2-preflight/<name>/preflight.json`.
- Queue task ID should match JSON **`deimv2-large-1400`** so delivery's log filter includes this task. Main launcher source snapshots should include `r11_deim_runtime.py`, `r12_deim_transforms.py` and `r7_rtdetr.py`, alongside existing helpers. `prepare` and `native_score` accept omission of `--name` to match `run_mmd_r15_windows.ps1`; native scoring obtains run identity from the candidate report. Smoke writes `inspection.json` before its deliberate exit75, exposing `completed_epochs`, `optimizer_steps_max`, `ema_updates`, `peak_reserved_mib`, `device_total_mib`, and `epoch_seconds` at top level.

Commands below describe work for the main launcher; they were not executed here. Redirect each workload's stdout/stderr separately as required by project guidance.

```powershell
$py = '.r11-envs/deim/Scripts/python.exe'
$cfg = 'mmd_r15_deimv2.json'
$name = 'mmd-r15-deimv2-l-1024-1400-100'
& $py r15_deimv2.py prepare --config $cfg --name $name
& $py r15_deimv2.py memory_probe --config $cfg --name $name --output runs/ops/r15-deimv2-memory
& $py r15_deimv2.py fit --config $cfg --name $name --interrupt-after-epoch 1
# Expected75 only after a complete1400-image epoch plus600-image native validation/checkpoint.
& $py r15_deimv2.py fit --config $cfg --name $name --resume --interrupt-after-epoch 2
& $py r15_deimv2.py inspect --config $cfg --name $name
& $py r15_deimv2.py collect --config $cfg --name $name --weights final --preview --output runs/val/r15-deimv2-preview
# After all admission checks, continue the same100-epoch schedule, no truncated smoke schedule.
& $py r15_deimv2.py fit --config $cfg --name $name --resume --stop-file runs/ops/r15.stop
& $py r15_deimv2.py collect --config $cfg --name $name --weights final --output runs/val/r15-deimv2-final
& $py r15_deimv2.py collect --config $cfg --name $name --weights best --output runs/val/r15-deimv2-best
```

`collect` writes `mmd-r15-candidates-v1`, native-post evidence and a `native_score_artifact: native-score.json` reference. The launcher runs the separate `native_score --output ...` once; collection no longer evaluates automatically. Full export requires100 completed epochs; preview requires resumed epoch2. The evaluator reports native full-post and clipped serialized-candidate scores separately, and full native export must reproduce that checkpoint's saved validation AP within1e-6. Candidate clipping may legitimately alter AP; the delta is recorded rather than hidden. Best candidate reports retain the selection-bias flag.

`memory_probe` is a disposable separate-process job outside `runs/rgbdt`, with fresh model/optimizer/scaler/EMA for each epoch-index4/50/92 phase. Initial Windows32-image probe did not obtain two applied optimizer steps because of initial AMP scaling skips (peak reserved4944MiB, no OOM). The bounded retry samples128 highest original non-crowd annotation-count images through real transforms/workers:64 batches for b2/a8,128 for b1/a16, eight optimizer boundaries, requiring at least two actual Adam updates and recording scaler/skips. It records shapes/target counts/denoising-query counts, optimizer/EMA advancement and allocated/reserved/free memory, then runs one real FP32 EMA validation batch. Actual Mosaic/MixUp/CopyBlend coverage is recorded; missing required coverage rejects admission rather than claiming success. `memory-probe.json` is persisted on success or failure. This is a bounded stochastic stress check, not a guarantee against every later augmentation-driven OOM. No formal checkpoint or RNG is loaded/modified; no automatic model/resolution downgrade.

Main-agent Windows evidence now confirms existing environment imports and numerical pretrained transfer:796 matched tensors,13 deliberate omissions,32,459,482 parameters, whole-weight SHA verified. The added mask checks require all12 DINOv3 qkv masks to remain FP32/finite and compare restored model/EMA masks exactly to their respective checkpoint states. Collection and probe enforce loader `orig_size=[width,height]` before official postprocessing.

Local checks passed: Python AST/import/CLI contract; deployed source/archive byte equality; actual official FlatCosine boundaries at0/3/50/92/100 and serialized schedule resume/rejection of a changed recipe; exact R11 epoch patch compilation; actual HF header transfer allowlist (796 matched tensors,13 deliberate omissions), alias restoration and rejection of a missing backbone tensor using shape-only stand-ins; inspection launcher fields and24-image preview selection. No local numerical/GPU execution was performed. The local research interpreter has no torch/torchvision/safetensors/PyYAML installation; none was installed. The final effective16/probe revision receives static checks before handoff.

After admission, the user has authorized training. Launch parameters must stay frozen; SSH workload stdout/stderr go directly to separate log files, detached launch returns status/log paths promptly, and final exit code is persisted. Estimates from the admitted run do not create a36-hour kill rule.
