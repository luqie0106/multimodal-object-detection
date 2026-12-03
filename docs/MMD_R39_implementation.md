# R39 C4 implementation and evidence

**Ready for teammate scheduling review; GPU admission/training has not started.**
Prepared2026-12-03 on isolated `handoff/r39-c4`, based on main`343140f`.
Complete executable handoff: [MMD_R39_claude_handoff.md](MMD_R39_claude_handoff.md).
Teammate must first finish1280 **train+infer+score** and receive explicit C4
authorization. Actual current Linux environment remains unknown.

## Exact identity and implementation

- Official DEIM source `09d35d53d39ee3145a1e61e3a989b28b9468d1dd`, archive SHA
  `dd55f0a9f15cae0d72c0a65ac0a370ef652099b51fd52beba477c664c68223b5`.
- Config `configs/deim_dfine/object365/deim_hgnetv2_x_obj2coco_24e.yml`, SHA
  `7dea18db6ca0525ee0d4d0f450697c13cfc55f15694fa10666a7708126fc6643`.
- Official weight `deim_dfine_hgnetv2_x_obj2coco_24e.pth`,252,173,726bytes,
  SHA `f240a1128280eb6ce0fff911e8811a8dff669e18be25f5160db7b4263452277d`.
  Source https://drive.google.com/uc?id=1RMNrHh3bYN0FfT5ZlWhXtQxkG23xb2xj .
- Source archive URL and all pins are in `mmd_r39_c4.json`. Both assets already
  existed locally from R11/R28; **no source/weight/dataset download or dependency
  install occurred** in this task.

`r39_assets.py` verifies/extracts all123official files. `r39_c4.py` implements
portable source/weight/data/annotation/output/device inputs, native C4 transfer,
training, strict full-state resume, inspection, resumable H600 and explicit
Test1000 export, and export-only native COCO scoring. `r39_runtime.py` narrowly
reuses R11's verified accumulation source patch with the requested actual-step
EMA correction and explicit pre-microbatch LR clock. `r39_checks.py` contains
CPU and disposable real-GPU admission entry points. `r39_requirements.txt`
excludes torch wheels. No new model framework, Linux scheduler, or legacy file
edit is introduced. `r39_windows_cpu.*` is a bounded CPU acceptance helper only.

The branch includes parent portable scorer commits340d252/a3e7e6d/bf9e3e6/
b831739/249f893/f02e783 and final boundary fix7159c8c. It does not depend on R38 uncommitted files. Parent
verified actual frozenV16 assets and eight-image19stream/head replay; see
[shared evaluation](MMD_R38_R39_evaluation.md). No new Final100 endpoint exists,
so no new C4 H600 metric or end-to-end trained-candidate acceptance is claimed.

## Frozen MMD100 recipe and final review corrections

Train1400/H600, seed0, RGB1024, unit-range `[0,1]`, no ImageNet normalization,
complete100epochs, Final100 EMA. C4 is HGNetv2-B5 with frozen stem/BN,
encoder384/decoder256, six ReLU decoder layers, native MAL/FGL/DDF. Retain C4
AdamW betas .9/.999, decay .000125, reference batch32. Effective16 gives
globalLR .000125 and backboneLR1.25e-6. Preserve C4 lr_gamma1.

R11 MMD adaptation is explicit: warmup3epochs, flat50, noaug12; transform
phases4/50/88; fixed spatial size. **Physical b1 disables MixUp**, Mosaic
remains; batch>=2 retains MixUp.5 with distinct primary source images checked.
The final review changed EMA to official base-recipe **.9999/warmups1000**, using
unaltered official `ModelEMA`; C4's released fine-tuning warmups0 is deliberately
not used with newly randomized MMD heads. No DEIMv2-X schedule/crop recipe.

Accumulation contract:

- Each native microbatch loss is divided by the actual group length. b1/a16:
  87normal16image groups + final8image group = **88attempts/epoch**.
- Scheduler receives consumed microbatches>=1 **before** each forward. Stored
  index is zero-based. First b1/a16 boundary globalLR
  `1.8140589569160998e-9 = .000125*(16/4200)^2`; warmup0 is division-safe.
- Scale loss after normalization; unscale, clip, optimizer step and scaler
  update only at boundaries. EMA updates only when scaler did not decrease,
  indicating the optimizer actually stepped. Overflow does not advance EMA.
- Checkpoints preserve model/EMA/AdamW moments FP32, scaler, scheduler/LRs,
  actual optimizer/EMA counts and Python/NumPy/CPU/CUDA RNG. Mid-epoch failure
  replays from the last committed epoch; arbitrary batch/runtime/source swap
  on resume is rejected.
- This is **not equivalent to physical batch16**: native criterion GT/matching/
  DN normalization and HybridEncoder BN act per microbatch. Physical batch and
  accumulation are frozen before training and disclosed.
- H600 diagnostics run at fixed25/50/75/100 only. No AP-selected checkpoint,
  rollback, early stop or adaptive stage change. All100epochs are required.

## Actual CPU evidence

Local interpreter `/Users/hualaiwu/.conda/envs/fusion/bin/python`: Python3.10.20,
torch2.1.2, torchvision0.16.2. Two threads, no CUDA initialization.

1. **Exact real model transfer:**1441source tensors,1424matched;
   15class-head tensors reset,2derived spatial buffers rebuilt.62,481,820model
   parameters,62,456,378trainable. Frozen names match official stem plus decoder
   constants. No non-class omission or shape mismatch.
2. **Real H600 image002687**,1920×1080, actual official Resize/ConvertPILImage
   transforms → `[1,3,1024,1024]` → native model/postprocessor300rows, finite.
   Latest measured forward2.211seconds; not a GPU throughput estimate.
3. **Actual model/criterion FP32 tiny128** forward/backward/AdamW/EMA, atomic
   save, fresh model/optimizer/EMA/scaler/scheduler reconstruction and exact
   model/EMA/moment restore, then second update. Loss79.8665/79.8757;
   optimizer2/EMA2. Model/checkpoint test predates the final EMA-warmup override;
   the changed EMA formula is separately checked using the exact official EMA
   class, not by rerunning a large model unnecessarily.
4. **Exact patched epoch execution** on a scalar real torch model: both
   unscaled and disabled-GradScaler branches, tail normalization,1400/88clock,
   firstLR, warmup0, optimizer/EMA/scheduler restoration. Overflow control flow
   has an explicit one-skip scaler fixture:2attempts→1optimizer step→1EMA;
   this is not evidence of actual CUDA overflow behavior.
5. **Actual pinned collator:** b1produces one unchanged target with MixUp0;
   b2forced MixUp produces labels `[0,1]` and `[1,0]` from distinct source images;
   both effective16 and Mosaic retained. Exact official warmups1000 first EMA
   update checked numerically. Lightweight3export/batch contract tests pass.

Selective local module loading bypasses package `__init__` aggregators that
eagerly import unavailable tensorboard/faster-coco-eval/calflops. **No model,
criterion, transform, optimizer, EMA or distributed numerical function is
stubbed**, but that evidence is not a normal engine/COCO-loader acceptance.
Missing local dependencies are documented; none were installed. CPU loss
targets in the tiny optimization test are synthetic normalized targets;
the input image is genuine, and the full real loader is a separate check.

See `docs/evidence/r39/` for retained receipts and source-at-execution hashes where originally present. The epoch receipt has no historical source hashes; final delivery hashes do not backfill them.
Later narrowly scoped fixes carry final delivery hashes separately, so earlier
model evidence is not falsely relabeled as every final code byte being tested.

## Compatibility and historical teammate review

Read R30,R35,R36,R37,R28,R31/R32,R32-neartie; inspected teammate refs
`origin/route2-teammate`52ce139 and `origin/research/r31-codex-route2`58ebe9d,
including training/export and compatibility reports. Source2.1.2 is historical
Linux evidence, not a current server claim.

Local2.1.2 confirms `torch.cuda.amp.GradScaler`, CUDA-autocast API, native AdamW
state restore and explicit `torch._dynamo` import work. Turing FP16 only;
FP32 weights/moments, TF32 disabled, no BF16/compile assumption.
Archived teammate DINOv3 `block.py` SHA
`d8b1419414ead3f652dd35763005befb121e9cc374925876e81ded34d9f3f0fe` has a
`try/except AttributeError` only around `accumulated_cache_size_limit=1024`.
C4 has no DINOv3 module or this setting; no speculative guard was added.

## Remaining target-side acceptance

The exact current server dependency/GPU environment, dense+sparse+tail FP16
behavior, actual-success EMA accounting, VRAM, throughput/full-epoch budget,
two-process CUDA resume, non-square same-EMA validation/export preprocessing
parity and Final100 metrics remain target-side checks. Use the handoff's
commands. Keep the1280multimodal job and environment intact. No new GPU job,
Test1000 research, training launch or pretrained-weight selection was made.

## Closeout evidence reconciliation (2026-12-03)

Retained Windows loader evidence is committed as `windows_loader_cpu.json`: four actual COCO loader batches, torch2.7.1+cu128/torchvision0.22.1+cu128, one intra/inter-op thread, workers0, BelowNormal, no model/CUDA initialization. Paired attempt03 `windows03_monitor.json` confirms **exit0**, actual-child peakRSS **594.477MiB**, minimum availableRAM **6079.996MiB**, **8.063s**. The independent supervisor required4608MiB available before launch and enforced RSS<=2048MiB / available>=2048MiB. All three R39 task registrations were confirmed completed and unregistered; artifacts remain. This is Windows CPU evidence, not current teammate Linux acceptance. Attempt01 failed at Windows path separator verification and attempt02 at the absent new output directory, both before loader reads. The path/directory fixes and original failures are disclosed; no existing task/environment was changed.

Final MixUp/official EMA and epoch-contract checks passed, with final execution hashes in `final_checks.json`. Full model/lifecycle checks were reused. The final small changes make RNG capture safe even if CPU preparation has a visible CUDA build, and label engineering preview weights `Preview2-EMA` rather than Final100. `delivery_sources.json` retains source-at-closeout history; `final_checks.json` supplies the later two-file identity. No final source was relabeled as having run in older evidence. The four stochastic loader batches observed no Mosaic; this does not establish dense augmentation coverage. Current new-candidate GPU acceptance and Final100 scores remain pending.
