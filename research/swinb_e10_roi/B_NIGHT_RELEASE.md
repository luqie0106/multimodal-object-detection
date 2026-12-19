# B: frozen Swin-B E10 paired RoI night transfer

Owner 21:50:43 CST `Sentinel_e21ebeb436d0819180e26975c8660b95`, behind H/L/W.
Logical task `swinb-e10-roi-two-arm-night-20261219a`. GPU maximum **4,800 seconds
including actual admission and one full H600 output**, independent CPU scorer
**1,800 core-seconds / 2,400 active seconds / 4 GiB RAM / 1 GiB / no swap**.
GPU outer: one CPU physical core, RAM 9 GiB, reserve 6.8 GiB, new disk 3 GiB,
no swap. The shared 405-minute owner cap is enforced by the existing native
night dispatcher, not by counting synthetic examples or sleeping time. No
daytime 22:00 cutoff is inherited: keep both boottime and generated wall lease
and the monotonic budget guard. M and E20 are not part of this experiment.

## Native GPU child

1. Actual executable to cold-check and use:
   `$HOME/miniconda3/envs/fusion/bin/python -Bu SOURCE/b_night_native.py abi`
   under explicit CUDA hidden, existing host reservation, clean PYTHONNOUSERSITE=1.
   This uses actual fusion, not the similarly named .r45 virtualenv, and
   verifies Torch 2.7.1+cu128, original vendored mmdet **2.25.3** and MMCV
   **1.5.0**, existing native layout/config/registration, without model,
   labels, device, or images.
2. Actual lease launches the same executable with `run PERMIT PERMIT_SHA`.
   Parent passes the original GPU lock FD/PID and authenticated FIFO run
   token, numerical MONOTONIC/BOOTTIME and lease wall hard deadlines. Do not
   pre-create standalone GPU output. Original exact parent SHA, REAL first
   32 H600 historical NO-LABEL identity gate before training, 2x700 paired
   updates from exact frozen E10, actual first 32 train microframes and
   optimizer/resource projection. Same existing native 1024-area RGB
   features, original RPN/Q32/ATSS menus and optimization, manual actual
   sole operator approval. No dependency on E20, auxiliary, W science result,
   later M, or frozen visual outcomes; immutable historical identity assets
   are required.
3. Per completed epoch, stream both heads and AdamW moments to an immutable
   inode and spawn a separate CUDA-hidden fusion reader for actual Torch CPU
   field/shape/step/LR/RNG/cursor checks. Only after its sealed readback does
   latest advance. An unverified or interrupted new write leaves the last
   committed epoch present and permits no automatic retry. Full original
   sampler order, seeded flips, independent RNG streams, exact scheduled LR
   clock and per-arm state are kept. A later **explicit** permit may restore
   from an independently sealed B E1/E2 in its separate run. An authenticated
   epoch request ends the current worker only after that epoch is sealed;
   fails closed for a late/cross-task/mismatched request. No next update
   after either valid requested epoch or the originally fixed E2.
4. Seal actual 600 images only once after training in the one GPU pass, with
   sealed per-image NPZ evidence and exact prior ordering before any H600
   label read. Preserve fit/epoch files if fitting succeeds but export stops.
   Parent verifies actual cgroup/driver/kernel lock and emits native terminal
   independent of the scorer. Following tasks do not wait for CPU AP.

## Permit/score boundaries

- B native permit retains the inherited exact `source_files` and existing
  independent review scope fields. Add `native_night_scope:
  B_FROZEN_E10_RU_NIGHT`, `b_night_real_prefix: true`,
  `b_train_total_updates_per_arm: 1400`, `b_night_source` binding the exact
  two new lifecycle sources, and `b_recipe_sha256` binding
  `B_NIGHT_RECIPE.json`. Independent review pins the same new hashes,
  `b_recipe_sha256` and `b_resume` (null for this approved fresh E10 start).
  Caller supplies absolute `b_hold_request` in the exact output's parent;
  do not create a request file by default.
- Existing approved GPU history authority is the exact known real
  `swinb-e10-frozen-visual-20261219a/historical-prefix.json` (historical
  inputs and official REF cards, not its freeze-score effects).
- CPU-score permit accepts only three explicitly named pure sources
  `pool_replay.py,score_backend.py,b_night_score_common.py`. Actual E05
  prodenv has no Torch and never imports it for B scoring. Requires real
  safely released GPU row, complete separately immutable 600-data seal,
  original exact two pool anchors and single-model Q32. Scope unchanged:
  Q32/R_RPN/R_Mix/U_Mix; pool L E6 and all old streams unchanged, B x2 only.
  No choice/param search. CPU phase must not compete with a native GPU lease.
- Recorder `test_b_night_checkpoint.py` performed actual CPU PyTorch
  two-epoch optimize/save/independent-read/restore and no-overwrite
  negative tests on minimal synthetic tensors. It does **not** prove real
  CUDA RNG, E10, model fit, doubled-RoI memory or throughput; those are
  explicit genuine admission conditions. No real training or H600 scoring
  has been conducted by this implementation audit.
