# Authorized exact pair, cold deployment

Owner authorization `Sentinel_e7a7762dcd6c8191807674b0af9cf0a5` covers the original two
1,400-update arms, no revision to classes/crops, no Test1000 or production.
Whole scope hard GPU 2,160 s, aggregate CPU 3,300 core-s, active wall 3,600 s,
host 9 GiB, CUDA reserved 6 GiB, new disk 5 GiB, zero swap. Used CPU
and active wall from preparation and any authorized recovery count. Shared
resource admission and native FIFO remain external, not replaced here.

- Both arms train first to protect the pair if inference breaks. Native d8752b75
  trainer, true same 12-class archived Final50 EMA initialization and
  disjoint H600 image ID set, no H600 reading in fit. LR clock 0..1399.
  latest.pth receives one atomic rename only after independent CUDA-hidden torch
  checkpoint reader passes. Epoch endpoints use durable hardlinks. At an
  explicitly approved native retry, restore the last complete epoch only
  (raw/EMA/AdamW, exact next LR, RNG, shared loader/sampler generator); don't
  redo a completed arm or claim within-epoch state. Separate process per phase.
- From each E2's exact EMA, keep original BF16 inference, FP32 postprocess,
  normalized raw Top300 and native NMS70 Top100/.001 floor. Use official
  images-only H600 metadata, not H600 labels on GPU. Native export seals
  30-image exact chunks. Scoring follows actual FIFO terminal, device release,
  and original one-core replay admission. Original reference exact per-image
  rows retain C3 and transfer head (38.5/42.5). Each arm two x2 append scopes;
  target3 filters untouched raw native sign/bicycle/light rows before existing
  mature ingress. No new SAM or production. H145 is fixed: 608 Train scenes,
  all H600 names mapped, exactly 145 held images in unseen scenes, not a gate.
- predeploy.py parent and shape use existing CUDA-hidden fusion Python on TX
  for actual weight/strict-model and two real data items; zero training steps.
  seal_deploy.py <fixed-git-sha> creates ready.json and fifo-spec.json. Author
  does not enqueue. Independent reviewer seals independent-review.json with
  outcome INDEPENDENT_PASS_ECDET_PAIRED_NATIVE_PRECHECK, source, ready_sha256,
  fifo_spec_sha256. Sole native operator verifies latest requested priority
  before release. An absent independent pass blocks execution.
- GPU and CPU failures leave separate terminal receipts. Score failure never
  requires new detector forward. Recover only after verifying release and
  a known scoped reason, recording prior receipt SHA and debiting actual costs,
  never automatic. No retries for numerical/data/asset or exhausted budget.
  Native resume_argv verifies gpu-recovery-approved.json. An explicitly
  confirmed CPU score-resume checks score-recovery-approved.json and unchanged
  sealed banks. No shared worker or queue mutations in this run's code.
- Do not upload data, weights, raw banks or logs. Preparation, actual training,
  scoring and production are distinct. Output actual updates, numeric/clock
  support, both native and actual pool metrics, costs, exit code and verdict.
