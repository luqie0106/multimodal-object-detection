# Co-DINO Swin-L #145: last-complete-epoch recovery audit

**Scope is CPU/read-only.** The running #145 plan, processes, queue, source
and artifacts were not changed. The already queued six-epoch/4,200-update
dose, exact 1024-area contract, model/cubin and fixed final H600 export/score
remain untouched. This branch does not authorize a restart.

## Active identity, actual availability and write boundary

Read back the actual deployed `code/formal.py` SHA-256
`b766617485894711982d6b8e7f04547dc57c15e6c6fefb8b2ae8a8077cd59eeb`,
plan SHA `beb6043f8d6a461ce2b3aac299feb30aa6dd99eb8e167cc82da43c30ea6d566e`,
and release SHA `4533506364e84366590024327cbaea3c8a8531aa249331b3348646ecd98a8030`.
The real job was running at epoch 1, step 151 at 14:31:51 Beijing time.
There was no epoch-checkpoint file (or in-progress checkpoint temporary) at
that observation; the earliest is step 700 around 14:56 at measured speed.

Each complete 700-update epoch reaches the immutable-Swin check and
`opt.zero_grad(set_to_none=True)`, then writes `train/last_complete_epoch.ckpt`
with `kind=epoch_training_state`, as a **rolling single artifact**. The
writer creates `.ckpt.tmp` exclusively, writes with PyTorch, flushes and
fsyncs the file, then `os.replace` publishes it and fsyncs the directory.
The prior file is usable until replaced; temporary bytes and progress
counters are not recoverable boundaries. At entry to a *later* recovery,
copy the finalized previous inode to a private independent location, use
a stable source/file descriptor and checksum equality, and never load the
live temporary name. Do not assume an old e1–e5 boundary can be recovered
once overwritten. At e6 the writer additionally emits `endpoint.ckpt`;
the smaller endpoint is an inference weight bundle, **not** resume state.

| State | What #145 will save / how it can be reconstructed |
|---|---|
| Entire weight/buffer state | All non-backbone parameters **and buffers** serialized; original Swin-L (parameter and buffer identities) reconstructed from the exact official 946,099,183-byte SHA `614254c94b57acbff6a4448f7aa5d6315f8483b115438796e2606ce7a62712fe`. Overlay hashes retain frozen definition and key aliases. Use the actual #142 `freeze.build` official loader (same initial changed-head list), then overwrite *every* verified non-backbone key with the epoch state, not with initially reinitialized values. No approximated/re-quantized backbone. |
| Optimizer | Full one-group fused AdamW state dict including positional parameter IDs, current LR, betas, weight decay, eps, FP32 `exp_avg`, `exp_avg_sq`, per-parameter step. Regenerate trainable parameter order with the **same** `freeze.opt_groups` source; it excludes Swin and yields the same 356 ordered tensors. Check cardinality and shape/dtype mapping with official source and unchanged plan before load. No EMA or GradScaler exist in this route. |
| LR state | No scheduler object. `learning_rate(plan, absolute_zero_based_update)` is a pure function (200-step warm-up then cosine; factory plan six epochs unchanged). At boundary e, `update=e*700`, saved LR is schedule(update−1), next is schedule(update), no second warm-up or overall replan. |
| Data | No partial-worker or sampler byte state. Train1400 SHA remains `c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694`. Same sorted canonical image identities; per epoch fixed `random.Random(46+epoch).shuffle`; worker gets ordered rows, no DataLoader shuffle, deterministic per-position flip. Two nonpersistent workers recreated only at complete epoch boundaries. New iterator created **after** restoring main RNG. |
| RNG | Python, Torch CPU, and single CUDA:0 are actual payload fields; one CUDA device only. NumPy global state **not serialized** by this deployed writer; no way to truthfully reconstruct its exact bytes retrospectively. New optional codec is staged only for future checkpoint writers. |

## NumPy question: state omission versus used randomness

Verified against the pinned real #145 overlay, not only README claims:

- `fit.annotation` sorts COCO IDs; `fit.raw_batch` uses NumPy only to
  construct and deterministically scale coordinate arrays. OpenCV does
  fixed linear resize. `feed.NativeRows` uses fixed index parity for the
  flip. No Albumentations, randomized image augmentation or model batch
  augment is selected (the resolved native `DetDataPreprocessor` has
  `batch_augments=None`). Each epoch's workers are freshly seeded from
  the restored main Torch RNG; no state from an abandoned worker is reused.
- Actual probe of the pinned model config identified **two**
  `RandomSampler` instances (256 RPN/512 RoI). Their constructor calls
  `ensure_rng(None)` and retains a reference to the **global NumPy**
  RandomState. This is important to distinguish from actually sampling:
  the only `self.rng` reference in that real class is initialization,
  while `random_choice` samples via **`torch.randperm`** for both Tensor
  and list/array cases. Conversion back to NumPy is not RNG consumption.
  ATSS's `PseudoSampler` does not sample.
- Co-DINO positive-coord samples use Torch `randperm`, and the real
  denoising noise uses Torch `rand_like`/`randint_like`. Dropout and
  checkpoint recomputation use Torch; the existing non-reentrant regions
  explicitly preserve RNG. Hungarian matching passes a calculated FP32
  cost matrix to SciPy's deterministic `linear_sum_assignment`, not
  random tie selection.

**Finding:** no meaningful NumPy draws identified in the relevant
pinned training call paths; the missing bytes are likely unused state
under this exact pipeline, not an identified source of training drift.
This is a targeted source/real-config audit, not instrumentation of every
dependency or validation of a resumed full run. Existing checkpoint formats
must continue reporting `numpy_rng=false`. Only with explicit acceptance
of this known-use review may future restore use those legacy states. In
any case CUDA atomics and scheduling preclude a bitwise-trajectory promise.

## Minimal separately authorized recovery

1. After a genuine stop/terminal receipt, select and snapshot **one
   finalized** `last_complete_epoch.ckpt`; bind its SHA, epoch/update,
   original `formal.py`/plan, labels SHA, full official weight SHA and
   trained overlay identities in a fresh private release. Verify the
   original same checkpoint hash or copy source/target equality with
   preserved provenance. `epoch_resume_prep.py --checkpoint … --checkpoint-sha256 …`
   validates the file with CUDA hidden and PyTorch `weights_only=True`
   on CPU from the same file descriptor as the hash check. It never
   writes/launches/enrolls or imports the GPU path. Do not run it on
   active training files now.
2. Full CPU materialization, if needed: in the exact overlay run
   `freeze.build(official_sha)` on CPU, which validates official
   identity and uses the pinned key aliases; call `merge_nonbackbone`
   and retain the already saved optimizer alongside the merged model.
   Verify frozen bytes against that just-loaded official state and keep
   the original artifact/CPU+CUDA RNG. Do not recompute moments. This
   reads about 0.946 GB of parent plus ~0.48 GB epoch state. A full portable
   model plus moments is roughly **1.26 GB**, unnecessary for a normal
   continuation; the split parent plus compact state is sufficient. A
   stable checkpoint copy alone is ~0.48 GB (non-backbone model roughly
   159 MB + AdamW roughly 317 MB plus serialization/RNG); budget at least
   1 GB additional temporary disk plus in-memory headroom, perform after
   active GPU work or elsewhere. Estimated CPU state restore peaks near
   current initialization plus moment bytes (~4–5.5 GiB); this was not
   benchmarked and fresh disk/host conditions govern. A file copy or
   digest is disk-throughput dependent, not a reason to keep an active
   task waiting.
3. Prepare a new persistent run under a **separate** authorization,
   consuming only the remaining originally approved GPU/CPU/wall limit
   after *all* actual consumed time from the old process. After original
   model build and original fused optimizer creation, before creating
   the next data iterator, invoke the staged `restore_cuda_epoch`.
   This restores all moments plus Python/Torch RNG and accepts NumPy
   legacy omission only with recorded review. Initialize
   `step=update_completed`; loop from `next_epoch` with the original
   absolute LR function, no new training dose, no artificial skipped
   update or altered dataset. Put output in a new folder, and preserve the
   stopped run's history. Recovery must check first true new update and
   logical order, but should not repeat #142 CUDA parity.
4. There is **no `--resume`** entry on current #145. The staged restore
   helper is not wired to a launcher or used in this run. A future resume
   launcher must additionally bind identity + accounting and prove the
   effective path. Do **not** run from a filename without identity or
   quietly select model-only initialization. A different schedule or
   any fine-tune from epoch6 instead of remaining epoch(s) is a
   separate experiment; if all 4,200 updates already exist there is
   no training to resume. If only final export/scoring fails, do not
   re-train. No H600/Test1000 was opened for this audit.

## Validation status

The CPU helper was checked on a small synthetic 356-tensor AdamW state
for boundary and digest verification, exact non-backbone merge, and
wrong-identity/restart guards. That does not run the real GPU restore,
have a finalized #145 checkpoint in hand, or establish full-life-cycle
exact continuation. Current #145 was not interrupted, copied or changed.
