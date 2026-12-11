# RF Medium low-encoder-LR Final100 — 2026-12-11

Authorized experiment `rf-medium-lowenc-final100-20261211a`, TX Linux only.
The existing `mmd-training-queue.service` owns GPU scheduling and failure handling.
Append only this parent after `ecdet-x-long150-20261211a` finishes **all** its
training, Final export/scoring, fixed-pool evaluation and recording stages.
Do not restart the queue or the active ECDet process. C4 Final120 belongs to the teammate.

## Frozen training contract

`recipe.json` derives from R17's conservative recipe: official COCO Medium
initialization `749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8`,
Train1400/H600, 1024, b2/a8, activation checkpointing, FP16 AMP, native AdamW/EMA.
Head LR 1e-4, encoder LR 5e-5, WD 1e-4, native layer/component decay,
2 warmup epochs and 100-epoch cosine to .1. Native CPU torchvision/PIL
augmentation, aspect ratio, masks and original-size postprocessing are inherited.
Lightning alone normalizes accumulated loss. Padding 1400 to 1408 is native sampling:
704 microbatches and 88 scheduler/update boundaries per epoch, 8800 in total.

Two deliberate changes relative to R12: encoder LR 1.5e-4 → 5e-5 and EMA skip
semantics. Hardware/dependency differences are recorded. This is not a strict
single-variable causal comparison and has no newly trained control arm.

## Environment and CPU preparation

Independent venv `/home/luqie/projects/mmd/.r45-envs/rfdetr-lowenc`, made with
the existing fusion Python 3.10 and `--system-site-packages`. It reuses the
base's Torch 2.7.1+cu128 / torchvision .22.1+cu128 read-only; all RF packages
are installed locally in this venv. ECDet's `.r45-envs/ltdetr` is untouched.
RF-DETR[train] 1.12.1, pytorch-lightning 2.6.6, numpy 2.2.6,
transformers 5.20.2, torchmetrics 1.8.2, faster-coco-eval 1.8.1.
`pip check` passed. All 11 R12 pinned RF source hashes match
`f29e2a8bbb7cdcb8920bf74a335062f88a35046d`.

Remote evidence root: `runs/research/rf_medium_lowenc_20261211/`.

- `cpu_admission.json`: official initialization loaded into actual detector;
  32,861,992 unchanged pretrained elements verified, changed class-head shape
  intentionally excluded; 12+reserved class slots, frozen annotation hashes
  and identity coverage; native validation shape 1×3×768×1344. No CUDA initialization
  or detector forward. Existing migrated Linux assets reused.
- `cpu_trainer_config.json`: actual native Trainer/Optimizer/Scheduler construction
  yields 8800 estimated boundaries; native group `initial_lr` values recorded,
  range 1.0775213952204808e-6–1e-4. CPU construction uses 32-true solely to
  inspect configuration; queued detector training uses approved FP16.
- `cpu_hook_check.json`: CPU native AdamW/GradScaler/EMA hook gives success/EMA
  1→1→2 for success→overflow→success, with Adam state step 1→1→2 and scaler
  16→8 on skip. This is a hook check, not GPU detector admission.
- `fixed_pool/cpu_prepared.json`: frozen assets and evaluation heads loaded,
  H600 600/4028 GT and 145 unshared-scene images; one real image through each
  fixed chain. No model inference or head fitting.

The first CPU attempt found Windows backslashes in migrated annotation-manifest
keys. Reader normalization fixes that path representation; data are unchanged.
Failed logs are retained as `cpu.stderr.log`; successful run is `cpu02.*`.

## EMA correction and recovery

`SuccessfulEMA` subclasses the native EMA callback and keeps its averaging
formula, precision, buffers, validation swapping and full checkpoint state.
The native FP16 optimizer is non-fused AdamW. Its public
`register_step_post_hook` executes only when GradScaler actually calls AdamW.
The hook increments successful updates. The native EMA update method then uses
that successful-update count instead of Lightning's boundary count.
The original scheduler remains boundary-based, including overflow boundaries.
No Lightning loop or installed RF/Lightning source is patched.

`rf_counts` records boundaries, successful AdamW updates, AMP skips and EMA updates;
successful count and EMA guard/history are callback checkpoint state. Lightning
continues to own live model, optimizer, scaler, scheduler and loop restoration.
Only this experiment's recipe and fixed formal Last path can resume. Recovery
is at saved epoch boundaries, not arbitrary mid-epoch recovery.

After the queue acquires the existing GPU lock, admission uses the **same** native
FP16 detector/b2/a8 entrypoint, obtains a real successful update, injects one
gradient overflow before unscale, verifies AdamW/EMA remain unchanged, and obtains
another success. A bounded 256-microbatch cap protects a broken admission.
It saves a full checkpoint, restores and verifies model/AdamW/scaler/scheduler/EMA
and counters, completes another successful update, then exports/scores four H600
images through the native EMA path. Admission artifacts are independent of the
fresh official-COCO formal initialization. GPU admission is pending at enqueue.
Any engineering failure stops the existing queue; it is not a scientific negative.

## Endpoints and closeout

Native H600 validation remains every 10 epochs. `last.ckpt` is recoverable every
epoch; archives `checkpoint_24/49/74/99.ckpt` correspond to epochs 25/50/75/100.
`curve.jsonl`, native CSV and `progress.json` retain losses, actual LR, boundary/
successful/skip/EMA counts and native metrics. Best is diagnostic, `run_test=false`;
it is never loaded into the continuous Final training trajectory.

Serial task stages: admission → fresh/resumed train → Final100 native EMA export
and unified score → predeclared epoch50 native EMA export and unified score →
fixed-pool evaluation → recording. Only these two endpoints receive full inference.
COCO AP/AP50/AP75/small/medium/large and unified mAP/AP75/AP90/AP95 are distinct.

Historical R12 native COCO AP: e50 **53.6363%**, e100 **52.0787%**.
Unified competition AP is approximately **53.49%**, **51.95%**, respectively.
Historical Best is verified to be epoch50 and disclosed as H600-selected;
the new epoch50 was specified before training. Existing historical caches are reused.

Final100 replaces `RF-native-Final` at its existing weight4 in P2/P13+ECDet2 and
their current fixed hflip chains. RF has one WBF occurrence; the actual supplement
pools use DEIMv2 C4/Best and witness features use D-FINE R6/DEIMv2 R7, so there
is no second RF supplement slot to miss. All existing native supplements, heads,
other parents, view weights, thresholds and fusion rules remain frozen. This does
not add a new parent budget or choose between the two new checkpoints for fusion.

`fixed_pool/single.json` and `complete.json` contain same-protocol R12 comparisons,
50→100 tail changes, fixed-pool marginal contribution, 600-draw paired scene
intervals and unshared-scene results. H600 has been repeatedly used and its scene
proxy is not independent external generalization. Matching historical e50 means
recovering tail quality; it does not by itself establish a breakthrough or online gain.
No threshold/weight search, Best rescue, early stop on normal fluctuations,
automatic extension, Test1000 access, submission generation or upload is authorized.

## Operations

The task JSON is generated by `make_task.py`, then added using the existing
`runs/ops/training-queue/queue.py add <task.json>` command. The queue holds the
existing shared GPU lock across all stages and pauses on failure.

```sh
ssh tx 'systemctl --user status mmd-training-queue.service --no-pager'
ssh tx 'python3 /home/luqie/projects/mmd/runs/ops/training-queue/queue.py status'
ssh tx 'cat /home/luqie/projects/mmd/runs/research/rf_medium_lowenc_20261211/formal100/progress.json'
```

Planning estimate: 10–13 hours after GPU ownership for training and closeout;
actual Linux throughput determines runtime. No continuous agent polling after enqueue.
