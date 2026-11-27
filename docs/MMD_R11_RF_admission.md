# R11 RF-DETR conditional admission

Date: 2026-11-27. Specification only: no package, checkpoint, dataset conversion, or run was created.

## Decision

The measured competition reference remains **52.9%, v05**. The already planned `nextRTfull` run and recipe are unchanged. RF-DETR is a later bounded RGB experiment; it may follow D-FINE regardless of that experiment's result because its hypothesis is distinct. It does not replace or delay `nextRTfull`.

Hypothesis: a DINOv2-backed set predictor may add differently ranked boxes and unique high-IoU matches versus current YOLO and RT-DETR candidates. This is unverified; COCO AP, published latency, and model size do not predict MMD score or local GPU fit.

## Official model and isolated environment

- Pin official package [`rfdetr==1.12.1`](https://pypi.org/project/rfdetr/) (Python >=3.10); use official class `RFDETRSmall` and COCO checkpoint `rf-detr-small.pth`. Official Small and Medium detection models/package are Apache-2.0. Medium (`RFDETRMedium`, `rf-detr-medium.pth`) is larger than Small; consider only as an optional capacity upgrade when measured headroom exists, never as an OOM fallback. Do not run a size sweep.
- Current package metadata requires torch >=2.2.0 and torchvision >=0.17.0. The project's Windows torch 2.7.1+cu128 has an official paired torchvision 0.22.1+cu128 wheel. This is metadata/wheel compatibility, not a verified local runtime. RF-DETR training requires the `[train]` extra; do not install the optional FP8/CUDA extra.
- Small/Medium documented defaults are 512/576; current standard detection inputs require resolution divisible by `patch_size * num_windows` (32). Use **640** (valid multiple of 32) for the bounded trial. This is a proposed resolution, not a memory-fit claim. Default Small/Medium selection yields at most 300 detections per image.
- Use a new RF-specific Python venv, model cache (`RF_HOME`), and output directory. Do not modify the existing fusion environment, Ultralytics code, modality path, or baseline. No 8GB capacity or headroom is assumed; measure it on the actual device.

Primary sources: [official repo](https://github.com/roboflow/rf-detr), [pretrained models](https://rfdetr.roboflow.com/latest/learn/pretrained/), [install](https://rfdetr.roboflow.com/latest/getting-started/install/), [training API](https://rfdetr.roboflow.com/latest/learn/train/), [training parameters](https://rfdetr.roboflow.com/latest/learn/train/training-parameters/), [resume/checkpoints](https://rfdetr.roboflow.com/latest/learn/train/advanced/), [inference](https://rfdetr.roboflow.com/latest/learn/run/detection/), [FAQ](https://rfdetr.roboflow.com/latest/faq/), and [PyTorch 2.7.1 CUDA 12.8 wheels](https://pytorch.org/get-started/previous-versions/).

## Data and bounded protocol

Convert only the existing 1,400 fit-eligible RGB images to COCO detection JSON. Preserve original sizes and pixel `bbox=[x,y,w,h]`. Record and validate a mapping from the exact 12 project class names to contiguous labels 0–11 and from COCO category IDs to those labels. Carve a deterministic internal validation subset from the 1,400 images and record its IDs/seed. Exclude the 600 H600 images from fitting and checkpoint selection; use them only once after freezing the candidate, as diagnostics.

Register a **24-epoch schedule from the start** at 640, physical batch 1, `grad_accum_steps=16`, `amp_dtype="fp16"`. For a bounded smoke, plan an epoch-boundary stop after epoch 1, inspect, resume to epoch 2 with the same 24-epoch horizon, and stop again for review. If accepted, resume the same run to finish epoch 24. These stops require a verified Lightning callback/stop hook; no project callback exists yet, so its implementation and RF-DETR API compatibility are **pending**. Do not substitute a 2-epoch schedule and then change it to 24: that changes the learning-rate horizon. If the callback cannot be verified, keep the training run unstarted pending a revised spec. Use full `last.ckpt` only, same output directory and settings. Full `.ckpt` restores model, optimizer, scheduler, and epoch state; lightweight `.pth` checkpoints do not restore optimizer/scheduler. After the candidate checkpoint is frozen, audit its state dict: all floating-point model tensors must be FP32 before scoring/export; do not assume Lightning preserved FP32 under AMP. Record package version, resolved environment, weight hash, config, peak allocated/reserved VRAM, and epoch wall time. Stop if import/CUDA, class/head mapping, finite loss, resume continuity, FP32 tensor audit, or actual GPU headroom cannot be verified. Gradient accumulation gives nominal effective batch 16, not behavior equivalent to physical batch 16.

### Manual setup commands (not executed)

Only run after manually selecting this experiment, on Windows, in a fresh environment outside the active fusion environment:

```powershell
py -3.11 -m venv C:\Users\96451\venvs\mmd-rfdetr-1.12.1
C:\Users\96451\venvs\mmd-rfdetr-1.12.1\Scripts\python.exe -m pip install --upgrade pip
C:\Users\96451\venvs\mmd-rfdetr-1.12.1\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
C:\Users\96451\venvs\mmd-rfdetr-1.12.1\Scripts\python.exe -m pip install "rfdetr[train]==1.12.1"
C:\Users\96451\venvs\mmd-rfdetr-1.12.1\Scripts\python.exe -m pip check
```

Minimal API smoke/recipe (paths and class names must be supplied from the frozen dataset mapping):

```python
# Specification sketch only, NOT executable until the epoch-stop hook/API is
# implemented and verified. Without it, do not launch this 24-epoch call.
from rfdetr import RFDETRSmall

model = RFDETRSmall(resolution=640)  # official COCO weights
model.train(dataset_dir=DATASET, output_dir=OUT, class_names=CLASS_NAMES,
            epochs=24, batch_size=1,
            grad_accum_steps=16, resolution=640, amp_dtype="fp16",
            run_test=False)
# After inspecting epoch 1, resume to epoch 2 with the same stop hook pattern:
model.train(dataset_dir=DATASET, output_dir=OUT, class_names=CLASS_NAMES,
            epochs=24, batch_size=1,
            grad_accum_steps=16, resolution=640, amp_dtype="fp16",
            resume=f"{OUT}/last.ckpt", run_test=False)
# After review, resume from last.ckpt without an epoch stop to finish epoch 24.
```

The snippet follows the official API; successful dependency resolution, Windows CUDA operation, and checkpoint resume still require verification in the isolated environment.

## Candidate export and gate

Call `model.predict(rgb_image, threshold=0.0, include_source_image=False)`. The official high-level API returns Supervision detections (`xyxy`, `confidence`, `class_id`; fine-tuned names at `data["class_name"]`). Export each returned row, up to 300, as `{class_id, x_center, y_center, width, height, confidence}` with **normalized xywh in [0,1]**, matching the project's `Box.xywh`/candidate-cache contract. Convert pixel xyxy to pixel xywh, then divide centers and sizes by original width/height exactly once. Keep raw confidence, no adapter threshold or calibration. Add image ID/name, original dimensions, model/package/checkpoint/config hashes, and row count. Preserve these candidates for the existing shared Top-100/fusion evaluator.

Before bulk export, verify multiple non-square RGB images: finite, aligned output arrays; exact class-name order; normalized coordinates in range; and reversible pixel-xyxy → normalized-xywh → pixel-xyxy conversion. Score standalone first, then one predeclared fixed-slot blend under the frozen evaluator and same candidate budget. Inspect total AP, AP75/90/95, per-class/scene stability, and unique IoU≥0.90 matches. Promote only at >=+0.5 pp internal overall gain, without material AP90/AP95 regression or gains concentrated in one class/scene. H600 is diagnostic, not a competition-score forecast. Stop on OOM/unclear headroom, invalid mapping or resume, failed FP32 audit, NaN/Inf, no distinct coverage, or failed promotion gate. No VRAM, runtime, convergence, or MMD gain is predicted.
