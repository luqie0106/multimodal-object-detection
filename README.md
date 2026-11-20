# Multimodal YOLO11

This project performs object detection using RGB, infrared, and depth images. Data, model, and output paths are relative to the project root.

## Environment Setup

Choose the default CPU installation or the optional NVIDIA GPU installation. The examples pin PyTorch 2.8.0 and torchvision 0.23.0, which support Python 3.9.

### Create a Virtual Environment

Run the following commands in Windows PowerShell:

```powershell
cd D:\FLProjects\MMD_baseline
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

The execution policy change applies only to the current PowerShell session. If `.venv` already exists and is active, skip creating it again.

### Default: CPU Installation

No NVIDIA GPU is required. Install PyTorch explicitly from the CPU package index:

```powershell
python -m pip install torch==2.8.0+cpu torchvision==0.23.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
```

Set the shared device in `multimodal_config.py` for training, validation, and testing:

```python
DEVICE = "cpu"
```

CPU training is slow. For an initial check, use `epochs=1`, `batch=1`, `imgsz=640`, and `workers=0`.

### Optional: NVIDIA GPU Installation

A supported NVIDIA GPU and compatible driver are required. Check the GPU model and the CUDA version supported by the driver:

```powershell
nvidia-smi
```

The following example uses CUDA 12.6. The `CUDA Version` reported by `nvidia-smi` indicates the highest CUDA version supported by the driver and should be 12.6 or later for this example. The GPU model must also be supported by this PyTorch/CUDA combination.

```powershell
python -m pip install torch==2.8.0+cu126 torchvision==0.23.0+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e .
```

If the CPU versions above are already installed, the GPU installation command replaces them. Recreating the virtual environment is unnecessary. A separate CUDA Toolkit installation is usually unnecessary.

For other GPUs or drivers, consult the [PyTorch installation guide](https://pytorch.org/get-started/locally/) and [previous version instructions](https://pytorch.org/get-started/previous-versions/). Choose compatible PyTorch, torchvision, Python, and CUDA versions together; changing only the CUDA index suffix may select an unsupported combination.

After installation, you can check the installed version and GPU availability:

```powershell
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

The GPU example should report `2.8.0+cu126`, `12.6`, and `True`. The CPU example should report `2.8.0+cpu`, `None`, and `False`.

Once the GPU is available, set `DEVICE = "0"` in `multimodal_config.py` for the first GPU. This is the current default; CPU installations must change it to `"cpu"`.

`pip install -e .` installs this project and its remaining dependencies so training uses the local modified `ultralytics` source. It does not automatically select CUDA-enabled PyTorch based on your GPU, so install the desired PyTorch version first.

### Phase-recorded Windows GPU environment (2026-11-20)

The project phase record reports this short-run environment on an ASUS Tianxuan 6 Windows laptop:

- GPU: NVIDIA GeForce RTX 5050 Laptop GPU, 8124 MiB reported memory.
- PowerShell 7.6.10 and Conda environment `fusion`.
- Python 3.10.20, PyTorch `2.12.0.dev20260408+cu128`, and local Ultralytics `8.4.21`.
- CUDA was reported available. The record does not give a separate driver or CUDA Toolkit version.
- The tracked source declares Ultralytics `8.4.21`, matching the version listed in the phase record.

These are the versions reported for the Windows smoke tests. The PyTorch 2.8.0 / torchvision 0.23.0 commands above are installation examples, not the environment used for those tests. The raw Windows console logs are not present in this Mac checkout, so the measurements below are transcribed from the phase record and have not been independently rerun here.

## Data Layout

```text
data/
|-- Train2000/
|   |-- visible/
|   |-- infrared/
|   |-- depth/
|   `-- labels/
`-- Test1000/
    |-- visible/
    |-- infrared/
    `-- depth/
```

Images from all three modalities must have identical filenames, including extensions. Labels must share the same filename stem and use the `.txt` extension. Training and testing index files in `visible`; the loader replaces `visible` with `infrared` and `depth` to locate matching images.

Depth images are loaded as one channel and converted to `uint8` when required. Visible, infrared, and depth contribute 3, 3, and 1 channels respectively, producing a seven-channel input.

## Dataset Configuration

The configuration file is `ultralytics/cfg/datasets/multimodal.yaml`:

```yaml
path: .
train: data/Train2000/visible/
val: data/Test1000/visible/
test:
channels: 7
```

Run scripts from the project root. Place `Train2000` and `Test1000` directly under the project's `data` directory.

The Windows phase record instead reports data under `datasets/Train2000/` and `datasets/Test1000/`, with a Windows-specific absolute YAML root. That YAML is not the one in this checkout: the tracked `multimodal.yaml` still uses `data/Train2000/visible/`, `data/Test1000/visible/`, and an empty `test` entry. The Windows record says its `train` and `val` initially point to the training images and its `test` points to `Test1000`; `train_yolo_3modal.py` then writes separate train/validation lists from the training source. Confirm the Windows and Mac copies are synchronized before relying on either layout.

The Windows record reports 2,000 aligned training triplets with labels and 1,000 test triplets without labels. It also reports that the 1,400 training label paths existed, the 600-image validation scan found 4,027 objects and no corrupt validation images, and one duplicate annotation was removed by Ultralytics. These counts are from that record; the datasets are not present in this checkout for a local recheck. The record sampled depth PNGs as `uint8`, values 0-255, with 234 distinct values. This does not establish the encoding of every depth image.

There is a Windows path-fix discrepancy to resolve before training. The phase record says the Windows copy changed `img2label_paths()` to this `pathlib.Path` mapping:

```python
return [str(Path(x).parent.parent / "labels" / (Path(x).stem + ".txt")) for x in img_paths]
```

This checkout still uses `os.sep`-based string replacement in `ultralytics/data/utils.py`. Because the split lists are written with forward slashes, the recorded Windows fix is not present here. Do not treat that fix as synchronized or change the documented data root to `datasets/` until the Windows and Mac copies have been reconciled.

The Windows record says the test set has no labels, while `dataset_tools/check_overlap.py` and several other `dataset_tools` scripts refer to `Test1000/labels`. Those path references do not establish that test labels exist or may be used. Do not use these helpers on the official test set unless its contents and permitted use are confirmed.

## Training

The three-modal training entry point is `train_yolo_3modal.py`:

```bash
python train_yolo_3modal.py
```

Before training, the script reads only the labeled `train` source and creates a deterministic 70/30 training-validation split. It writes path lists and a derived YAML file under `ultralytics/cfg/datasets/splits/`; it does not generate, copy, or move images. The configured `val` source remains available as the unlabeled test source.

The current settings use 50 epochs, an image size of 1024, a batch size of 16, and one data-loading worker. Plot generation is disabled, so training batch previews, label plots, PR/F1 curves, and confusion matrices are not written. Results are saved to:

```text
runs/rgbdt/rgbdt-50epoch/
```

The best weights are saved to:

```text
runs/rgbdt/rgbdt-50epoch/weights/best.pt
```

These paths are shown relative to the repository root. In `multimodal_config.py`, `TRAIN_PROJECT` is constructed from the absolute `ROOT` path. The phase record says the actual Windows output path still needs confirmation; check the created run directory before formal training.

The model configuration is `ultralytics/cfg/models/multimodal/rgbdt-fusion-yolo11.yaml`. Its first layer, `ThreeModalFusion`, extracts features from each modality and combines them using channel and spatial attention.

The Windows phase record reports 2,592,460 parameters and a successful CUDA forward/backward pass with input shaped `(N, 7, 1024, 1024)`. The tracked YAML confirms `ch: 7`, `nc: 12`, and `ThreeModalFusion`; the parameter count and runtime pass are from the phase record, not a model build performed in this checkout.

`multimodal_config.py` defines the shared device, experiment name, checkpoint path, and absolute output paths. Training refuses an existing experiment directory to prevent overwriting results or silently selecting a numbered directory. Change `RUN_NAME` for a new experiment; testing will then use that experiment's checkpoint automatically. The repository provides only the three-modal training and testing entry points.

The corrected spatial attention layer outputs three modality weights. Checkpoints created with the previous implementation are incompatible with the corrected layer; retrain the model before validation or testing.

### Windows smoke-test results recorded on 2026-11-20

The following figures are reported in the phase record for one-epoch, fraction-limited smoke runs. All used `imgsz=1024`, `workers=0`, and `pretrained=False`; FP32 runs used `amp=False` and AMP runs used `amp=True`.

| Precision | Batch | Train images | Iterations | GPU memory | Train time | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 2 | 8 | 4 | 2.10 GB | 19.6 s | 0.41 images/s |
| FP32 | 4 | 28 | 7 | 4.32 GB | 22.9 s | 1.22 images/s |
| FP32 | 6 | 42 | 7 | 6.43 GB | 24.3 s | 1.73 images/s |
| AMP | 4 | 28 | 7 | 2.24 GB | 23.0 s | 1.22 images/s |
| AMP | 8 | 56 | 7 | 4.40 GB | 22.2 s | 2.52 images/s |

The phase record describes FP32 batch 6 as having little memory headroom and AMP batch 8 as retaining some headroom; neither short run establishes long-run stability.

The phase record says each smoke run completed data loading, loss/backward, validation, checkpoint saving, and reload validation, with no NaN or training anomaly observed in those short runs. It reports validation on 600 images and about 4,027 objects taking roughly 70-80 seconds. It also reports `mAP50 ≈ 2.9e-05` and `mAP50-95 ≈ 8.95e-06` for the AMP batch-8 run. These one-epoch, small-fraction results only show that the recorded training path completed; they are not model-quality measurements. Throughput is preliminary because sample counts and startup/validation overhead differ between runs. The tracked trainer confirms that `val=False` still validates the final epoch and then runs `final_eval()` on `best.pt` (`ultralytics/engine/trainer.py`); the phase record says its smoke setup did both, so reported wall time should not be treated as training-only time.

The phase record also reports an AMP forward/backward check using synthetic input shaped `(2, 7, 1024, 1024)`, with manually computed loss, `AMP backward PASS`, loss `90.1165771484375`, and peak memory `0.93 GiB`. That peak is for the synthetic check, not a full training run. At batch 4, the reported FP32-to-AMP memory change was 4.32 GB to 2.24 GB (about 48.1% lower); smoke-run throughput was approximately unchanged at that batch size.

### AMP check and configuration status

The local `check_amp()` implementation uses `YOLO("yolo26n.pt")` and `ultralytics/assets/bus.jpg` for its generic comparison. The Windows phase record says the local assets directory was empty and the initial AMP self-check failed. It then reports that the custom seven-channel model passed its synthetic FP16 forward/backward check and that real short-run training with `amp=True` succeeded after this process-local bypass:

```python
from ultralytics.engine import trainer
trainer.check_amp = lambda model: True
```

That bypass lasts only for the current Python process and is not part of the tracked training script. It skips the generic check; it is not evidence of 50-epoch numerical stability. A reproducible AMP-check decision remains a preflight item.

The tracked `train_yolo_3modal.py` still sets `batch=16`, `workers=1`, `amp=True`, `epochs=50`, `imgsz=1024`, `close_mosaic=10`, and `pretrained=False`. The smoke-test overrides do not change these defaults. AMP batch 8 / workers 0 is a phase-recorded candidate, not a validated long-run setting. AMP batch 12 and 16, FP32 batch 16, and worker-count comparisons have not been reported as tested.

The training script does not pass a `fraction` override, and the tracked default is `fraction: 1.0`; the phase record says `fraction` was used only for smoke tests. Confirm the final training command uses the full training split.

### Known issues and formal-training checklist

- The Windows `pathlib.Path` label-mapping change and `datasets/` YAML described in the phase record are not present in this Mac checkout. Reconcile the source revisions and paths before launching from Windows.
- Verify the resolved run output directory and that checkpoints/logs are being written there.
- Choose a formal batch only after a longer run; batch 8 with AMP and workers 0 is the current candidate from the phase record, while the tracked script remains at batch 16 and workers 1.
- Decide how to handle the generic AMP self-check reproducibly. The process-local monkey patch in the record is not committed and cannot be assumed to carry over to a new launch.
- Confirm the Windows machine stays awake and does not restart during a long run. The phase record says automatic sleep was disabled while plugged in and the display timeout was set to five minutes; it does not establish that a prior screen-off event caused an interruption. It attributes a Kernel-Power 41 event to a manual forced restart.
- For performance tuning, the phase record leaves AMP batch 12, workers 1/2 comparisons, and longer stable-throughput measurement open. Validation and data-loading time must be included in duration estimates.
- During formal training, retain the actual configuration and logs and monitor `box_loss`, `cls_loss`, `dfl_loss`, validation mAP, GPU memory, NaN/Inf, CUDA OOM, and checkpoint persistence.

No 50-epoch formal training has been reported as started or completed as of the phase record date.

## Testing

The test entry point is `test_yolo.py`:

```bash
python test_yolo.py
```

The script reads `data/Test1000/visible/`, pairs the infrared and depth images, saves predictions in YOLO format with confidence scores, and archives the prediction label directory under:

```text
runs/detect/test/rgbdt-test1000/
```

Testing uses the dataset configuration's `test` path, falling back to `val` when `test` is empty. Configure the device and output name in `multimodal_config.py`. Repeated predictions use automatically numbered output directories, and label archives are created in the actual prediction directory. Predictions are streamed to avoid retaining all seven-channel test images in memory. The unlabeled test set is supported, and visualization images are not saved.

## Data Checks

`dataset_tools/check_overlap.py` checks whether files in the `visible`, `infrared`, `depth`, and `labels` directories under `data/Test1000/` correspond to each other.

Other `dataset_tools` scripts also use paths under the project's `data` directory. Scripts that move, delete, or swap files modify the data directly; back up the data before using them.

## Notes

- Training and testing require RGB, infrared, and depth images.
- All three modalities must be spatially aligned and use matching filename stems.
- The dataset and prediction loaders select seven-channel processing when the dataset or model declares seven input channels.
- Training and prediction share the same modality reader. Depth inputs must be single-channel images, and all three images must have identical spatial dimensions.
- Geometric augmentation applies the same transform to each three-channel modality to preserve alignment and avoid OpenCV channel limits.
- Prediction accepts visible image files, directories (including subdirectories), image list files, or lists of paths. Read failures raise errors rather than silently omitting samples.
- Prediction filenames must have unique stems across the selected inputs because exported labels share one directory. Duplicate stems are rejected to prevent overwriting predictions.
- Existing disk caches are checked for seven-channel `uint8` data. Invalid caches are regenerated; delete caches manually after changing source images, since same-format caches are not checked for source freshness.
- Run scripts from the project root on both Windows and Linux to resolve relative paths correctly.
