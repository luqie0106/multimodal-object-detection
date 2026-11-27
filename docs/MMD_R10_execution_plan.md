# R10 RT-DETR Full execution

R10 adds a separate full-data RT-DETR-L run on all 2,000 Train2000 images. It reuses the R7 trainer/checkpoint lifecycle and `train_bt.prepare_data(full=True)`. Recipe: 1024 pixels, batch 2, AMP enabled, 100 epochs, nbs 16, workers 2. Model weights, EMA, BatchNorm and optimizer state stay FP32; GradScaler state is checkpointed and checked on resume. The 600 H600 rows remain present in the original split for identity diagnostics only. The R7 lifecycle may validate at the final epoch, but those metrics do not affect training or checkpoint selection. The two-epoch Smoke exits at epoch boundaries before that full validation; it runs only the 24-image preview. The formal run is a manual user action.

## Push and Windows setup

From the project checkout on the Mac, sync the R10 files to the existing Windows checkout, including the newly created files:

```bash
python3 sync_windows.py push \
  --file r10_rtdetr_full.py \
  --file mmd_r10_rtdetr_full.json \
  --file run_mmd_r10_rtdetr_windows.ps1 \
  --file tests/test_r10_rtdetr_full.py \
  --file tests/test_r10_windows.ps1 \
  --file r10_joint_submission.py \
  --file run_mmd_r10_joint_cpu.ps1 \
  --file tests/test_r10_joint_submission.py \
  --file docs/MMD_R10_execution_plan.md
```

The scheduled task uses the existing logged-in Windows account and `C:\Users\96451\projects\mmd`. Keep that account logged in and the PC on AC power. The task has no execution time limit. Python stdout and stderr go to separate files; SSH commands return launch/status data only.

## Smoke, then inspect

Local Python recipe/data tests and deployment archive tests passed. PowerShell and real CUDA Smoke have **not** run in this Mac session. First run the Windows syntax checks without GPU:

```bash
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\tests\test_r10_windows.ps1'
```

Run the scheduled one-epoch stop, controlled resume through epoch 2, checkpoint inspection, and 24-image preview. It does not run full H600 validation:

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r10_rtdetr_windows.ps1 -Mode Smoke'
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r10_rtdetr_windows.ps1 -Mode Status'
```

Smoke must finish with exit code 0 and create `rtdetr_smoke_success.json`. The training gate compares current runner, trainer/runtime code, recipe, pretrained weights, frozen split files and SHA256 for all 2,000 visible images and labels with the smoke identity. Expected intentional epoch stops are 75. An unexpected stop does not pass the gate.

## Manual Train

Only after reviewing the Smoke status and logs, start Train manually. Use a fresh job ID for a new run. The 100-epoch task runs without a hard timeout, writes telemetry and queue state, and uses one bounded recovery through its own validated `last.pt` for recoverable CUDA or native failures.

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r10_rtdetr_windows.ps1 -Mode Train'
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r10_rtdetr_windows.ps1 -Mode Status'
```

If a run stopped and needs a deliberate resume, use its original job ID and `-Resume`; the launcher inspects that run's checkpoint before continuing with the same recipe:

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r10_rtdetr_windows.ps1 -Mode Train -JobId JOB_ID -Resume'
```

Request a cooperative stop at a work boundary with:

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r10_rtdetr_windows.ps1 -Mode Stop -JobId JOB_ID'
```

For current state and final exit code, use `-Mode Status`. Detailed logs stay on Windows in `runs/val/mmd-r10-rtdetr-full-jobs/job-JOB_ID/`; the training outputs are under `runs/rgbdt/mmd-r10-rtdetr-full-JOB_ID-train/`.

## Pull evidence

Optional automatic post-training export and fixed fusion: add `-TestZip "ACTUAL_WINDOWS_TEST1000_ZIP"` to the manual Train command. Supply the actual existing official ZIP path on Windows. The task keeps the shared GPU lock through RTfull Test1000 export, then runs fixed F3+RTfull pack/verify/project. Training attempt exit codes remain separate if packaging fails. Only epoch100 `last.pt` is admitted; no H600 metric selects the checkpoint and no platform submission occurs.

F3+RT1400 can run as a separate **CPU-only** scheduled task alongside training:

```powershell
# In C:\Users\96451\projects\mmd; supply the existing official ZIP path.
pwsh -NoProfile -File .\run_mmd_r10_joint_cpu.ps1 -Mode Start -TestZip "ACTUAL_WINDOWS_TEST1000_ZIP"
pwsh -NoProfile -File .\run_mmd_r10_joint_cpu.ps1 -Mode Status
```

This task never invokes `collect`; missing or changed caches fail before fusion. The materials appear in `runs/val/mmd-r10-joint-cpu/job-JOB_ID/F3-RT1400/`. Both deployment hypotheses remain unverified on Test1000, and no full-data H600 score is generalization evidence.

After the task exits, replace `JOB_ID` below with the reported ID and pull the stage records, training marker and checkpoint files:

```bash
job=JOB_ID
python3 sync_windows.py pull \
  --file "runs/val/mmd-r10-rtdetr-full-jobs/job-$job/status.json" \
  --file "runs/val/mmd-r10-rtdetr-full-jobs/job-$job/exit_code.txt" \
  --file "runs/val/mmd-r10-rtdetr-full-jobs/job-$job/queue.json" \
  --file "runs/rgbdt/mmd-r10-rtdetr-full-$job-train/r7_rtdetr_provenance.json" \
  --file "runs/rgbdt/mmd-r10-rtdetr-full-$job-train/r7_rtdetr_complete.json" \
  --file "runs/rgbdt/mmd-r10-rtdetr-full-$job-train/results.csv" \
  --file "runs/rgbdt/mmd-r10-rtdetr-full-$job-train/weights/last.pt"
```

Pull the checkpoint explicitly only after training has stopped. Do not use this plan to start training automatically.

Pull **all job-local logs, telemetry, state and optional submission materials** in one scoped batch, including dynamically named resume attempts. The following reuses the existing sync transport and restricts retrieval to the reported job directory. Run it after the job exits:

```bash
R10_PULL_JOB=JOB_ID python3 - <<'PY'
import os
import re
from sync_windows import remote_files, download, attributes, local_file
job = os.environ['R10_PULL_JOB']
if not re.fullmatch(r'\d{8}-\d{6}', job):
    raise ValueError('Use the actual R10 job ID')
prefix = f'runs/val/mmd-r10-rtdetr-full-jobs/job-{job}'
files = remote_files('results', resultRoot=prefix, skip=[], weights=False,
    resultFiles=['exit_code.txt'], resultSuffixes=['.log','.json','.csv','.txt','.gz','.zip'])
if not files or any(not name.startswith(prefix + '/') for name in files):
    raise ValueError('Missing job or result outside the requested directory')
changes = {name: info for name, info in files.items()
           if attributes(local_file(name)[1]) != info}
download(changes)
print(f'Pulled {len(changes)} changed files from {prefix}')
PY
```

To pull a Smoke job use the same job-local batch (it includes its exit75 stage logs and success marker). Its checkpoint, if separately requested, is under `runs/rgbdt/mmd-r10-rtdetr-full-JOB_ID-smoke/weights/last.pt`. Keep stdout/stderr in files; do not stream progress bars through SSH.
