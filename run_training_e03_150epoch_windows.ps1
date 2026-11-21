param(
    [Parameter(Mandatory)][ValidateSet('E03', 'E04')][string]$Experiment,
    [Parameter(Mandatory)][ValidateSet('Check', 'Start', 'Train')][string]$Operation,
    [string]$CondaPath
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
if ($Experiment -eq 'E03') {
    $repo = 'C:\Users\96451\projects\mmd'
    $runId = 'rgbdt-e03-150epoch-nbs64-w4-seed0-20261121'
    $CondaPath = 'C:\anaconda3\Library\bin\conda.bat'
} else {
    $repo = 'D:\project\mmd'
    $runId = 'rgbdt-e04-100epoch-nbs16-w4-seed0-20261121'
    if (!$CondaPath) { $CondaPath = (Get-Command conda.exe -ErrorAction Stop).Source }
}
$run = Join-Path $repo "runs\rgbdt\$runId"
$task = "MMD-$runId"
$launch = Join-Path $run 'launch'
if ($PSScriptRoot -ne $launch) { throw "Run this launcher from $launch" }
$entry = Join-Path $launch 'train_yolo_3modal.py'
$stdout = Join-Path $run 'stdout.log'
$stderr = Join-Path $run 'stderr.log'
$status = Join-Path $run 'task_status.json'
foreach ($item in ('stdout.log', 'stderr.log', 'task_status.json', 'args.yaml', 'results.csv', 'weights')) {
    if (Test-Path -LiteralPath (Join-Path $run $item)) { throw "Run already used: $run" }
}
Get-Item -LiteralPath $CondaPath, $entry | Out-Null
Set-Location -LiteralPath $repo
$env:PYTHONPATH = $repo
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:YOLO_AUTOINSTALL = 'false'
if ($Experiment -eq 'E04') {
    $env:YOLO_CONFIG_DIR = Join-Path $run 'ultralytics-settings'
    $env:MPLCONFIGDIR = Join-Path $run 'matplotlib-settings'
    $env:TEMP = Join-Path $run 'temp'
    $env:TMP = $env:TEMP
    $null = New-Item -ItemType Directory -Path $env:TEMP -Force
}
if ($Operation -ne 'Train') {
    @'
import sys
from pathlib import Path, PureWindowsPath

import numpy as np
import torch
import torchvision
import yaml

sys.path.insert(0, sys.argv[1])
from train_yolo_3modal import MODEL_CONFIG, fixed_baseline_split
from multimodal_config import ROOT
import ultralytics
from ultralytics.data.utils import img2label_paths
from ultralytics.utils import YAML

run_dir = Path(sys.argv[2])
if Path(ultralytics.__file__).resolve().parent != ROOT / "ultralytics":
    raise RuntimeError(f"Expected project-local Ultralytics, found {ultralytics.__file__}")
if not torch.cuda.is_available():
    raise RuntimeError(f"CUDA unavailable in fusion (PyTorch {torch.__version__})")
print(f"PyTorch {torch.__version__}, torchvision {torchvision.__version__}, "
      f"CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}")
print(f"Ultralytics: {ultralytics.__file__}")
if not MODEL_CONFIG.is_file():
    raise FileNotFoundError(MODEL_CONFIG)

source = fixed_baseline_split(run_dir / "launch" / "split")
config = YAML.load(source)
original_repo = PureWindowsPath(config["train"]).parents[4]
original_visible = original_repo / "datasets/Train2000/visible"
dataset = ROOT / "datasets" / "Train2000"
config["path"] = ROOT.as_posix()
config.pop("test", None)
lists = {}
relative_paths = {}
for split, count in (("train", 1400), ("val", 600)):
    filename = PureWindowsPath(config[split]).name
    original = (source.parent / filename).read_text(encoding="utf-8").splitlines()
    relative_paths[split] = [PureWindowsPath(line).relative_to(original_visible).as_posix() for line in original]
    if len(original) != count or len(set(relative_paths[split])) != count:
        raise ValueError(f"Expected {count} distinct {split} samples")
    images = [(dataset / "visible" / relative).as_posix() for relative in relative_paths[split]]
    labels = img2label_paths(images)
    for relative, label in zip(relative_paths[split], labels):
        for folder in ("visible", "infrared", "depth"):
            path = dataset / folder / relative
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty {folder} image: {path}")
        label_path = Path(label)
        if not label_path.is_file() or label_path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty label: {label_path}")
    if split == "val":
        instances = 0
        for label in labels:
            rows = Path(label).read_text(encoding="utf-8").splitlines()
            boxes = np.array([row.split() for row in rows if row.strip()], dtype=np.float32)
            instances += len(np.unique(boxes, axis=0))
        if instances != 4027 or len(config["names"]) != 12:
            raise ValueError(f"Expected 4027 validation instances and 12 classes, found "
                             f"{instances} instances and {len(config['names'])} classes")
    lists[filename] = images
    config[split] = (run_dir / "data" / filename).as_posix()
if set(relative_paths["train"]).intersection(relative_paths["val"]):
    raise ValueError("The fixed train and validation lists overlap")

snapshot = run_dir / "data"
snapshot.mkdir(exist_ok=True)
for filename, images in lists.items():
    (snapshot / filename).write_text("\n".join(images) + "\n", encoding="utf-8")
(snapshot / source.name).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
print("Verified E02 split hashes and checked 1400/600 image triplets and labels "
      "(4027 validation instances, 12 classes).")
'@ | & $CondaPath run --no-capture-output -n fusion python -B -u - $launch $run
    if ($LASTEXITCODE -ne 0) { throw "Experiment preflight failed with exit code $LASTEXITCODE" }
    if ($Operation -eq 'Check') { return }

    $action = New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path `
        -Argument ('-NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Experiment {1} -Operation Train -CondaPath "{2}"' -f $PSCommandPath,$Experiment,$CondaPath) `
        -WorkingDirectory $repo
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit (New-TimeSpan -Days 3)
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -ErrorAction Stop
    Start-ScheduledTask -TaskName $task
    return
}

$null = New-Item -Path $status -ItemType File
$record = [ordered]@{
    launcher_pid = $PID
    started_utc = [DateTimeOffset]::UtcNow.ToString('o')
    state = 'running'
}
$record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
$code = 1
$awake = $false
try {
    Add-Type @'
using System.Runtime.InteropServices;
public static class RgbdtTrainingPower {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@
    $awake = [RgbdtTrainingPower]::SetThreadExecutionState([uint32]2147483649) -ne 0
    if (!$awake) { throw 'Windows rejected the task-local no-sleep request.' }
    $command = ('/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u "{1}" --experiment {2} --run-dir "{3}""' -f $CondaPath,$entry,$Experiment.ToLowerInvariant(),$run)
    $child = Start-Process -FilePath $env:ComSpec -ArgumentList $command -WorkingDirectory $repo -NoNewWindow `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    $record['cmd_pid'] = $child.Id
    $record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
    $child.WaitForExit()
    $child.Refresh()
    $code = $child.ExitCode
    if ($code -eq 0) {
        foreach ($relative in ('args.yaml', 'results.csv', 'weights/best.pt', 'weights/last.pt')) {
            if ((Get-Item -LiteralPath (Join-Path $run $relative)).Length -le 0) {
                throw "Empty training output: $relative"
            }
        }
    }
} catch {
    $code = 1
    $_ | Out-String | Add-Content -LiteralPath $stderr -Encoding utf8
} finally {
    if ($awake) { $null = [RgbdtTrainingPower]::SetThreadExecutionState([uint32]2147483648) }
    $record['state'] = 'finished'
    $record['exit_code'] = $code
    $record['finished_utc'] = [DateTimeOffset]::UtcNow.ToString('o')
    $record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
}
exit $code
