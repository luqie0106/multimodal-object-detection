param(
    [Parameter(Mandatory)] [ValidateSet('Smoke', 'Train', 'Score')] [string] $Mode,
    [ValidateSet('4', '2')] [int] $Batch = 4,
    [switch] $Run
)

$ErrorActionPreference = 'Stop'
$repo = $PSScriptRoot
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$dataset = 'datasets/Train2000'
$name = "r1-rgb-yolo11m-1024-b$Batch-60ep"
if ($Mode -eq 'Smoke') { $name += '-smoke' }
$output = "runs/rgbdt/$name"
$task = "MMD-$name"
$logs = Join-Path $repo $output

if ($Mode -eq 'Score') {
    $weights = "$output/weights/best.pt"
    $task += '-score'
    $output = "runs/val/wave0/$name-score"
    $logs = Join-Path $repo "$output-logs"
    $entry = 'make_results_zip.py'
    $manifest = '.e02-split/multimodal_val_30.txt'
    $cli = '"{0}" --model "{1}:1024" --val-list "{2}" --dataset "{3}" --device 0 --cap 0 --output "{4}"' -f $entry, $weights, $manifest, $dataset, $output
} else {
    $weights = 'weights/pretrained/yolo11m.pt'
    $url = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt'
    $entry = 'train_bt.py'
    $cli = '"{0}" --weights "{1}" --weights-url "{2}" --modality rgb --name "{3}" --dataset "{4}" --epochs 60 --imgsz 1024 --batch {5}' -f $entry, $weights, $url, $name, $dataset, $Batch
    if ($Mode -eq 'Smoke') { $cli += ' --smoke-first-epoch' }
}

$stdout = Join-Path $logs 'stdout.log'
$stderr = Join-Path $logs 'stderr.log'
$exitFile = Join-Path $logs 'exit_code.txt'
Set-Location -LiteralPath $repo

if (!$Run) {
    Get-Item -LiteralPath $conda, $entry, $weights, $dataset | Out-Null
    if ((Test-Path -LiteralPath $output) -or (Test-Path -LiteralPath $logs)) {
        throw "Output or log directory already exists for $task"
    }
    $action = New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path `
        -Argument ('-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode {1} -Batch {2} -Run' -f $PSCommandPath, $Mode, $Batch) `
        -WorkingDirectory $repo
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit (New-TimeSpan -Days 3)
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings | Out-Null
    Start-ScheduledTask -TaskName $task
    Write-Output "Scheduled task started: $task"
    Write-Output "stdout: $stdout"
    Write-Output "stderr: $stderr"
    Write-Output "exit code file: $exitFile"
    return
}

New-Item -Path $logs -ItemType Directory | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$command = '/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u {1}"' -f $conda, $cli
$code = 1
try {
    $process = Start-Process -FilePath $env:ComSpec -ArgumentList $command -WorkingDirectory $repo -NoNewWindow `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr -Wait -PassThru
    $process.Refresh()
    $code = $process.ExitCode
} catch {
    $_ | Out-String | Add-Content -LiteralPath $stderr -Encoding UTF8
} finally {
    Set-Content -LiteralPath $exitFile -Value $code -Encoding Ascii
}
exit $code
