#Requires -Version 7.0
param(
    [ValidateRange(1, 999)]
    [int] $Attempt = 1,
    [switch] $Run
)

$ErrorActionPreference = 'Stop'
$repo = $PSScriptRoot
$task = 'MMD-bt1-roi-refine'
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$dataset = 'datasets/Train2000'
$cache = 'runs/val/bt1ab-candidate-eval/candidates.json.gz'
$tta = 'runs/val/bt1-followups/tta'
$output = 'runs/val/bt1-roi-refine'
if ($Attempt -gt 1) {
    $output = "$output-retry$($Attempt - 1)"
}
$logs = Join-Path $repo "$output-logs"
$stdout = Join-Path $logs 'stdout.log'
$stderr = Join-Path $logs 'stderr.log'
$exitFile = Join-Path $logs 'exit_code.txt'
$limitMinutes = 28

Set-Location -LiteralPath $repo
if (!$Run) {
    Get-Item -LiteralPath $conda, 'bt1_roi_refine.py', 'train_bt.py',
        "$dataset/visible", "$dataset/infrared", "$dataset/labels",
        '.e02-split/multimodal_train_70.txt', '.e02-split/multimodal_val_30.txt',
        'runs/rgbdt/bt1-rgb-yolo11s-1024-b4-60ep/weights/best.pt',
        $cache, "$tta/comparison.json", "$tta/a1024_flip.json.gz" | Out-Null
    if ((Test-Path -LiteralPath $output) -or (Test-Path -LiteralPath $logs)) {
        throw 'The ROI refinement output or log directory already exists.'
    }
    if ((Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue).State -eq 'Running') {
        throw 'The ROI refinement task is already running.'
    }
    $action = New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path `
        -Argument ('-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Attempt {1} -Run' -f $PSCommandPath, $Attempt) `
        -WorkingDirectory $repo
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $task
    Write-Output "Scheduled task started: $task"
    Write-Output "stdout: $stdout"
    Write-Output "stderr: $stderr"
    Write-Output "exit code file: $exitFile"
    return
}

New-Item -ItemType Directory -Path $logs | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
$command = '/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u bt1_roi_refine.py --dataset "{1}" --cache "{2}" --tta-dir "{3}" --detector-device 0 --output "{4}""' -f
    $conda, $dataset, $cache, $tta, $output
$code = 1
try {
    $active = & nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>> $stderr
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not check the GPU compute processes.'
    }
    # MMD GPU jobs run in Python. The Windows GPU list can also include desktop apps.
    $gpuPids = @($active | Where-Object { $_ -match '^\s*\d+\s*$' } | ForEach-Object { [int] $_ })
    if ($gpuPids.Count -gt 0) {
        $pythonJobs = Get-Process -Id $gpuPids -ErrorAction SilentlyContinue |
            Where-Object { $_.ProcessName -match '^python(?:w|\d+(?:\.\d+)?w?)?$' }
        if ($pythonJobs) {
            $details = $pythonJobs | ForEach-Object { "$($_.ProcessName) (PID $($_.Id))" }
            throw "GPU already has a Python process: $($details -join ', ')"
        }
    }
    $process = Start-Process -FilePath $env:ComSpec -ArgumentList $command -WorkingDirectory $repo -NoNewWindow `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    if ($process.WaitForExit($limitMinutes * 60 * 1000)) {
        $code = $process.ExitCode
    } else {
        $process.Kill($true)
        $process.WaitForExit()
        Add-Content -LiteralPath $stderr -Value "ROI refinement exceeded $limitMinutes minutes."
        $code = 124
    }
} catch {
    $_ | Out-String | Add-Content -LiteralPath $stderr -Encoding UTF8
} finally {
    Set-Content -LiteralPath $exitFile -Value $code -Encoding Ascii
}
exit $code
