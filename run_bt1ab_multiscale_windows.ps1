#Requires -Version 7.0
param([switch] $Run)

$ErrorActionPreference = 'Stop'
$repo = $PSScriptRoot
$task = 'MMD-bt1ab-multiscale-1024-1152'
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$modelA = 'runs/rgbdt/bt1-rgbdt-yolo11s-1024-b4-60ep/weights/best.pt'
$modelB = 'runs/rgbdt/bt1-rgb-yolo11s-1024-b4-60ep/weights/best.pt'
$manifest = '.e02-split/multimodal_val_30.txt'
$dataset = 'datasets/Train2000'
$baseline = 'runs/val/wave0/wbf-bt1ab'
$output = 'runs/val/bt1ab-multiscale-1024-1152'
$logs = Join-Path $repo "$output-logs"
$stdout = Join-Path $logs 'stdout.log'
$stderr = Join-Path $logs 'stderr.log'
$exitFile = Join-Path $logs 'exit_code.txt'

Set-Location -LiteralPath $repo
if (!$Run) {
    Get-Item -LiteralPath $conda, 'make_results_zip.py', $modelA, $modelB, $manifest, $dataset,
        "$baseline/results.zip", "$baseline/score.json" | Out-Null
    if ((Test-Path -LiteralPath $output) -or (Test-Path -LiteralPath $logs)) {
        throw 'The BT1-A/B multiscale output or log directory already exists.'
    }
    $action = New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path `
        -Argument ('-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Run' -f $PSCommandPath) `
        -WorkingDirectory $repo
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings | Out-Null
    Start-ScheduledTask -TaskName $task
    Write-Output "Scheduled task started: $task"
    Write-Output "stdout: $stdout"
    Write-Output "stderr: $stderr"
    Write-Output "exit code file: $exitFile"
    return
}

New-Item -ItemType Directory -Path $logs | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
$command = '/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u make_results_zip.py --model "{1}:1024" --model "{2}:1024" --model "{1}:1152" --model "{2}:1152" --val-list "{3}" --dataset "{4}" --baseline-results "{5}" --device 0 --cap 0 --wbf-iou 0.75 --output "{6}""' -f
    $conda, $modelA, $modelB, $manifest, $dataset, $baseline, $output
$code = 1
try {
    $process = Start-Process -FilePath $env:ComSpec -ArgumentList $command -WorkingDirectory $repo -NoNewWindow `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    if ($process.WaitForExit(28 * 60 * 1000)) {
        $code = $process.ExitCode
    } else {
        $process.Kill($true)
        $process.WaitForExit()
        Add-Content -LiteralPath $stderr -Value 'Multiscale evaluation exceeded 28 minutes.'
        $code = 124
    }
} catch {
    $_ | Out-String | Add-Content -LiteralPath $stderr -Encoding UTF8
} finally {
    Set-Content -LiteralPath $exitFile -Value $code -Encoding Ascii
}
exit $code
