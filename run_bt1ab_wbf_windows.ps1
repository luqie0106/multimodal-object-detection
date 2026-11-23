param([switch] $Run)

$ErrorActionPreference = 'Stop'
$repo = $PSScriptRoot
$task = 'MMD-r0b-wbf-bt1ab'
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$modelA = 'runs/rgbdt/bt1-rgbdt-yolo11s-1024-b4-60ep/weights/best.pt'
$modelB = 'runs/rgbdt/bt1-rgb-yolo11s-1024-b4-60ep/weights/best.pt'
$manifest = '.e02-split/multimodal_val_30.txt'
$dataset = 'datasets/Train2000'
$output = 'runs/val/wave0/wbf-bt1ab'
$logs = Join-Path $repo 'runs/val/wave0/wbf-bt1ab-logs'
$stdout = Join-Path $logs 'stdout.log'
$stderr = Join-Path $logs 'stderr.log'
$exitFile = Join-Path $logs 'exit_code.txt'

Set-Location -LiteralPath $repo
if (!$Run) {
    Get-Item -LiteralPath $conda, 'make_results_zip.py', $modelA, $modelB, $manifest, $dataset | Out-Null
    if ((Test-Path -LiteralPath $output) -or (Test-Path -LiteralPath $logs)) {
        throw 'R0-B output or log directory already exists.'
    }
    $action = New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path `
        -Argument ('-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Run' -f $PSCommandPath) `
        -WorkingDirectory $repo
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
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
$command = '/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u make_results_zip.py --model "{1}:1024" --model "{2}:1024" --val-list "{3}" --dataset "{4}" --device 0 --cap 0 --wbf-iou 0.75 --output "{5}""' -f $conda, $modelA, $modelB, $manifest, $dataset, $output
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
