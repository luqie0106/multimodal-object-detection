#Requires -Version 7.0
param([switch] $Run)

$ErrorActionPreference = 'Stop'
$repo = $PSScriptRoot
$task = 'MMD-bt1-followups'
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$manifest = '.e02-split/multimodal_val_30.txt'
$dataset = 'datasets/Train2000'
$reference = 'runs/val/bt1ab-multiscale-1024-1152/comparison.json'
$cache = 'runs/val/bt1ab-candidate-eval/candidates.json.gz'
$base = 'runs/val/bt1-followups'
$logs = Join-Path $repo "$base-logs"
$exitFile = Join-Path $logs 'exit_code.txt'
$jobs = [ordered]@{
    offline = 'bt1ab_followup_eval.py --stage offline --cache "{0}" --reference "{1}"' -f $cache, $reference
    tta = 'bt1ab_followup_eval.py --stage tta --cache "{0}" --reference "{1}"' -f $cache, $reference
    nms = 'bt1_nms_probe.py --fusion-cache "{0}" --reference "{1}"' -f $cache, $reference
}

Set-Location -LiteralPath $repo
if (!$Run) {
    Get-Item -LiteralPath $conda, $manifest, $dataset, $reference, $cache,
        'bt1ab_candidate_eval.py', 'bt1ab_followup_eval.py', 'bt1_nms_probe.py', 'make_results_zip.py' | Out-Null
    if ((Test-Path -LiteralPath $base) -or (Test-Path -LiteralPath $logs)) {
        throw 'BT1 follow-up output or log directory already exists.'
    }
    $action = New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path `
        -Argument ('-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Run' -f $PSCommandPath) `
        -WorkingDirectory $repo
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit (New-TimeSpan -Minutes 90)
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings | Out-Null
    Start-ScheduledTask -TaskName $task
    Write-Output "Scheduled task started: $task"
    foreach ($name in $jobs.Keys) {
        Write-Output "stdout: $(Join-Path $logs "$name.stdout.log")"
        Write-Output "stderr: $(Join-Path $logs "$name.stderr.log")"
        Write-Output "exit code file: $(Join-Path $logs "$name.exit_code.txt")"
    }
    Write-Output "exit code file: $exitFile"
    return
}

New-Item -ItemType Directory -Path $base, $logs | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
$overall = 0
foreach ($name in $jobs.Keys) {
    $stdout = Join-Path $logs "$name.stdout.log"
    $stderr = Join-Path $logs "$name.stderr.log"
    $output = "$base/$name"
    $command = '/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u {1} --val-list "{2}" --dataset "{3}" --device 0 --output "{4}""' -f
        $conda, $jobs[$name], $manifest, $dataset, $output
    $code = 1
    try {
        $process = Start-Process -FilePath $env:ComSpec -ArgumentList $command -WorkingDirectory $repo -NoNewWindow `
            -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
        if ($process.WaitForExit(28 * 60 * 1000)) {
            $code = $process.ExitCode
        } else {
            $process.Kill($true)
            $process.WaitForExit()
            Add-Content -LiteralPath $stderr -Value "$name exceeded 28 minutes."
            $code = 124
        }
    } catch {
        $_ | Out-String | Add-Content -LiteralPath $stderr -Encoding UTF8
    } finally {
        Set-Content -LiteralPath (Join-Path $logs "$name.exit_code.txt") -Value $code -Encoding Ascii
    }
    if ($overall -eq 0 -and $code -ne 0) {
        $overall = $code
    }
}
Set-Content -LiteralPath $exitFile -Value $overall -Encoding Ascii
exit $overall
