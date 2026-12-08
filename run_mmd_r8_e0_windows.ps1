#Requires -Version 7.0
param(
    [ValidateSet('Start','Run','Status')][string]$Mode='Start',
    [ValidatePattern('^\d{8}-\d{6}$')][string]$SourceJobId='20261126-101940',
    [ValidatePattern('^\d{8}-\d{6}$')][string]$EvaluationId=(Get-Date -Format 'yyyyMMdd-HHmmss')
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
. "$PSScriptRoot/r5a_windows_process.ps1"
$python='C:\Users\96451\.conda\envs\fusion\python.exe'
$source="runs/val/mmd-r7-rtdetr-jobs/job-$SourceJobId"
$root="runs/val/mmd-r8-e0/job-$EvaluationId"
$task='MMD-R8-E0-CPU'
if($Mode -eq 'Status') {
    Get-Content -LiteralPath "$root/status.json"
    if(Test-Path "$root/exit_code.txt") { "Final exit code: $((Get-Content "$root/exit_code.txt" -Raw).Trim())" }
    "Logs: $root/stdout.log ; $root/stderr.log"
    exit 0
}
if($Mode -eq 'Start') {
    if(!(Test-Path "$source/candidate-export/report.json")) { throw 'Wait for the existing RT candidate export; E0 does not launch inference.' }
    $active=Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
    if($active -and $active.State -eq 'Running') { throw 'E0 is already running.' }
    New-Item -ItemType Directory -Path $root | Out-Null
    $engine=(Get-Process -Id $PID).Path
    $arg='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -SourceJobId {1} -EvaluationId {2}' -f $PSCommandPath,$SourceJobId,$EvaluationId
    $action=New-ScheduledTaskAction -Execute $engine -Argument $arg -WorkingDirectory $PSScriptRoot
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $task
    "E0 CPU started: $EvaluationId; logs: $root/stdout.log ; $root/stderr.log ; final exit: $root/exit_code.txt"
    exit 0
}
$code=1
try {
    $status=Get-Content "$source/status.json" -Raw | ConvertFrom-Json
    $attempts=@(Get-ChildItem -LiteralPath $source -Directory | Where-Object {$_.Name -match '^train-attempt-\d+$'} | Sort-Object { [int]($_.Name -replace '^train-attempt-','') } -Descending)
    if(!$attempts.Count) { throw 'Missing original training attempt evidence.' }
    $exitFile=Join-Path $attempts[0].FullName 'exit_code.txt'
    if((Get-Content -LiteralPath $exitFile -Raw).Trim() -ne '0') { throw 'Latest training attempt did not succeed.' }
    @{state='running';source_job=$SourceJobId;output="$root/comparison.json"} | ConvertTo-Json | Set-Content "$root/status.json" -Encoding utf8
    $env:OMP_NUM_THREADS='2'
    $env:MKL_NUM_THREADS='2'
    $arguments=@('r8_e0.py','--candidate-cache',"$source/candidate-export/candidates.json.gz",'--candidate-report',"$source/candidate-export/report.json",
        '--run',"runs/rgbdt/$($status.rtdetr_run)",'--training-exit',$exitFile,'--output',"$root/comparison.json")
    $child=Invoke-R5AChildProcess -PythonPath $python -PythonArgs $arguments -WorkingDirectory $PSScriptRoot -StdoutPath "$root/stdout.log" -StderrPath "$root/stderr.log" -PollSeconds 30
    $code=$child.Code
    if(!$child.CleanupOk -and $code -eq 0) { $code=80 }
} catch { $_ | Out-String | Add-Content "$root/launcher-error.log" } finally {
    Set-Content "$root/exit_code.txt" -Value $code -Encoding ascii
    @{state= $(if($code -eq 0){'completed'}else{'failed'});exit_code=$code;source_job=$SourceJobId;output="$root/comparison.json"} | ConvertTo-Json | Set-Content "$root/status.json" -Encoding utf8
}
"E0 final exit code: $code; logs: $root/stdout.log ; $root/stderr.log"
exit $code
