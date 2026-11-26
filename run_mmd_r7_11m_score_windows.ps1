#Requires -Version 7.0
param(
    [ValidateSet('Start', 'Run', 'Status')][string]$Mode = 'Start',
    [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId = '20261125-191454',
    [string]$RecoveryId
)
$ErrorActionPreference = 'Stop'
$repo = $PSScriptRoot
Set-Location -LiteralPath $repo
. (Join-Path $repo 'r5a_windows_process.ps1')
$python = 'C:\Users\96451\.conda\envs\fusion\python.exe'
$job = "runs/val/mmd-r7-11m/job-$JobId"
$pointer = Join-Path $job 'score-recovery-current.txt'
if ($Mode -eq 'Start') { $RecoveryId = Get-Date -Format 'yyyyMMdd-HHmmss' }
if (!$RecoveryId -and (Test-Path -LiteralPath $pointer)) { $RecoveryId = (Get-Content -LiteralPath $pointer -Raw).Trim() }
if (!$RecoveryId) { throw 'No scoring recovery has been launched.' }
$log = Join-Path $job "score-recovery-$RecoveryId"
if ($Mode -eq 'Status') {
    Get-Content -LiteralPath (Join-Path $log 'status.json') -ErrorAction SilentlyContinue
    "Logs: $log"
    exit 0
}
if ($Mode -eq 'Start') {
    New-Item -ItemType Directory -Path $log | Out-Null
    $task = 'MMD-R7-11m-CPU-Score'
    $running = Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
    if ($running -and $running.State -eq 'Running') { throw 'Scoring recovery is already running.' }
    $engine = (Get-Process -Id $PID).Path
    $arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -JobId {1} -RecoveryId {2}' -f $PSCommandPath, $JobId, $RecoveryId
    $action = New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Set-Content -LiteralPath $pointer -Value $RecoveryId -Encoding utf8
    Start-ScheduledTask -TaskName $task
    "CPU scoring started; logs: $log; result: $job/comparison.json"
    exit 0
}
$code = 1
try {
    $candidates = @(@(
        "$job/candidates/yolo11m_1024.json.gz",
        'runs/val/mmd-r7-11m/candidates/yolo11m_1024.json.gz'
    ) | Where-Object { Test-Path -LiteralPath $_ })
    if (@($candidates).Count -ne 1) { throw "Expected one completed candidate archive, found $(@($candidates).Count): $($candidates -join ', ')" }
    $cache = $candidates[0]
    $candidateReport = $cache -replace '\.json\.gz$', '.json'
    $result = Invoke-R5AChildProcess -PythonPath $python -WorkingDirectory $repo -PythonArgs @(
        'r7_11m_complement.py', '--candidate-cache', $cache, '--candidate-report', $candidateReport,
        '--output', "$job/comparison.json"
    ) -StdoutPath (Join-Path $log 'stdout.log') -StderrPath (Join-Path $log 'stderr.log')
    $code = $result.Code
    if (!$result.CleanupOk) { throw 'CPU scoring process cleanup failed.' }
    if ($code -eq 0) {
        $parsed = Get-Content -LiteralPath "$job/comparison.json" -Raw | ConvertFrom-Json
        if ($parsed.protocol -ne 'r7-11m-complement-v1') { throw 'Scoring output protocol differs.' }
    }
} catch {
    if ($code -eq 0) { $code = 1 }
    $_.Exception.Message | Set-Content -LiteralPath (Join-Path $log 'failure.txt') -Encoding utf8
} finally {
    Set-Content -LiteralPath (Join-Path $log 'exit_code.txt') -Value $code -Encoding ascii
    @{ state = $(if ($code -eq 0) { 'completed' } else { 'failed' }); exit_code = $code; output = "$job/comparison.json" } |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $log 'status.json') -Encoding utf8
}
exit $code
