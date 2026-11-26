#Requires -Version 7.0
param(
    [Parameter(Mandatory)][ValidateSet('Start', 'Run', 'Status')][string]$Mode,
    [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'r5a_windows_process.ps1')
$repo = $PSScriptRoot
Set-Location -LiteralPath $repo
$python = 'C:\Users\96451\.conda\envs\fusion\python.exe'
$checkpoint = 'runs/rgbdt/r1-rgb-yolo11m-1024-b4-60ep/weights/best.pt'
$runner = 'r7_11m_complement.py'
$root = Join-Path $repo 'runs/val/mmd-r7-11m'
$pointer = Join-Path $root 'current-job.txt'
$taskName = 'MMD-R7-YOLO11m'
if (!$JobId) {
    if ($Mode -eq 'Status' -and (Test-Path -LiteralPath $pointer)) {
        $JobId = (Get-Content -LiteralPath $pointer -Raw).Trim()
    } elseif ($Mode -eq 'Start') {
        $JobId = Get-Date -Format 'yyyyMMdd-HHmmss'
    } else { throw 'No R7 YOLO11m job specified.' }
}
$job = Join-Path $root "job-$JobId"

if ($Mode -eq 'Status') {
    Get-Content -LiteralPath (Join-Path $job 'status.json') -ErrorAction SilentlyContinue
    $exitFile = Join-Path $job 'exit_code.txt'
    if (Test-Path -LiteralPath $exitFile) { "Final exit code: $((Get-Content -LiteralPath $exitFile -Raw).Trim())" }
    "Logs: $job"
    exit 0
}

if ($Mode -eq 'Start') {
    Get-Item -LiteralPath @($python, $runner, $checkpoint) | Out-Null
    $active = @(Get-ScheduledTask | Where-Object { $_.State -eq 'Running' -and $_.TaskName -like 'MMD-*' })
    if ($active.Count) { throw "MMD task already running: $($active.TaskName -join ', ')" }
    New-Item -ItemType Directory -Path $job | Out-Null
    $engine = (Get-Process -Id $PID).Path
    $arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -JobId {1}' -f $PSCommandPath, $JobId
    $action = New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Set-Content -LiteralPath $pointer -Value $JobId -Encoding utf8
    Start-ScheduledTask -TaskName $taskName
    "Started YOLO11m fixed-slot diagnostic: $JobId"
    "Logs: $job"
    "Final exit code: $job/exit_code.txt"
    exit 0
}

function Invoke-Stage([string]$Stage, [string[]]$PythonArgs) {
    $directory = Join-Path $job $Stage
    New-Item -ItemType Directory -Path $directory | Out-Null
    $result = Invoke-R5AChildProcess -PythonPath $python -PythonArgs (@($runner) + $PythonArgs) -WorkingDirectory $repo `
        -StdoutPath (Join-Path $directory 'stdout.log') -StderrPath (Join-Path $directory 'stderr.log')
    Set-Content -LiteralPath (Join-Path $directory 'exit_code.txt') -Value $result.Code -Encoding ascii
    if (!$result.CleanupOk) { throw "Owned process tree did not exit: $directory" }
    return $result.Code
}

$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$mutex = [Threading.Mutex]::new($false, 'Local\MMD-R5A-GPU')
$owns = $false
$code = 1
$state = 'failed'
try {
    try { $owns = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $owns = $true }
    if (!$owns) { throw 'Another MMD workload holds the shared GPU lock.' }
    $health = Get-R5AResourceHealth -WorkingDirectory $repo
    if (!$health.Ok) { throw "No healthy starting baseline: $($health.Reason)" }
    $code = Invoke-Stage 'f1-cache-check' @('--check-f1')
    if ($code -eq 0) { $code = Invoke-Stage 'collect' @('--collect-checkpoint', $checkpoint, '--device', '0') }
    if ($code -eq 0) { $code = Invoke-Stage 'score' @('--output', (Join-Path $job 'comparison.json')) }
    if ($code -eq 0) { $state = 'completed' }
} catch {
    $code = 1
    $_.Exception.Message | Set-Content -LiteralPath (Join-Path $job 'failure.txt') -Encoding utf8
} finally {
    if ($owns) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
    Set-Content -LiteralPath (Join-Path $job 'exit_code.txt') -Value $code -Encoding ascii
    @{ state = $state; job_id = $JobId; exit_code = $code } |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $job 'status.json') -Encoding utf8
}
exit $code
