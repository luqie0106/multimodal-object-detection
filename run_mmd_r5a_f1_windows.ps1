#Requires -Version 7.0
param(
    [Parameter(Mandatory)]
    [ValidateSet('Start', 'Run', 'Status')]
    [string]$Mode,
    [string]$JobDirectory,
    [switch]$Pipeline
)

$ErrorActionPreference = 'Stop'
$repo = $PSScriptRoot
Set-Location -LiteralPath $repo
. (Join-Path $repo 'r5a_windows_process.ps1')
$python = 'C:\Users\96451\.conda\envs\fusion\python.exe'
$runner = 'r5a_f1_replacement.py'
$taskName = if ($Mode -eq 'Run' -and $Pipeline) { 'MMD-R5A-R6' } else { 'MMD-R5A-F1-Replacement' }
$root = 'runs/val/mmd-r5a-f1'
$pointer = "$root/current-job.txt"
$ids = @('A0', 'A1', 'A2', 'A3', 'A4', 'A5')

function Assert-GpuIdle {
    $other = @(Get-ScheduledTask | Where-Object {
        $_.State -eq 'Running' -and $_.TaskName -ne $taskName -and
        ($_.TaskName -like 'MMD-*' -or $_.TaskName -like 'R3-*')
    })
    $pids = @(Invoke-R5ANvidiaQuery '--query-compute-apps=pid' | Where-Object { $_ -match '^\s*\d+\s*$' } |
        ForEach-Object { [int]$_ })
    $busy = @(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object { $_.Id -in $pids })
    if ($other.Count -or $busy.Count) {
        throw "GPU workload active. Tasks: $($other.TaskName -join ', '); GPU Python PIDs: $($busy.Id -join ', ')"
    }
}

function Invoke-Stage([string]$Stage, [string[]]$RunnerArgs, [string]$EntryPoint = $runner) {
    $folder = Join-Path $JobDirectory $Stage
    New-Item -ItemType Directory -Path $folder | Out-Null
    $stdout = Join-Path $folder 'stdout.log'
    $stderr = Join-Path $folder 'stderr.log'
    @{ state = $Stage; stdout = $stdout; stderr = $stderr; result = "$JobDirectory/results" } |
        ConvertTo-Json | Set-Content -LiteralPath "$JobDirectory/status.json" -Encoding utf8
    $result = Invoke-R5AChildProcess -PythonPath $python -PythonArgs (@($EntryPoint) + $RunnerArgs) `
        -WorkingDirectory $repo -StdoutPath $stdout -StderrPath $stderr -PollSeconds 15
    $result | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath "$folder/process.json" -Encoding utf8
    Set-Content -LiteralPath "$folder/exit_code.txt" -Value $result.Code -Encoding ascii
    if (!$result.CleanupOk -or $result.Code -ne 0) {
        throw "$Stage failed (exit $($result.Code), cleanup $($result.CleanupOk)); see $folder"
    }
}

if ($Mode -eq 'Status') {
    Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue | Select-Object TaskName, State
    if (Test-Path -LiteralPath $pointer) {
        $JobDirectory = (Get-Content -LiteralPath $pointer -Raw).Trim()
        if (Test-Path -LiteralPath "$JobDirectory/status.json") { Get-Content -LiteralPath "$JobDirectory/status.json" }
        if (Test-Path -LiteralPath "$JobDirectory/exit_code.txt") {
            "Final exit code: $((Get-Content -LiteralPath "$JobDirectory/exit_code.txt" -Raw).Trim())"
        }
    }
    exit 0
}

if ($Mode -eq 'Start') {
    if ((Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue).State -eq 'Running') {
        throw "$taskName is already running"
    }
    $required = @($python, $runner, 'mmd_r4b_frozen.json', 'runs/val/mmd-r5a-split.json')
    $required += $ids | ForEach-Object { "runs/rgbdt/mmd-r5a-$($_.ToLowerInvariant())/r5a_complete.json" }
    Get-Item -LiteralPath $required | Out-Null
    Assert-GpuIdle
    $JobDirectory = "$root/job-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
    New-Item -ItemType Directory -Path $JobDirectory | Out-Null
    Set-Content -LiteralPath $pointer -Value $JobDirectory -Encoding utf8
    $engine = (Get-Process -Id $PID).Path
    $arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -JobDirectory "{1}"' -f $PSCommandPath, $JobDirectory
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
    $action = New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $taskName
    "Scheduled task started: $taskName"
    "Stage logs: $JobDirectory"
    "Final exit code: $JobDirectory/exit_code.txt"
    exit 0
}

if (!$JobDirectory -or !(Test-Path -LiteralPath $JobDirectory)) { throw 'Run requires an existing job directory' }
$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$env:PYTHONIOENCODING = 'utf-8'
$lock = [Threading.Mutex]::new($false, 'Local\MMD-R5A-GPU')
$owned = $false
$awake = $false
$code = 1
try {
    Invoke-Stage 'preflight' @('preflight')
    try { $owned = $lock.WaitOne(0) }
    catch [Threading.AbandonedMutexException] { $owned = $true }
    if (!$owned) { throw 'Another MMD task holds the GPU lock' }
    Assert-GpuIdle
    Add-Type -Name Power -Namespace MmdR5AF1 -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint flags);
'@
    if ([MmdR5AF1.Power]::SetThreadExecutionState(2147483649) -eq 0) { throw 'Failed to prevent idle sleep' }
    $awake = $true
    foreach ($id in $ids) {
        Invoke-Stage $id @('collect', '--experiments', $id, '--device', '0')
    }
    $lock.ReleaseMutex()
    $owned = $false
    Invoke-Stage 'score' @('score', '--output', "$JobDirectory/results")
    Invoke-Stage 'score-e' @('--output', "$JobDirectory/scene-e") 'r5a_evaluate.py'
    @{ state = 'completed'; result = "$JobDirectory/results/comparison.json"; scene_e = "$JobDirectory/scene-e/comparison.json" } |
        ConvertTo-Json | Set-Content -LiteralPath "$JobDirectory/status.json" -Encoding utf8
    $code = 0
} catch {
    @{ state = 'failed'; detail = $_.Exception.Message } |
        ConvertTo-Json | Set-Content -LiteralPath "$JobDirectory/status.json" -Encoding utf8
    $_ | Out-String | Set-Content -LiteralPath "$JobDirectory/job.log" -Encoding utf8
} finally {
    if ($awake) { [void][MmdR5AF1.Power]::SetThreadExecutionState(2147483648) }
    if ($owned) { $lock.ReleaseMutex() }
    $lock.Dispose()
    Set-Content -LiteralPath "$JobDirectory/exit_code.txt" -Value $code -Encoding ascii
}
exit $code
