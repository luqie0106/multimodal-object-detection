#Requires -Version 7.0
param(
    [Parameter(Mandatory)]
    [ValidateSet('Start', 'Run', 'Status')]
    [string]$Mode,
    [string]$TrainingStamp = '20261125-124253'
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$repo = $PSScriptRoot
$python = 'C:\Users\96451\.conda\envs\fusion\python.exe'
$runner = 'r6_score.py'
$helper = 'r5a_windows_process.ps1'
$taskName = 'MMD-R6-Score'
$root = 'runs/val/mmd-r6-score'
$pointer = "$root/current-job.txt"
$expectedCases = @('R1', 'P0-best', 'P0-last', 'P3-best', 'P3-last', 'F1',
    'F1-P0-best', 'F1-P0-last', 'F1-P3-best', 'F1-P3-last')
Set-Location -LiteralPath $repo
. (Join-Path $repo $helper)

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

function Write-State([string]$State, [string]$Stage = '', [string]$Detail = '') {
    @{ state = $State; stage = $Stage; updated_utc = [DateTime]::UtcNow.ToString('o'); detail = $Detail } |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $JobDirectory 'status.json') -Encoding utf8
}

function Invoke-Stage([string]$Stage, [string[]]$RunnerArgs) {
    $folder = Join-Path $JobDirectory $Stage
    if (Test-Path -LiteralPath $folder) { throw "Refusing to overwrite existing stage: $folder" }
    New-Item -ItemType Directory -Path $folder | Out-Null
    Write-State 'running' $Stage
    $result = Invoke-R5AChildProcess -PythonPath $python -PythonArgs (@($runner) + $RunnerArgs) `
        -WorkingDirectory $repo -StdoutPath (Join-Path $folder 'stdout.log') `
        -StderrPath (Join-Path $folder 'stderr.log') -PollSeconds 15
    $result | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $folder 'process.json') -Encoding utf8
    Set-Content -LiteralPath (Join-Path $folder 'exit_code.txt') -Value $result.Code -Encoding ascii
    if (!$result.CleanupOk -or $result.Code -ne 0) {
        throw "$Stage failed (exit $($result.Code), cleanup $($result.CleanupOk)); see $folder"
    }
}

function Assert-ScoreReport {
    $reportPath = Join-Path $JobDirectory 'results/comparison.json'
    if (!(Test-Path -LiteralPath $reportPath -PathType Leaf)) { throw "Missing score report: $reportPath" }
    $report = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json -AsHashtable
    if ($report.protocol -ne 'r6-score-v1') { throw "Unexpected score protocol: $($report.protocol)" }

    foreach ($name in $expectedCases) {
        if ($null -eq $report.cases[$name].E84_image_holdout.competition_score['mAP50-95']) {
            throw "Missing E84 metric for $name"
        }
        Get-Item -LiteralPath (Join-Path $JobDirectory "results/$name/results.zip") | Out-Null
    }
}

if ($Mode -eq 'Status') {
    Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue | Select-Object TaskName, State
    if (Test-Path -LiteralPath $pointer) {
        $JobDirectory = (Get-Content -LiteralPath $pointer -Raw).Trim()
        if (Test-Path -LiteralPath (Join-Path $JobDirectory 'status.json')) {
            Get-Content -LiteralPath (Join-Path $JobDirectory 'status.json')
        }
        if (Test-Path -LiteralPath (Join-Path $JobDirectory 'exit_code.txt')) {
            "Final exit code: $((Get-Content -LiteralPath (Join-Path $JobDirectory 'exit_code.txt') -Raw).Trim())"
        }
        if (Test-Path -LiteralPath (Join-Path $JobDirectory 'current-stage.txt')) {
            $last = (Get-Content -LiteralPath (Join-Path $JobDirectory 'current-stage.txt') -Raw).Trim()
            "Stage logs: $last/stdout.log and $last/stderr.log"
        }
    }
    exit 0
}

if ($TrainingStamp -notmatch '^\d{8}-\d{6}$') { throw 'TrainingStamp must use yyyyMMdd-HHmmss format' }
if ($Mode -eq 'Start') {
    if ((Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue).State -eq 'Running') {
        throw "$taskName is already running"
    }
    Get-Item -LiteralPath @($python, $runner, $helper) | Out-Null
    Assert-GpuIdle
    $JobDirectory = "$root/job-$TrainingStamp"
    if (Test-Path -LiteralPath $JobDirectory) { throw "Refusing to overwrite existing job: $JobDirectory" }
    New-Item -ItemType Directory -Path $JobDirectory -Force | Out-Null
    New-Item -ItemType Directory -Path $root -Force | Out-Null
    Set-Content -LiteralPath $pointer -Value $JobDirectory -Encoding utf8
    $engine = (Get-Process -Id $PID).Path
    $arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -TrainingStamp {1}' -f $PSCommandPath, $TrainingStamp
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
    $action = New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $taskName
    "Scheduled task started: $taskName ($TrainingStamp)"
    "Stage logs: $JobDirectory"
    "Final exit code: $JobDirectory/exit_code.txt"
    exit 0
}

$JobDirectory = "$root/job-$TrainingStamp"
if (!(Test-Path -LiteralPath $JobDirectory -PathType Container)) { throw "Missing job directory: $JobDirectory" }
$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$env:PYTHONIOENCODING = 'utf-8'
$mutex = [Threading.Mutex]::new($false, 'Local\MMD-R5A-GPU')
$ownsMutex = $false
$awake = $false
$finalCode = 1
try {
    Set-Content -LiteralPath (Join-Path $JobDirectory 'current-stage.txt') -Value "$JobDirectory/preflight" -Encoding utf8
    Invoke-Stage 'preflight' @('preflight', '--stamp', $TrainingStamp, '--output', "$JobDirectory/plan.json")
    if (!(Test-Path -LiteralPath (Join-Path $JobDirectory 'plan.json') -PathType Leaf)) {
        throw 'Preflight exited successfully but did not write plan.json'
    }
    try { $ownsMutex = $mutex.WaitOne(0) }
    catch [Threading.AbandonedMutexException] { $ownsMutex = $true }
    if (!$ownsMutex) { throw 'Another MMD task holds the shared GPU lock' }
    Assert-GpuIdle
    Add-Type -Name Power -Namespace MmdR6Score -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint flags);
'@
    if ([MmdR6Score.Power]::SetThreadExecutionState(2147483649) -eq 0) { throw 'Failed to prevent idle sleep' }
    $awake = $true
    foreach ($checkpoint in @('P0-best', 'P0-last', 'P3-best', 'P3-last')) {
        Set-Content -LiteralPath (Join-Path $JobDirectory 'current-stage.txt') -Value "$JobDirectory/$checkpoint" -Encoding utf8
        Invoke-Stage $checkpoint @('collect', '--plan', "$JobDirectory/plan.json", '--checkpoint', $checkpoint, '--device', '0')
    }
    $mutex.ReleaseMutex()
    $ownsMutex = $false
    [void][MmdR6Score.Power]::SetThreadExecutionState(2147483648)
    $awake = $false
    Set-Content -LiteralPath (Join-Path $JobDirectory 'current-stage.txt') -Value "$JobDirectory/score" -Encoding utf8
    Invoke-Stage 'score' @('score', '--plan', "$JobDirectory/plan.json", '--output', "$JobDirectory/results")
    Assert-ScoreReport
    Write-State 'completed' 'score' "$JobDirectory/results/comparison.json"
    $finalCode = 0
} catch {
    Write-State 'failed' '' $_.Exception.Message
    $_ | Out-String | Set-Content -LiteralPath (Join-Path $JobDirectory 'job.log') -Encoding utf8
} finally {
    if ($awake) { [void][MmdR6Score.Power]::SetThreadExecutionState(2147483648) }
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
    Set-Content -LiteralPath (Join-Path $JobDirectory 'exit_code.txt') -Value $finalCode -Encoding ascii
}
exit $finalCode
