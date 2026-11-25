#Requires -Version 7.0
param(
    [Parameter(Mandatory)]
    [ValidateSet('Smoke', 'Train', 'Status', 'Run')]
    [string] $Mode,
    [ValidateSet('P0', 'P3', 'Both')]
    [string] $Selection = 'P0',
    [ValidateSet('r1', 'r0', 'b2long')]
    [string] $Source = 'r1',
    [ValidateSet('Smoke', 'Train')]
    [string] $Kind,
    [string] $Stamp,
    [string] $JobDirectory,
    [switch] $Pipeline
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$repo = $PSScriptRoot
$taskName = if ($Mode -eq 'Run' -and $Pipeline) { 'MMD-R5A-R6' } else { 'MMD-R6-GPU' }
$pythonPath = 'C:\Users\96451\.conda\envs\fusion\python.exe'
$dataset = 'datasets/Train2000'
$manifest = 'runs/val/mmd-r5a-split.json'
$config = 'mmd_r6_experiments.json'
$runner = 'r6_train.py'
$jobRoot = 'runs/val/mmd-r6-jobs'
$jobPointer = Join-Path $jobRoot 'current-job.txt'
$stopFile = 'runs/val/mmd-r6.stop'
$experiments = if ($Selection -eq 'Both') { @('P0', 'P3') } else { @($Selection) }

. (Join-Path $PSScriptRoot 'r5a_windows_process.ps1')
Set-Location -LiteralPath $repo

function Get-Stamp { Get-Date -Format 'yyyyMMdd-HHmmss' }

function Assert-Inputs {
    Get-Item -LiteralPath @($pythonPath, $runner, $dataset, $manifest, $config, 'r5a_windows_process.ps1') | Out-Null
}

function Assert-GpuIdle {
    $activeTasks = @(Get-ScheduledTask | Where-Object {
        $_.State -eq 'Running' -and $_.TaskName -ne $taskName -and
        ($_.TaskName -like 'MMD-*' -or $_.TaskName -like 'R3-*')
    })
    $compute = @(Invoke-R5ANvidiaQuery '--query-compute-apps=pid')
    $gpuPids = @($compute | Where-Object { $_ -match '^\s*\d+\s*$' } | ForEach-Object { [int]$_ })
    $busy = @(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object {
        $_.Id -in $gpuPids -and $_.ProcessName -match '^python(w|\d+(\.\d+)*)?$'
    })
    if ($activeTasks.Count -or $busy.Count) {
        throw "MMD GPU workload active. Tasks: $($activeTasks.TaskName -join ', '); GPU Python PIDs: $($busy.Id -join ', ')"
    }
}

function Get-RunSlug([string]$Id, [string]$Kind, [string]$Stamp) {
    if ($Kind -eq 'Smoke') { return "mmd-r6-$($Id.ToLowerInvariant())-smoke-$Stamp" }
    return "mmd-r6-$($Id.ToLowerInvariant())-$Stamp"
}

function Assert-MatchingSmoke([string]$Id, [string]$SmokeStamp) {
    $manifestHash = (Get-FileHash -LiteralPath $manifest -Algorithm SHA256).Hash.ToLowerInvariant()
    $configHash = (Get-FileHash -LiteralPath $config -Algorithm SHA256).Hash.ToLowerInvariant()
    $filter = if ($SmokeStamp) { Get-RunSlug $Id 'Smoke' $SmokeStamp } else { "mmd-r6-$($Id.ToLowerInvariant())-smoke-*" }
    $dirs = @(Get-ChildItem -LiteralPath 'runs/rgbdt' -Directory -Filter $filter -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending)
    foreach ($dir in $dirs) {
        $markerPath = Join-Path $dir.FullName 'r6_smoke.json'
        if (!(Test-Path -LiteralPath $markerPath)) { continue }
        try { $marker = Get-Content -LiteralPath $markerPath -Raw | ConvertFrom-Json -ErrorAction Stop }
        catch { continue }
        if ($marker.experiment -eq $Id -and $marker.source -eq $Source -and
            $marker.split_sha256 -eq $manifestHash -and $marker.config_sha256 -eq $configHash -and
            $marker.completed_epochs -eq 1) { return }
    }
    throw "No current one-epoch R6 Smoke marker matches $Id, source $Source, config, and selected split. Run Smoke after finalizing code and split."
}

function Invoke-R6Stage([string]$Id, [string]$Kind, [string]$Stamp) {
    $slug = Get-RunSlug $Id $Kind $Stamp
    $logDir = "$jobLogs/$Id"
    $runDir = Join-Path 'runs/rgbdt' $slug
    if (Test-Path -LiteralPath $runDir) { throw "Refusing to overwrite existing R6 output: $runDir" }
    if (Test-Path -LiteralPath $logDir) { throw "Refusing to overwrite existing R6 logs: $logDir" }
    New-Item -ItemType Directory -Path $logDir -ErrorAction Stop | Out-Null
    Set-Content -LiteralPath "$jobLogs/current-stage.txt" -Value $logDir -Encoding utf8
    $pythonArgs = @($runner, '--experiment', $Id, '--dataset', $dataset, '--manifest', $manifest,
        '--source', $Source, '--name', $slug, '--stop-file', $stopFile)
    if ($Kind -eq 'Smoke') { $pythonArgs += @('--smoke-fit-epochs', '1') }
    $result = Invoke-R5AChildProcess -PythonPath $pythonPath -PythonArgs $pythonArgs -WorkingDirectory $repo `
        -StdoutPath (Join-Path $logDir 'stdout.log') -StderrPath (Join-Path $logDir 'stderr.log') -PollSeconds 30
    $result | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $logDir 'process.json') -Encoding utf8
    Set-Content -LiteralPath (Join-Path $logDir 'exit_code.txt') -Value $result.Code -Encoding Ascii
    if (!$result.CleanupOk) { throw "Child process cleanup failed; see $logDir" }
    if ($result.Code -ne 0) { return [int]$result.Code }
    $markerName = if ($Kind -eq 'Smoke') { 'r6_smoke.json' } else { 'r6_complete.json' }
    $markerPath = Join-Path (Join-Path 'runs/rgbdt' $slug) $markerName
    if (!(Test-Path -LiteralPath $markerPath)) { throw "Trainer exited successfully but did not write $markerPath" }
    $marker = Get-Content -LiteralPath $markerPath -Raw | ConvertFrom-Json
    $expectedEpochs = if ($Kind -eq 'Smoke') { 1 } else { 20 }
    $manifestHash = (Get-FileHash -LiteralPath $manifest -Algorithm SHA256).Hash.ToLowerInvariant()
    $configHash = (Get-FileHash -LiteralPath $config -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($marker.experiment -ne $Id -or $marker.source -ne $Source -or
        $marker.split_sha256 -ne $manifestHash -or $marker.config_sha256 -ne $configHash -or
        $marker.completed_epochs -ne $expectedEpochs) {
        throw "R6 marker does not match expected $Kind provenance or epoch count: $markerPath"
    }
    return [int]$result.Code
}

if ($Mode -eq 'Status') {
    $scheduled = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if (!$scheduled) { Write-Output "Task not registered: $taskName"; exit 0 }
    Write-Output "Task: $taskName; state: $($scheduled.State)"
    if (!(Test-Path -LiteralPath $jobPointer)) { exit 0 }
    $jobLogs = (Get-Content -LiteralPath $jobPointer -Raw).Trim()
    if (Test-Path -LiteralPath "$jobLogs/current-stage.txt") {
        $last = (Get-Content -LiteralPath "$jobLogs/current-stage.txt" -Raw).Trim()
        Write-Output "Logs: $last/stdout.log and $last/stderr.log"
    }
    if (Test-Path -LiteralPath (Join-Path $jobLogs 'exit_code.txt')) {
        Write-Output "Final exit code: $((Get-Content -LiteralPath (Join-Path $jobLogs 'exit_code.txt') -Raw).Trim())"
    }
    exit 0
}

Assert-Inputs
if ($Mode -in @('Smoke', 'Train')) {
    Assert-GpuIdle
    if ($Mode -eq 'Train') { foreach ($id in $experiments) { Assert-MatchingSmoke $id } }
    $scheduled = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($scheduled -and $scheduled.State -eq 'Running') { throw "R6 task is already running: $taskName" }
    $stamp = Get-Stamp
    $jobLogs = "$jobRoot/job-$stamp"
    New-Item -ItemType Directory -Path $jobLogs | Out-Null
    if ($Mode -eq 'Train') {
        $existingRuns = @($experiments | ForEach-Object { Join-Path 'runs/rgbdt' (Get-RunSlug $_ 'Train' $stamp) } |
            Where-Object { Test-Path -LiteralPath $_ })
        if ($existingRuns.Count) { throw "Refusing to overwrite existing R6 run output: $($existingRuns -join ', ')" }
    }
    $engine = (Get-Process -Id $PID).Path
    $arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -Selection {1} -Source {2} -Kind {3} -Stamp {4}' -f $PSCommandPath, $Selection, $Source, $Mode, $stamp
    $action = New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Set-Content -LiteralPath $jobPointer -Value $jobLogs -Encoding utf8
    Start-ScheduledTask -TaskName $taskName
    Write-Output "Scheduled task started: $taskName ($Mode; $($experiments -join ', '))"
    Write-Output "Status logs: $jobLogs; final exit code: $jobLogs/exit_code.txt"
    foreach ($id in $experiments) { Write-Output "Run: runs/rgbdt/$(Get-RunSlug $id $Mode $stamp)" }
    exit 0
}

if ($Mode -eq 'Run') {
    $kindArg = $Kind
    $stampArg = $Stamp
    if ($kindArg -notin @('Smoke', 'Train') -or !$stampArg) { throw 'Internal Run requires a scheduled Smoke or Train selection and timestamp.' }
    $jobLogs = if ($Pipeline) { $JobDirectory } else { "$jobRoot/job-$stampArg" }
    if (!(Test-Path -LiteralPath $jobLogs)) { throw "Missing R6 job directory: $jobLogs" }
    $mutex = [Threading.Mutex]::new($false, 'Local\MMD-R5A-GPU')
    $ownsMutex = $false
    $awake = $false
    $finalCode = 1
    try {
        try { $ownsMutex = $mutex.WaitOne(0) }
        catch [Threading.AbandonedMutexException] { $ownsMutex = $true }
        if (!$ownsMutex) { throw 'Another R5-A/R6 GPU workload holds the shared GPU lock.' }
        Assert-GpuIdle
        if ($kindArg -eq 'Train') {
            $smokeStamp = if ($Pipeline) { $stampArg }
            foreach ($id in $experiments) { Assert-MatchingSmoke $id $smokeStamp }
        }
        Add-Type -Name Power -Namespace MmdR6 -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint flags);
'@
        if ([MmdR6.Power]::SetThreadExecutionState(2147483649) -eq 0) { throw 'Failed to prevent idle sleep' }
        $awake = $true
        $finalCode = 0
        foreach ($id in $experiments) {
            $code = Invoke-R6Stage $id $kindArg $stampArg
            if ($code -ne 0) { $finalCode = $code; break }
        }
    } catch {
        $detail = $_.Exception.Message
        Set-Content -LiteralPath (Join-Path $jobLogs 'failure.txt') -Value $detail -Encoding utf8
        Write-Output "R6 job failed: $detail"
        $finalCode = 1
    } finally {
        Set-Content -LiteralPath (Join-Path $jobLogs 'exit_code.txt') -Value $finalCode -Encoding Ascii
        if ($awake) { [void][MmdR6.Power]::SetThreadExecutionState(2147483648) }
        if ($ownsMutex) { $mutex.ReleaseMutex() }
        $mutex.Dispose()
    }
    Write-Output "Final exit code: $finalCode"
    exit $finalCode
}
