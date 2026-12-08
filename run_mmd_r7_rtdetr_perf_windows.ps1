# Detached, adaptive RT-DETR training-throughput comparisons.
# Runs one configuration at a time under the shared MMD GPU lock.
#Requires -Version 7.0
param(
    [Parameter(Mandatory)][ValidateSet('Start','Run','Status','Stop')][string]$Mode,
    [string]$JobId,
    [string]$JobDirectory,
    [switch]$Amp,
    [string]$OnlyCases
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
. (Join-Path $PSScriptRoot 'r5a_windows_queue.ps1')
. (Join-Path $PSScriptRoot 'r5a_windows_process.ps1')

$repo = $PSScriptRoot
$pythonPath = 'C:\Users\96451\.conda\envs\fusion\python.exe'
$runner = 'r7_rtdetr_perf.py'
$jobRoot = 'runs/val/mmd-r7-rtdetr-perf'
$pointer = Join-Path $jobRoot 'current-job.txt'
$taskName = 'MMD-R7-RTDETR-Perf'
$activeCase = $null
Set-Location -LiteralPath $repo

function Publish-Status([string]$State, [string]$Detail = '') {
    [ordered]@{
        updated_utc = [DateTime]::UtcNow.ToString('o')
        job_id = $JobId
        state = $State
        detail = $Detail
        logs = $JobDirectory
        comparison = Join-Path $JobDirectory 'comparison.json'
        active_case = $activeCase
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $JobDirectory 'status.json') -Encoding utf8
}

function Assert-GpuIdle {
    $tasks = @(Get-ScheduledTask | Where-Object {
        $_.State -eq 'Running' -and $_.TaskName -like 'MMD-*' -and $_.TaskName -ne $taskName
    })
    $gpuPids = @(Invoke-R5ANvidiaQuery '--query-compute-apps=pid' | Where-Object {
        $_ -match '^\s*\d+\s*$'
    } | ForEach-Object { [int]$_ })
    $gpuPython = @(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object { $_.Id -in $gpuPids })
    if ($tasks.Count -or $gpuPython.Count) {
        throw "MMD GPU workload active. Tasks: $($tasks.TaskName -join ', '); GPU Python PIDs: $($gpuPython.Id -join ', ')"
    }
}

function Get-TelemetrySnapshot {
    $health = Get-R5AResourceHealth -WorkingDirectory $repo
    $gpu = @()
    try {
        $gpu = @(Invoke-R5ANvidiaQuery '--query-gpu=timestamp,memory.used,memory.total,power.draw,temperature.gpu,utilization.gpu,clocks.gr' 5)
    } catch { $gpu = @($_.Exception.Message) }
    $cpu = $null
    try {
        $cpuRows = @(Get-CimInstance -ClassName Win32_Processor -OperationTimeoutSec 5 -ErrorAction Stop)
        if ($cpuRows.Count) { $cpu = [Math]::Round(($cpuRows | Measure-Object -Property LoadPercentage -Average).Average, 1) }
    } catch { }
    return [pscustomobject]@{
        sampled_utc = $health.sampled_utc
        commit_used_mib = $health.commit_used_mib
        commit_limit_mib = $health.commit_limit_mib
        commit_percent = $health.commit_percent
        gpu_memory_used_mib = $health.gpu_used_mib
        gpu_memory_free_mib = $health.gpu_free_mib
        cpu_load_percent = $cpu
        nvidia_snapshot = ($gpu -join '; ')
    }
}

function Invoke-PerfProcess([string]$LogDirectory, [int]$Batch, [int]$ImageSize) {
    New-Item -ItemType Directory -Path $LogDirectory -Force | Out-Null
    $resultPath = Join-Path $LogDirectory 'result.json'
    $suffix = if ($Amp) { '-amp' } else { '' }
    $runName = "r7rtperf-$JobId-$ImageSize-b$Batch$suffix"
    $arguments = @($runner, 'run', '--name', $runName, '--batch', [string]$Batch,
        '--imgsz', [string]$ImageSize, '--workers', '2', '--stop-file', (Join-Path $JobDirectory 'stop.requested'),
        '--output', $resultPath)
    if ($Amp) { $arguments += '--amp' }
    $process = Invoke-R5AChildProcess -PythonPath $pythonPath -PythonArgs $arguments `
        -WorkingDirectory $repo -StdoutPath (Join-Path $LogDirectory 'stdout.log') `
        -StderrPath (Join-Path $LogDirectory 'stderr.log') -PollSeconds 2 -OnPoll {
            Get-TelemetrySnapshot | Export-Csv -LiteralPath (Join-Path $LogDirectory 'telemetry.csv') `
                -NoTypeInformation -Append
        }
    $process | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $LogDirectory 'process.json') -Encoding utf8
    Set-Content -LiteralPath (Join-Path $LogDirectory 'exit_code.txt') -Value $process.Code -Encoding Ascii
    if (!$process.CleanupOk) { throw "Owned perf process tree did not exit cleanly: $LogDirectory" }
    $result = $null
    if (Test-Path -LiteralPath $resultPath) { $result = Get-Content -LiteralPath $resultPath -Raw | ConvertFrom-Json }
    $evidence = @(Get-Content -LiteralPath (Join-Path $LogDirectory 'stdout.log') -Tail 200 -ErrorAction SilentlyContinue) +
        @(Get-Content -LiteralPath (Join-Path $LogDirectory 'stderr.log') -Tail 200 -ErrorAction SilentlyContinue)
    return @{
        Code = $process.Code
        EvidenceText = ($evidence -join "`n")
        Complete = ($process.Code -eq 0 -and $null -ne $result)
        CleanupOk = $process.CleanupOk
        LogDir = $LogDirectory
        FailedEpoch = $null
        RollingEpochSeconds = 0
        PerfResult = $result
    }
}

function Get-PeakGpuMemoryMiB([string]$LogDirectory, $PerfResult) {
    $telemetry = Join-Path $LogDirectory 'telemetry.csv'
    if (Test-Path -LiteralPath $telemetry) {
        $values = @(Import-Csv -LiteralPath $telemetry | ForEach-Object {
            $value = 0.0
            if ([double]::TryParse($_.gpu_memory_used_mib, [ref]$value)) { $value }
        })
        if ($values.Count) { return [double](($values | Measure-Object -Maximum).Maximum) }
    }
    return $null
}

function Publish-Comparison($Cases, [string]$State, [string]$Detail = '') {
    [ordered]@{
        updated_utc = [DateTime]::UtcNow.ToString('o')
        job_id = $JobId
        state = $State
        detail = $Detail
        protocol = 'r7-rtdetr-training-perf-v1; 32 cold + 64 measured train iterations; FP32; nbs=16 accumulation; workers=2'
        cases = $Cases.ToArray()
    } | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $JobDirectory 'comparison.json') -Encoding utf8
}

if ($Mode -eq 'Status') {
    if (!$JobId -and (Test-Path -LiteralPath $pointer)) { $JobDirectory = (Get-Content -LiteralPath $pointer -Raw).Trim() }
    if (!$JobDirectory -and $JobId) { $JobDirectory = Join-Path $jobRoot "job-$JobId" }
    if (!$JobDirectory -or !(Test-Path -LiteralPath $JobDirectory)) { Write-Output 'No RT-DETR perf job found.'; exit 0 }
    Get-Content -LiteralPath (Join-Path $JobDirectory 'status.json') -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath (Join-Path $JobDirectory 'exit_code.txt')) {
        Write-Output "Final exit code: $((Get-Content -LiteralPath (Join-Path $JobDirectory 'exit_code.txt') -Raw).Trim())"
    }
    Write-Output "Logs: $JobDirectory"
    exit 0
}
if ($Mode -eq 'Stop') {
    if (!$JobId) { throw 'Stop requires -JobId from the Start output.' }
    $JobDirectory = Join-Path $jobRoot "job-$JobId"
    if (!(Test-Path -LiteralPath $JobDirectory)) { throw "Unknown perf job: $JobId" }
    Set-Content -LiteralPath (Join-Path $JobDirectory 'stop.requested') -Value 'stop' -Encoding ascii
    Write-Output "Cooperative stop requested: $JobDirectory/stop.requested"
    exit 0
}
function Assert-DiskSpace {
    $root = [IO.Path]::GetPathRoot((Resolve-Path -LiteralPath $repo).Path)
    $driveId = $root.TrimEnd('\')
    $disk = Get-CimInstance -ClassName Win32_LogicalDisk -Filter ("DeviceID='{0}'" -f $driveId) -ErrorAction Stop
    if (!$disk -or $disk.FreeSpace -lt 5GB) { throw 'RT-DETR perf queue requires at least 5 GiB free on the repository drive.' }
}

if ($Mode -eq 'Start') {
    Assert-DiskSpace
    Get-Item -LiteralPath @($pythonPath, $runner, 'r5a_windows_queue.ps1', 'r5a_windows_process.ps1') | Out-Null
    Assert-GpuIdle
    $scheduled = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($scheduled -and $scheduled.State -eq 'Running') { throw "Perf task already running: $taskName" }
    $JobId = Get-Date -Format 'yyyyMMdd-HHmmss'
    $JobDirectory = Join-Path $jobRoot "job-$JobId"
    New-Item -ItemType Directory -Path $JobDirectory -ErrorAction Stop | Out-Null
    $engine = (Get-Process -Id $PID).Path
    $arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -JobId {1} -JobDirectory "{2}"' -f $PSCommandPath, $JobId, $JobDirectory
    if ($Amp) { $arguments += ' -Amp' }
    if ($OnlyCases) { $arguments += (' -OnlyCases "{0}"' -f $OnlyCases) }
    $action = New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Set-Content -LiteralPath $pointer -Value $JobDirectory -Encoding utf8
    Start-ScheduledTask -TaskName $taskName
    Write-Output "Scheduled task started: $taskName"
    Write-Output "Job ID: $JobId; logs: $JobDirectory; final exit code: $JobDirectory/exit_code.txt"
    exit 0
}
if ($Mode -ne 'Run' -or !$JobId -or !$JobDirectory) { throw 'Run requires -JobId and -JobDirectory.' }

$stopPath = Join-Path $JobDirectory 'stop.requested'
$mutex = [Threading.Mutex]::new($false, 'Local\MMD-R5A-GPU')
$ownsMutex = $false
$awake = $false
$finalCode = 1
$finalDetail = ''
$cases = [Collections.Generic.List[object]]::new()
$baseline = $null
try {
    try { $ownsMutex = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $ownsMutex = $true }
    if (!$ownsMutex) { throw 'Another MMD GPU workload holds the shared GPU lock.' }
    Get-Item -LiteralPath @($pythonPath, $runner) | Out-Null
    Assert-GpuIdle
    Assert-DiskSpace
    $baseline = Get-R5AResourceHealth -WorkingDirectory $repo
    if (!$baseline.Ok) { throw "Unhealthy starting resource baseline: $($baseline.Reason)" }
    Publish-Comparison $cases 'running' 'Detached perf queue acquired the shared GPU lock.'
    Publish-Status 'running' 'Detached perf queue acquired the shared GPU lock.'
    Add-Type -Name Power -Namespace MmdR7RTPerf `
        -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if ([MmdR7RTPerf.Power]::SetThreadExecutionState(2147483649) -eq 0) { throw 'Failed to prevent idle sleep.' }
    $awake = $true

    $first640 = $null
    $previousHighResolutionRisk = $false
    $configurations = @(
        [pscustomobject]@{ ImgSize = 640; Batch = 2; Gate = 'always' },
        [pscustomobject]@{ ImgSize = 640; Batch = 4; Gate = 'b4-if-640b2-peak-lt-4500' },
        [pscustomobject]@{ ImgSize = 800; Batch = 2; Gate = 'unless-prior-high-resolution-risk' },
        [pscustomobject]@{ ImgSize = 960; Batch = 2; Gate = 'unless-prior-high-resolution-risk' },
        [pscustomobject]@{ ImgSize = 1024; Batch = 2; Gate = 'unless-prior-high-resolution-risk' }
    )

    if ($OnlyCases) {
        # PowerShell variables are case-insensitive: never name a script parameter $Cases (clashes with the $cases result list).
        $wanted = @($OnlyCases -split ',')
        $configurations = @($configurations | Where-Object { "img$($_.ImgSize)-b$($_.Batch)" -in $wanted })
        if (!$configurations.Count) { throw "No configuration matches -OnlyCases $OnlyCases" }
    }
    $caseSuffix = if ($Amp) { '-amp' } else { '' }
    foreach ($configuration in $configurations) {
        if (Test-Path -LiteralPath $stopPath) { $finalCode = 75; $finalDetail = 'Stop requested before next configuration.'; break }
        $skipReason = $null
        if ($configuration.Gate -eq 'b4-if-640b2-peak-lt-4500') {
            if ($OnlyCases -and !$first640) {
                # Explicit -OnlyCases selection without a 640/b2 baseline in this job: run the requested case.
            } elseif (!$first640 -or $first640.State -ne 'SUCCESS' -or $null -eq $first640.RiskPeakMiB -or $first640.RiskPeakMiB -ge 4500) {
                $skipReason = '640 batch 4 skipped because successful 640 batch 2 peak memory was not below 4500 MiB.'
            }
        }
        if ($configuration.Gate -eq 'unless-prior-high-resolution-risk' -and $previousHighResolutionRisk) {
            $skipReason = 'Skipped after an earlier high-resolution OOM or peak memory above 7000 MiB.'
        }
        $caseId = "img$($configuration.ImgSize)-b$($configuration.Batch)$caseSuffix"
        if ($skipReason) {
            $cases.Add([ordered]@{ Id = $caseId; ImageSize = $configuration.ImgSize; Batch = $configuration.Batch; State = 'SKIPPED'; Reason = $skipReason })
            Publish-Comparison $cases 'running'
            continue
        }

        $activeCase = $caseId
        Publish-Status 'running' "Starting $caseId; completed $($cases.Count) configuration(s)."
        $caseLog = Join-Path $JobDirectory $caseId
        $queue = Invoke-R5AQueue -Experiments @($caseId) -Estimates @{ $caseId = 1.0 } -ExpectedEpochs 1 `
            -Clock { [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() } -ShouldStop { Test-Path -LiteralPath $stopPath } `
            -Publish { param($snapshot) $snapshot | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $JobDirectory "$caseId-queue.json") -Encoding utf8
                Publish-Status 'running' "Running $caseId; completed $($cases.Count) configuration(s)." } `
            -Run {
                param($id, $attempt, $checkpoint)
                $run = Invoke-PerfProcess $caseLog $configuration.Batch $configuration.ImgSize
                return @{
                    Code = $run.Code; EvidenceText = $run.EvidenceText; Complete = $run.Complete
                    CleanupOk = $run.CleanupOk; LogDir = $run.LogDir; FailedEpoch = $null
                    RollingEpochSeconds = 0; PerfResult = $run.PerfResult
                }
            } -Health {
                param($id, $failure)
                $probe = $failure.Classification -in @('CUDA_OOM', 'NATIVE_CRASH', 'GPU_UNAVAILABLE')
                $health = Wait-R5AResourceRecovery -PythonPath $pythonPath -WorkingDirectory $repo `
                    -Baseline $baseline -CudaProbe:$probe -LogDirectory $caseLog `
                    -ShouldStop { Test-Path -LiteralPath $stopPath }
                $health | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $caseLog 'health.json') -Encoding utf8
                return $health
            } -Inspect {
                param($id, $attempt)
                return @{ Valid = $false; CompletedEpochs = 0; Path = $null; Reason = 'Perf samples have no resumable trainer checkpoint.' }
            }

        $row = $queue.Experiments[$caseId]
        $attempt = if ($row.Attempts.Count) { $row.Attempts[0] } else { $null }
        $perfResult = if (Test-Path -LiteralPath (Join-Path $caseLog 'result.json')) {
            Get-Content -LiteralPath (Join-Path $caseLog 'result.json') -Raw | ConvertFrom-Json
        } else { $null }
        $peak = Get-PeakGpuMemoryMiB $caseLog $perfResult
        $riskPeak = if ($perfResult) { [Math]::Max([double]$peak, [double]$perfResult.peak_reserved_mib) } else { $peak }
        $case = [ordered]@{
            Id = $caseId; ImageSize = $configuration.ImgSize; Batch = $configuration.Batch; Workers = 2
            Accumulate = if ($perfResult) { $perfResult.accumulate } else { 16 / $configuration.Batch }
            EffectiveBatch = if ($perfResult) { $perfResult.effective_batch } else { 16 }
            ImagesPerSecond = if ($perfResult) { $perfResult.images_per_second } else { $null }
            Estimated100EpochTrainHours = if ($perfResult) { $perfResult.estimated_100ep_train_hours } else { $null }
            PeakReservedMiB = if ($perfResult) { $perfResult.peak_reserved_mib } else { $peak }
            PeakAllocatedMiB = if ($perfResult) { $perfResult.peak_allocated_mib } else { $null }
            State = $row.State; Reason = $row.Reason; PeakGpuMemoryMiB = $peak
            RiskPeakMiB = $riskPeak
            ExitCode = if ($attempt) { $attempt.Code } else { $null }
            Classification = if ($attempt) { $attempt.Classification } else { $null }
            PerfResult = $perfResult; Logs = $caseLog; Health = if ($attempt) { $attempt.Health } else { $null }
        }
        $cases.Add($case)
        $activeCase = $null
        Publish-Comparison $cases 'running'

        if ($configuration.ImgSize -eq 640 -and $configuration.Batch -eq 2) { $first640 = $case }
        if ($configuration.ImgSize -ge 800 -and (
            $case.State -ne 'SUCCESS' -and $case.Classification -eq 'CUDA_OOM' -or
            $null -ne $riskPeak -and $riskPeak -gt 7000
        )) { $previousHighResolutionRisk = $true }
        if ($queue.Code -eq 75) { $finalCode = 75; $finalDetail = $queue.Reason; break }
        if ($queue.Code -eq 80) { $finalCode = 80; $finalDetail = $queue.Reason; break }
    }
    if ($finalCode -eq 1) {
        $finalCode = if ($cases | Where-Object State -eq 'SUCCESS') { 0 } else { 1 }
        if (!$finalDetail) { $finalDetail = if ($finalCode -eq 0) { 'Perf comparison finished.' } else { 'No perf configuration completed successfully.' } }
    }
    $feasible = @($cases | Where-Object {
        $_.State -eq 'SUCCESS' -and $_.Batch -eq 2 -and $_.ImageSize -ge 800 -and $_.RiskPeakMiB -lt 6500
    } | Sort-Object ImageSize -Descending)
    if ($feasible.Count -and $finalCode -eq 0 -and !$Amp -and !$OnlyCases) {
        $chosen = $feasible[0]
        $size960 = $feasible | Where-Object ImageSize -eq 960 | Select-Object -First 1
        if ($chosen.ImageSize -eq 1024 -and $size960 -and $chosen.ImagesPerSecond -lt .8 * $size960.ImagesPerSecond) {
            $chosen = $size960
        }
        [ordered]@{
            schema = 'r7-rtdetr-config-v1'; batch = 2; imgsz = $chosen.ImageSize; workers = 2; epochs = 100; nbs = 16
        } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $JobDirectory 'recommended_config.json') -Encoding utf8
        [ordered]@{
            case_id = $chosen.Id; images_per_second = $chosen.ImagesPerSecond; risk_peak_mib = $chosen.RiskPeakMiB
            reason = 'Highest measured batch-2 resolution below 6500 MiB; prefer 960 when 1024 loses over 20% throughput.'
            admission = 'Requires full configured CUDA Smoke, recovery, H600 validation and candidate export before Night.'
        } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $JobDirectory 'recommendation.json') -Encoding utf8
    }
} catch {
    $activeCase = $null
    $finalDetail = $_.Exception.Message
    Set-Content -LiteralPath (Join-Path $JobDirectory 'failure.txt') -Value $finalDetail -Encoding utf8
    if ($finalCode -ne 75) { $finalCode = 1 }
} finally {
    $state = switch ($finalCode) { 0 { 'completed' } 75 { 'stopped' } 80 { 'blocked_unhealthy' } default { 'failed' } }
    Publish-Comparison $cases $state $finalDetail
    Publish-Status $state $finalDetail
    Set-Content -LiteralPath (Join-Path $JobDirectory 'exit_code.txt') -Value $finalCode -Encoding Ascii
    if ($awake) { [void][MmdR7RTPerf.Power]::SetThreadExecutionState(2147483648) }
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
Write-Output "Final exit code: $finalCode"
exit $finalCode
