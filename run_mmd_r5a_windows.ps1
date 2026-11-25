#Requires -Version 7.0
param(
    [Parameter(Mandatory)]
    [ValidateSet('Preflight', 'Smoke', 'SmokeSerial', 'TrainSerial', 'Status', 'Stop', 'RunSmoke', 'RunSmokeSerial', 'RunTrainSerial')]
    [string] $Mode,
    [ValidateSet('A0', 'A1', 'A2', 'A3', 'A4', 'A5')]
    [string] $Experiment = 'A0',
    [ValidateRange(1, 59)]
    [int] $SmokeEpochs = 1,
    [string] $EstimateHours,
    [string] $EstimateBase64,
    [string] $JobLogDirectory
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
. (Join-Path $PSScriptRoot 'r5a_windows_queue.ps1')
. (Join-Path $PSScriptRoot 'r5a_windows_process.ps1')
$repo = $PSScriptRoot
$taskName = 'MMD-R5A-Serial'
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$fusion = 'C:\Users\96451\.conda\envs\fusion'
$pythonPath = Join-Path $fusion 'python.exe'
$dataset = 'datasets/Train2000'
$weights = 'weights/pretrained/yolo11s.pt'
$manifest = 'runs/val/mmd-r5a-split.json'
$config = 'mmd_r5a_experiments.json'
$runner = 'r5a_train.py'
$jobLogs = 'runs/val/mmd-r5a-job-logs'
$jobLogPointer = 'runs/val/mmd-r5a-job-current.txt'
$stopFile = 'runs/val/mmd-r5a.stop'
$smokeSeconds = @{ A0 = 86.8; A1 = 127.8; A2 = 212.1; A3 = 167.7; A4 = 250.8; A5 = 86.8 }
$smokeExperiments = @('A0', 'A1', 'A2', 'A3', 'A4')
$formalExperiments = @('A0', 'A1', 'A5', 'A3', 'A4', 'A2')
$sourceFiles = @($runner, $config, 'r5a_windows_queue.ps1', 'r5a_windows_process.ps1', 'r5a_scene_split.py', 'train_bt.py', 'r5a_p2.py',
    'ultralytics/cfg/models/multimodal/rgb-p2-yolo11.yaml',
    'ultralytics/data/multimodal.py', 'ultralytics/data/dataset.py', 'ultralytics/data/build.py',
    'ultralytics/data/loaders.py', 'ultralytics/utils/tal.py')

Set-Location -LiteralPath $repo
if ($JobLogDirectory) { $jobLogs = $JobLogDirectory }
elseif ($Mode -eq 'Status' -and (Test-Path -LiteralPath $jobLogPointer)) {
    $jobLogs = (Get-Content -LiteralPath $jobLogPointer -Raw).Trim()
}

function Get-RunSlug([string] $Id) {
    return "mmd-r5a-$($Id.ToLowerInvariant())"
}

function Assert-GpuIdle {
    $activeTasks = @(Get-ScheduledTask | Where-Object {
        $_.State -eq 'Running' -and $_.TaskName -notin @($taskName, 'MMD-R5A-Score') -and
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

function Assert-Inputs {
    Get-Item -LiteralPath (@($conda, $dataset, $weights, $manifest, $config) + $sourceFiles) | Out-Null
}

function Assert-SmokePassed([string]$Id) {
    $expectedManifest = (Get-FileHash -LiteralPath $manifest -Algorithm SHA256).Hash.ToLowerInvariant()
    $expectedConfig = (Get-FileHash -LiteralPath $config -Algorithm SHA256).Hash.ToLowerInvariant()
    $smokeDirs = @(Get-ChildItem -LiteralPath 'runs/rgbdt' -Directory -Filter "mmd-r5a-$($Id.ToLowerInvariant())-smoke-*" |
        Sort-Object LastWriteTime -Descending)
    foreach ($directory in $smokeDirs) {
        $markerPath = Join-Path $directory.FullName 'r5a_smoke.json'
        if (!(Test-Path -LiteralPath $markerPath)) { continue }
        $marker = Get-Content -LiteralPath $markerPath -Raw | ConvertFrom-Json
        if ($marker.experiment -eq $Id -and $marker.manifest_sha256 -eq $expectedManifest -and
            $marker.config_sha256 -eq $expectedConfig -and $marker.completed_epochs -ge 1) { return }
    }
    throw "No matching current one-epoch Smoke marker found for $Id. Run Smoke after code, config, and split are finalized."
}

function Get-R5AEpochTiming([string] $Slug) {
    $path = "runs/rgbdt/$Slug/r5a_epochs.jsonl"
    if (!(Test-Path -LiteralPath $path)) { return }
    $rows = @(Get-Content -LiteralPath $path -Tail 10 | ForEach-Object {
        ConvertFrom-Json -InputObject $_ -ErrorAction SilentlyContinue
    } | Where-Object { $_.fit_epoch_seconds -gt 0 })
    if ($rows.Count) {
        $mean = ($rows | Measure-Object fit_epoch_seconds -Average).Average
        return @{ Seconds = $mean; Epoch = $rows[-1].epoch; Samples = $rows.Count }
    }
}

function Invoke-R5A([string] $Id, [string] $Kind,
                    [int] $Attempt = 0, [string] $Checkpoint) {
    $slug = Get-RunSlug $Id
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    if ($Kind -in @('Smoke', 'SmokeSerial')) { $slug += "-smoke-$stamp" }
    $logKind = if ($Kind -in @('Smoke', 'SmokeSerial')) { 'smoke' } else { $Kind.ToLowerInvariant() }
    $logDir = "runs/val/mmd-r5a-$($Id.ToLowerInvariant())-$logKind-$stamp-logs"
    if ($Attempt) { $logDir = $logDir -replace '-logs$', '-recovery-logs' }
    if (Test-Path -LiteralPath $logDir) { throw "Refusing to overwrite logs: $logDir" }
    New-Item -ItemType Directory -Path $logDir | Out-Null
    $script:currentSlug = $slug
    $script:currentStageStartedUtc = [DateTime]::UtcNow
    $script:currentStageLogDir = $logDir
    if ($null -ne $script:stageLogDirs) { $script:stageLogDirs.Add($logDir) }
    $pythonArgs = @($runner, '--experiment', $Id, '--manifest', $manifest, '--dataset', $dataset,
        '--weights', $weights, '--name', $slug)
    if ($Kind -eq 'Preflight') { $pythonArgs += '--preflight' }
    if ($Kind -in @('Smoke', 'SmokeSerial')) {
        $pythonArgs += @('--smoke-fit-epochs', [string]$SmokeEpochs, '--stop-file', $stopFile)
    }
    if ($Kind -eq 'TrainSerial') {
        $pythonArgs += @('--stop-file', $stopFile)
        if ($Checkpoint) { $pythonArgs += @('--resume-checkpoint', $Checkpoint) }
    }
    if ($Kind -in @('TrainSerial', 'Preflight')) {
        if ($Kind -eq 'TrainSerial') { Write-JobState 'running' $Id }
        $stdout = Join-Path $logDir 'stdout.log'
        $stderr = Join-Path $logDir 'stderr.log'
        $result = Invoke-R5AChildProcess -PythonPath $pythonPath -PythonArgs $pythonArgs `
            -WorkingDirectory $repo -StdoutPath $stdout -StderrPath $stderr `
            -PollSeconds 30 -OnPoll {
                if ($Kind -eq 'TrainSerial') {
                    Write-JobState 'running' $Id
                    $sample = Get-R5AResourceHealth -WorkingDirectory $repo
                    [pscustomobject]@{
                        sampled_utc = $sample.sampled_utc
                        commit_used_mib = $sample.commit_used_mib
                        commit_limit_mib = $sample.commit_limit_mib
                        gpu_memory_used_mib = $sample.gpu_used_mib
                        gpu_power_w = $sample.gpu_power_w
                        gpu_temperature_c = $sample.gpu_temperature_c
                        gpu_graphics_clock_mhz = $sample.gpu_graphics_clock_mhz
                    } | Export-Csv -LiteralPath (Join-Path $logDir 'telemetry.csv') -NoTypeInformation -Append
                }
            }
        $result | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $logDir 'process.json') -Encoding utf8
        Set-Content -LiteralPath (Join-Path $logDir 'exit_code.txt') -Value $result.Code -Encoding Ascii
        if (([long]$result.Code -band 2147483648L) -ne 0 -and $result.CodeHex) {
            Set-Content -LiteralPath (Join-Path $logDir 'ntstatus.txt') -Value $result.CodeHex -Encoding Ascii
        }
        $tail = @(Get-Content -LiteralPath $stdout -Tail 100)
        $tail += @(Get-Content -LiteralPath $stderr -Tail 100)
        $epochLog = "runs/rgbdt/$slug/r5a_epochs.jsonl"
        $completed = if (Test-Path -LiteralPath $epochLog) {
            $last = Get-Content -LiteralPath $epochLog -Tail 1 | ConvertFrom-Json -ErrorAction SilentlyContinue
            $last.epoch
        }
        $failedEpoch = if ($result.Code -ne 0 -and $completed) { [Math]::Min(60, 1 + [int]$completed) }
        # The status line is the best evidence of an active epoch. Completed-epoch telemetry is only an estimate.
        if ($result.Code -ne 0) {
            $epochs = [regex]::Matches(($tail -join "`n"), '(?m)^\s*(\d{1,2})/60\s+')
            if ($epochs.Count) { $failedEpoch = [int]$epochs[$epochs.Count - 1].Groups[1].Value }
        }
        $complete = $false
        $marker = "runs/rgbdt/$slug/r5a_complete.json"
        $timing = Get-R5AEpochTiming $slug
        if ($result.Code -eq 0 -and (Test-Path -LiteralPath $marker)) {
            $completion = Get-Content -LiteralPath $marker -Raw | ConvertFrom-Json -ErrorAction SilentlyContinue
            $complete = $completion.completed_epochs -eq 60 -and $completion.experiment -eq $Id -and
                $completion.config_sha256 -eq $script:formalConfigHash -and
                $completion.manifest_sha256 -eq $script:formalManifestHash
        }
        if ($Kind -eq 'TrainSerial') {
            Add-Content -LiteralPath $jobLog -Value "[$([DateTime]::UtcNow.ToString('o'))] exit $Id code=$($result.Code) logs=$logDir"
        }
        return @{
            Code = $result.Code; EvidenceText = $tail -join "`n"; Complete = $complete; LogDir = $logDir
            CleanupOk = $result.CleanupOk; FailedEpoch = $failedEpoch
            RollingEpochSeconds = $timing.Seconds
        }
    }
    $commandArgs = ($pythonArgs | ForEach-Object { '"{0}"' -f ($_ -replace '"', '""') }) -join ' '
    $command = '/d /s /c ""{0}" run --no-capture-output -p "{1}" python -B -u {2}"' -f $conda, $fusion, $commandArgs
    $process = Start-Process -FilePath $env:ComSpec -ArgumentList $command -WorkingDirectory $repo -NoNewWindow `
        -RedirectStandardOutput (Join-Path $logDir 'stdout.log') `
        -RedirectStandardError (Join-Path $logDir 'stderr.log') -PassThru
    $telemetryPath = Join-Path $logDir 'telemetry.csv'
    while (!$process.WaitForExit(30000)) {
        if ($Kind -ne 'Preflight') {
            try {
                $memory = Get-CimInstance -ClassName Win32_PerfFormattedData_PerfOS_Memory
                $gpuText = nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu,clocks.gr,clocks.mem --format=csv,noheader,nounits 2>$null
                $gpuFields = if ($LASTEXITCODE -eq 0 -and $gpuText) { @(([string]$gpuText).Split(',') | ForEach-Object { $_.Trim() }) } else { @() }
                [pscustomobject]@{
                    sampled_utc = [DateTime]::UtcNow.ToString('o')
                    commit_used_mib = [Math]::Round($memory.CommittedBytes / 1MB, 1)
                    commit_limit_mib = [Math]::Round($memory.CommitLimit / 1MB, 1)
                    gpu_timestamp = if ($gpuFields.Count -ge 1) { $gpuFields[0] } else { '' }
                    gpu_memory_used_mib = if ($gpuFields.Count -ge 2) { $gpuFields[1] } else { '' }
                    gpu_memory_total_mib = if ($gpuFields.Count -ge 3) { $gpuFields[2] } else { '' }
                    gpu_utilization_pct = if ($gpuFields.Count -ge 4) { $gpuFields[3] } else { '' }
                    gpu_power_w = if ($gpuFields.Count -ge 5) { $gpuFields[4] } else { '' }
                    gpu_temperature_c = if ($gpuFields.Count -ge 6) { $gpuFields[5] } else { '' }
                    gpu_graphics_clock_mhz = if ($gpuFields.Count -ge 7) { $gpuFields[6] } else { '' }
                    gpu_memory_clock_mhz = if ($gpuFields.Count -ge 8) { $gpuFields[7] } else { '' }
                } | Export-Csv -LiteralPath $telemetryPath -NoTypeInformation -Append
                Write-JobState 'running' $Id
            } catch {
                Add-Content -LiteralPath (Join-Path $logDir 'telemetry_errors.log') -Value "[$([DateTime]::UtcNow.ToString('o'))] $($_.Exception.Message)"
            }
        }
    }
    $process.Refresh()
    $code = $process.ExitCode
    Set-Content -LiteralPath (Join-Path $logDir 'exit_code.txt') -Value $code -Encoding Ascii
    return @{ Code = $code; LogDir = $logDir; Slug = $slug }
}

function Write-JobState([string] $State, [string] $ExperimentId, [string] $Detail = '') {
    New-Item -ItemType Directory -Path $jobLogs -Force | Out-Null
    $currentEpoch = $null
    if ($State -eq 'running' -and $script:currentSlug) {
        $epochPath = "runs/rgbdt/$($script:currentSlug)/r5a_epochs.jsonl"
        if (Test-Path -LiteralPath $epochPath) {
            $lastEpoch = Get-Content -LiteralPath $epochPath -Tail 1
            if ($lastEpoch) {
                try { $currentEpoch = (ConvertFrom-Json -InputObject $lastEpoch).epoch } catch { $currentEpoch = $null }
            }
        }
    }
    $timing = if ($Mode -eq 'RunTrainSerial' -and $State -eq 'running' -and $script:currentSlug) {
        Get-R5AEpochTiming $script:currentSlug
    }
    $isFormal = $Mode -eq 'RunTrainSerial'
    $currentSeconds = if ($isFormal -and $State -eq 'running') {
        if ($timing) { [Math]::Max(0, (60 - $timing.Epoch) * $timing.Seconds) }
        else { $estimates[$ExperimentId] * 3600 }
    } else { 0 }
    $pendingSeconds = if ($estimates -and $script:remainingExperiments) {
        ($script:remainingExperiments | ForEach-Object { $estimates[$_] * 3600 } | Measure-Object -Sum).Sum
    } else { 0 }
    [ordered]@{
        updated_utc = [DateTime]::UtcNow.ToString('o')
        state = $State
        experiment = $ExperimentId
        remaining_queue = @($script:remainingExperiments)
        stage_logs = if ($null -ne $script:stageLogDirs) { ,($script:stageLogDirs.ToArray()) } else { ,@() }
        current_epoch = $currentEpoch
        active_log_dir = if ($State -eq 'running') { $script:currentStageLogDir } else { $null }
        elapsed_seconds = if ($State -eq 'running' -and $script:currentStageStartedUtc) {
            [Math]::Round(([DateTime]::UtcNow - $script:currentStageStartedUtc).TotalSeconds, 1)
        } else { $null }
        detail = $Detail
        rolling_epoch_seconds = $timing.Seconds
        estimated_current_remaining_seconds = if ($isFormal) { [Math]::Round($currentSeconds) }
        estimated_pending_seconds = if ($isFormal) { [Math]::Round($pendingSeconds) }
        estimated_queue_finish_utc = if ($isFormal -and $State -eq 'running') {
            [DateTimeOffset]::UtcNow.AddSeconds($currentSeconds + $pendingSeconds).ToString('o')
        }
        experiment_summary = if ($Mode -eq 'RunTrainSerial' -or (Test-Path -LiteralPath (Join-Path $jobLogs 'queue.json'))) {
            Join-Path $jobLogs 'queue.json'
        }
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $jobLogs 'status.json') -Encoding utf8
}

if ($Mode -eq 'Status') {
    $scheduled = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($null -eq $scheduled) { Write-Output "Task not registered: $taskName" }
    else { $scheduled | Select-Object TaskName, State }
    if (Test-Path -LiteralPath (Join-Path $jobLogs 'status.json')) {
        Get-Content -LiteralPath (Join-Path $jobLogs 'status.json')
    }
    if (Test-Path -LiteralPath (Join-Path $jobLogs 'exit_code.txt')) {
        Write-Output "Final exit code: $((Get-Content -LiteralPath (Join-Path $jobLogs 'exit_code.txt') -Raw).Trim())"
    }
    $summary = Join-Path $jobLogs 'queue.json'
    if (Test-Path -LiteralPath $summary) {
        (Get-Content -LiteralPath $summary -Raw | ConvertFrom-Json).Experiments.PSObject.Properties.Value |
            Select-Object Id, State, RecoveryCount, Reason | Format-Table -AutoSize
    }
    Write-Output "Stage logs: runs/val/mmd-r5a-*-logs"
    exit 0
}

if ($Mode -eq 'Stop') {
    New-Item -ItemType Directory -Path (Split-Path -Parent $stopFile) -Force | Out-Null
    Set-Content -LiteralPath $stopFile -Value 'stop requested' -Encoding utf8
    Write-Output "Cooperative stop requested. The active trainer will stop at its next supported work boundary."
    Write-Output "Stop marker: $stopFile"
    exit 0
}

if ($Mode -eq 'Preflight') {
    Assert-Inputs
    $env:YOLO_OFFLINE = 'true'
    $env:YOLO_AUTOINSTALL = 'false'
    $env:PYTHONIOENCODING = 'utf-8'
    $result = Invoke-R5A -Id $Experiment -Kind 'Preflight'
    if ($result.Code -ne 0 -or !$result.CleanupOk) { throw "R5-A preflight failed ($($result.Code)); see $($result.LogDir)" }
    Write-Output "Preflight passed for $Experiment. No GPU workload was started."
    Write-Output "stdout: $($result.LogDir)/stdout.log"
    Write-Output "stderr: $($result.LogDir)/stderr.log"
    exit 0
}

Assert-Inputs
Assert-GpuIdle

if ($Mode -eq 'Smoke') { $experiments = @($Experiment) }
if ($Mode -eq 'SmokeSerial') { $experiments = $smokeExperiments }
if ($Mode -eq 'RunTrainSerial') {
    $EstimateHours = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($EstimateBase64))
}
if ($Mode -in @('TrainSerial', 'RunTrainSerial')) {
    $estimates = @{}
    foreach ($id in $smokeSeconds.Keys) { $estimates[$id] = $smokeSeconds[$id] / 60.0 }
    if ($EstimateHours) { $estimates = ConvertFrom-Json -InputObject $EstimateHours -AsHashtable }
    $EstimateHours = $estimates | ConvertTo-Json -Compress
    $plannedFormalExperiments = $formalExperiments
    foreach ($id in $plannedFormalExperiments) {
        if (!$estimates.ContainsKey($id) -or ![double]::IsFinite([double]$estimates[$id]) -or [double]$estimates[$id] -le 0) {
            throw "Missing positive measured estimate for $id"
        }
    }
    foreach ($id in ($plannedFormalExperiments | Where-Object { $_ -ne 'A5' })) { Assert-SmokePassed $id }
    if ($plannedFormalExperiments -contains 'A5') { Assert-SmokePassed 'A0' }
    $experiments = $plannedFormalExperiments
}

if ($Mode -in @('Smoke', 'SmokeSerial', 'TrainSerial')) {
    if ((Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue).State -eq 'Running') {
        throw "R5-A task is already running: $taskName"
    }
    if (Test-Path -LiteralPath $stopFile) { Remove-Item -LiteralPath $stopFile -Force }
    $jobLogs = "runs/val/mmd-r5a-job-$(Get-Date -Format 'yyyyMMdd-HHmmss')-logs"
    Set-Content -LiteralPath $jobLogPointer -Value $jobLogs -Encoding utf8
    $engine = (Get-Process -Id $PID).Path
    $internalMode = if ($Mode -eq 'Smoke') { 'RunSmoke' } elseif ($Mode -eq 'SmokeSerial') { 'RunSmokeSerial' } else { 'RunTrainSerial' }
    $arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode {1}' -f $PSCommandPath, $internalMode
    $arguments += ' -JobLogDirectory "{0}"' -f $jobLogs
    if ($Mode -eq 'Smoke') { $arguments += ' -Experiment {0}' -f $Experiment }
    if ($Mode -in @('Smoke', 'SmokeSerial')) { $arguments += ' -SmokeEpochs {0}' -f $SmokeEpochs }
    if ($Mode -in @('TrainSerial', 'RunTrainSerial')) {
        $estimateBase64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($EstimateHours))
        $arguments += ' -EstimateBase64 "{0}"' -f $estimateBase64
    }
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
    $action = New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $taskName
    Write-Output "Scheduled task started: $taskName"
    Write-Output "State: $jobLogs/status.json"
    Write-Output 'Stage logs: runs/val/mmd-r5a-*-logs'
    Write-Output "Final exit code: $jobLogs/exit_code.txt"
    exit 0
}

if ($Mode -eq 'RunSmoke') { $runMode = 'Smoke'; $experiments = @($Experiment) }
elseif ($Mode -eq 'RunSmokeSerial') { $runMode = 'SmokeSerial'; $experiments = $smokeExperiments }
elseif ($Mode -eq 'RunTrainSerial') {
    $runMode = 'TrainSerial'
    $experiments = $formalExperiments
}
else { throw "Unknown internal mode $Mode" }

New-Item -ItemType Directory -Path $jobLogs -ErrorAction Stop | Out-Null
$jobLog = Join-Path $jobLogs 'job.log'
$finalCode = 1
$lastCode = 1
$gpuLock = [Threading.Mutex]::new($false, 'Local\MMD-R5A-GPU')
$ownsGpuLock = $false
$sleepPrevented = $false
try {
    $ownsGpuLock = $gpuLock.WaitOne(0)
    if (!$ownsGpuLock) { throw 'Another R5-A workload holds the GPU lock' }
    Assert-Inputs
    Assert-GpuIdle
    $env:YOLO_OFFLINE = 'true'
    $env:YOLO_AUTOINSTALL = 'false'
    $env:PYTHONIOENCODING = 'utf-8'
    Add-Type -Name Power -Namespace MmdR5A -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint flags);
'@
    if ([MmdR5A.Power]::SetThreadExecutionState(2147483649) -eq 0) { throw 'Failed to prevent idle sleep' }
    $sleepPrevented = $true
    $finalCode = 0
    $failedExperiments = [System.Collections.Generic.List[string]]::new()
    $script:remainingExperiments = @($experiments)
    $script:stageLogDirs = [System.Collections.Generic.List[string]]::new()
    if ($runMode -eq 'TrainSerial') {
        Get-Item -LiteralPath $pythonPath | Out-Null
        $env:CONDA_PREFIX = $fusion
        $env:PATH = "$fusion;$fusion\Library\bin;$fusion\Scripts;$env:PATH"
        $script:formalConfigHash = (Get-FileHash -LiteralPath $config).Hash.ToLowerInvariant()
        $script:formalManifestHash = (Get-FileHash -LiteralPath $manifest).Hash.ToLowerInvariant()
        $baseline = Get-R5AResourceHealth -WorkingDirectory $repo
        if (!$baseline.Ok) { throw "No healthy starting baseline: $($baseline.Reason)" }
        $queueResult = Invoke-R5AQueue -Experiments $experiments -Estimates $estimates `
            -Clock { [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() } `
            -ShouldStop { Test-Path -LiteralPath $stopFile } -Publish {
                param($snapshot)
                $script:remainingExperiments = $snapshot.RemainingQueue
                $path = Join-Path $jobLogs 'queue.json'
                $temporary = "$path.tmp"
                $snapshot | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $temporary -Encoding utf8
                [IO.File]::Move([IO.Path]::GetFullPath($temporary), [IO.Path]::GetFullPath($path), $true)
            } -Run {
                param($id, $attempt, $checkpoint)
                Assert-GpuIdle
                Invoke-R5A -Id $id -Kind TrainSerial -Attempt $attempt -Checkpoint $checkpoint
            } -Health {
                param($id, $failure)
                $probe = $failure.Classification -in @('CUDA_OOM', 'NATIVE_CRASH', 'GPU_UNAVAILABLE')
                $health = Wait-R5AResourceRecovery -PythonPath $pythonPath -WorkingDirectory $repo -Baseline $baseline `
                    -CudaProbe:$probe -LogDirectory $script:currentStageLogDir `
                    -ShouldStop { Test-Path -LiteralPath $stopFile }
                $health | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $script:currentStageLogDir 'health.json') -Encoding utf8
                return $health
            } -Inspect {
                param($id, $attempt)
                $slug = Get-RunSlug $id
                $checkpointPath = "runs/rgbdt/$slug/weights/last.pt"
                $stdout = Join-Path $script:currentStageLogDir 'checkpoint.stdout.log'
                $stderr = Join-Path $script:currentStageLogDir 'checkpoint.stderr.log'
                $inspectDeadline = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + 90
                $checked = Invoke-R5AChildProcess -PythonPath $pythonPath -WorkingDirectory $repo `
                    -PythonArgs @($runner,'--experiment',$id,'--manifest',$manifest,'--dataset',$dataset,
                        '--weights',$weights,'--name',$slug,'--inspect-checkpoint',$checkpointPath) `
                    -StdoutPath $stdout -StderrPath $stderr -DeadlineUtc $inspectDeadline
                if (!$checked.CleanupOk) { throw 'Checkpoint inspection process did not exit' }
                $marker = Get-Content -LiteralPath $stdout | Where-Object { $_ -like 'R5A_CHECKPOINT *' } | Select-Object -Last 1
                if ($checked.Code -ne 0 -or !$marker) {
                    $inspectionEvidence = @(Get-Content -LiteralPath $stdout -Tail 40)
                    $inspectionEvidence += @(Get-Content -LiteralPath $stderr -Tail 40)
                    $inspectionFailure = Get-R5AFailure $checked.Code ($inspectionEvidence -join "`n")
                    if ($inspectionFailure.Classification -eq 'SHARED_INPUT') { throw $inspectionFailure.Evidence }
                    return @{ Valid = $false; Path = $checkpointPath; Reason = "Inspection exit $($checked.Code). See $stderr" }
                }
                $count = ($marker.Substring('R5A_CHECKPOINT '.Length) | ConvertFrom-Json).completed_epochs
                return @{ Valid = $true; CompletedEpochs = $count; Path = $checkpointPath }
            }
        $finalCode = $queueResult.Code
        $script:remainingExperiments = @($experiments | Where-Object { $queueResult.Experiments[$_].State -eq 'PENDING' })
        $status = switch ($finalCode) {
            0 { 'completed' } 1 { 'completed_with_failures' } 75 { 'stopped' } default { 'failed' }
        }
        Write-JobState $status '' $queueResult.Reason
        exit $finalCode
    }
    for ($i = 0; $i -lt $experiments.Count; $i++) {
        $id = $experiments[$i]
        if (Test-Path -LiteralPath $stopFile) {
            $finalCode = 75
            Write-JobState 'stopped' $id 'Cooperative stop requested before the next experiment.'
            break
        }
        Assert-GpuIdle
        $script:remainingExperiments = if ($i + 1 -lt $experiments.Count) { @($experiments[($i + 1)..($experiments.Count - 1)]) } else { @() }
        Write-JobState 'running' $id
        Add-Content -LiteralPath $jobLog -Value "[$([DateTime]::UtcNow.ToString('o'))] start $id ($runMode)"
        $result = Invoke-R5A -Id $id -Kind $runMode -SmokeEpochs $SmokeEpochs
        $lastCode = $result.Code
        if ($lastCode -eq 0 -and $runMode -in @('Smoke', 'SmokeSerial')) {
            [ordered]@{ experiment = $id; run_slug = $result.Slug; smoke_epochs = $SmokeEpochs } |
                ConvertTo-Json | Set-Content -LiteralPath (Join-Path $result.LogDir 'smoke_success.json') -Encoding utf8
        }
        Add-Content -LiteralPath $jobLog -Value "[$([DateTime]::UtcNow.ToString('o'))] exit $id code=$lastCode logs=$($result.LogDir)"
        if ($lastCode -ne 0) {
            $finalCode = $lastCode
            if ($lastCode -eq 75) {
                Write-JobState 'stopped' $id "Cooperative stop received. Logs: $($result.LogDir)"
                break
            }
            Write-JobState 'experiment_failed' $id "Exit code $lastCode. Logs: $($result.LogDir)"
            if ($runMode -eq 'SmokeSerial' -and $id -eq 'A1') {
                $failedExperiments.Add($id)
                Assert-GpuIdle
                $finalCode = 1
                continue
            }
            break
        }
        Write-JobState 'completed' $id "Logs: $($result.LogDir)"
    }
    if ($finalCode -eq 0) { Write-JobState 'completed' '' 'All requested experiments completed.' }
    elseif ($failedExperiments.Count -gt 0 -and $finalCode -eq 1) {
        Write-JobState 'completed_with_failures' '' "Failed experiments: $($failedExperiments -join ', ')"
    }
} catch {
    $finalCode = if ($lastCode -ne 0) { $lastCode } else { 1 }
    $_ | Out-String | Add-Content -LiteralPath $jobLog -Encoding utf8
    Write-JobState 'failed' '' $_.Exception.Message
} finally {
    Set-Content -LiteralPath (Join-Path $jobLogs 'exit_code.txt') -Value $finalCode -Encoding Ascii
    if ($sleepPrevented) { [void][MmdR5A.Power]::SetThreadExecutionState(2147483648) }
    if ($ownsGpuLock) { $gpuLock.ReleaseMutex() }
    $gpuLock.Dispose()
}
exit $finalCode
