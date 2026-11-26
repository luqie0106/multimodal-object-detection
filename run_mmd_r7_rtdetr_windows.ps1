#Requires -Version 7.0
param(
    [Parameter(Mandatory)][ValidateSet('Smoke', 'Night', 'Export', 'Status', 'Stop', 'Run')][string]$Mode,
    [ValidateSet('Smoke', 'Night', 'Export')][string]$Kind,
    [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
    [ValidatePattern('^mmd-r7-rtdetr-\d{8}-\d{6}-night$')][string]$RunName,
    [ValidateSet('holdout', 'test')][string]$Scope = 'holdout',
    [string]$Config,
    [ValidatePattern('^\d{8}-\d{6}$')][string]$CompletedR1JobId
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'r5a_windows_queue.ps1')
. (Join-Path $PSScriptRoot 'r5a_windows_process.ps1')
$repo = $PSScriptRoot
Set-Location -LiteralPath $repo
$python = 'C:\Users\96451\.conda\envs\fusion\python.exe'
$runner = 'r7_rtdetr.py'
if ($Config) {
    $Config = (Get-Item -LiteralPath $Config).FullName
    $runner = 'r7_rtdetr_configured.py'
}
$weights = 'weights/pretrained/rtdetr-l.pt'
$epochs = 100
$root = 'runs/val/mmd-r7-rtdetr-jobs'
$pointer = Join-Path $root 'current-job.txt'
$launcherPath = $PSCommandPath
$kindForTask = if ($Mode -eq 'Run') { $Kind } else { $Mode }
# The old R1 worker excludes its own task name in its idle check.
$taskName = if ($kindForTask -eq 'Night') { 'MMD-R7-R1-Full' } else { "MMD-R7-RTDETR-$kindForTask" }

function Assert-GpuIdle {
    $active = @(Get-ScheduledTask | Where-Object {
        $_.State -eq 'Running' -and $_.TaskName -like 'MMD-*' -and $_.TaskName -ne $taskName
    })
    $pids = @(Invoke-R5ANvidiaQuery '--query-compute-apps=pid' | Where-Object { $_ -match '^\s*\d+\s*$' } | ForEach-Object { [int]$_ })
    $busy = @(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object { $_.Id -in $pids })
    if ($active.Count -or $busy.Count) { throw "MMD GPU workload active: $($active.TaskName -join ', ') $($busy.Id -join ', ')" }
}

function Get-SmokeIdentity {
    $files = @($launcherPath, $runner, $weights, 'train_bt.py', 'multimodal_config.py',
        'r5a_windows_queue.ps1', 'r5a_windows_process.ps1', 'ultralytics/engine/model.py',
        'ultralytics/engine/trainer.py', 'ultralytics/models/rtdetr/train.py', 'ultralytics/models/rtdetr/predict.py',
        'ultralytics/nn/tasks.py', 'ultralytics/cfg/default.yaml', 'make_results_zip.py',
        'e05_competition_eval.py', 'r4b_collect_candidates.py', '.e02-split/multimodal_70_30.yaml',
        '.e02-split/multimodal_train_70.txt', '.e02-split/multimodal_val_30.txt')
    $hashes = foreach ($file in $files) { (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash }
    if ($Config) {
        $hashes += (Get-FileHash -LiteralPath 'r7_rtdetr.py' -Algorithm SHA256).Hash
        $hashes += (Get-FileHash -LiteralPath $Config -Algorithm SHA256).Hash
    }
    return $hashes -join ':'
}

function Assert-SmokePassed {
    $expected = Get-SmokeIdentity
    $markers = @(Get-ChildItem -LiteralPath $root -Filter 'rtdetr_smoke_success.json' -File -Recurse -ErrorAction SilentlyContinue)
    foreach ($file in $markers) {
        $marker = Get-Content -LiteralPath $file.FullName -Raw | ConvertFrom-Json
        # Launch-only changes do not invalidate the already accepted baseline
        # when every training/runtime/data/weights hash is identical.
        $sameIdentity = $marker.identity -eq $expected
        if (!$Config -and !$marker.config) {
            $previous = @($marker.identity -split ':' | Select-Object -Skip 1)
            $current = @($expected -split ':' | Select-Object -Skip 1)
            $sameIdentity = ($previous.Count -eq $current.Count -and ($previous -join ':') -eq ($current -join ':'))
        }
        if ($sameIdentity -and $marker.planned_epochs -eq $epochs -and
            $marker.completed_epochs -eq 2 -and $marker.preview_count -eq 24) { return }
    }
    throw 'No RT-DETR Smoke matches the current code, split and official weights.'
}

if ($Mode -eq 'Status' -and !$JobId -and (Test-Path -LiteralPath $pointer)) {
    $JobId = (Get-Content -LiteralPath $pointer -Raw).Trim()
}
if (!$JobId -and $Mode -in @('Smoke', 'Night', 'Export')) { $JobId = Get-Date -Format 'yyyyMMdd-HHmmss' }
if (!$JobId) { throw 'Provide -JobId or launch an RT-DETR job first.' }
$job = Join-Path $root "job-$JobId"
$stopPath = Join-Path $job 'stop.requested'
$r1Job = Join-Path $job 'r1-full'

if ($Mode -eq 'Status') {
    Get-Content -LiteralPath (Join-Path $job 'status.json') -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath (Join-Path $r1Job 'status.json')) {
        Get-Content -LiteralPath (Join-Path $r1Job 'status.json') -ErrorAction SilentlyContinue
    }
    if (Test-Path -LiteralPath (Join-Path $job 'exit_code.txt')) {
        "Final exit code: $((Get-Content -LiteralPath (Join-Path $job 'exit_code.txt') -Raw).Trim())"
    }
    "Logs: $job"
    exit 0
}
if ($Mode -eq 'Stop') {
    Set-Content -LiteralPath $stopPath -Value stop -Encoding ascii
    if (Test-Path -LiteralPath $r1Job) { Set-Content -LiteralPath (Join-Path $r1Job 'stop.requested') -Value stop -Encoding ascii }
    "Cooperative stop requested: $stopPath"
    exit 0
}

if ($Mode -ne 'Run') {
    if ($Mode -eq 'Export' -and !$RunName) { throw 'Export requires -RunName of a completed night run.' }
    if ($Mode -ne 'Export' -and $Scope -ne 'holdout') { throw 'Test1000 requires a separate manual Export.' }
    Get-Item -LiteralPath @($python, $runner, $weights) | Out-Null
    Assert-GpuIdle
    if ($CompletedR1JobId -and $Mode -ne 'Night') { throw '-CompletedR1JobId is only valid for Night.' }
    if ($Mode -eq 'Night') { Assert-SmokePassed }
    $scheduled = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($scheduled -and $scheduled.State -eq 'Running') { throw "Task is already running: $taskName" }
    New-Item -ItemType Directory -Path $job | Out-Null
    $engine = (Get-Process -Id $PID).Path
    $arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -Kind {1} -JobId {2} -Scope {3}' -f $PSCommandPath, $Mode, $JobId, $Scope
    if ($RunName) { $arguments += " -RunName $RunName" }
    if ($Config) { $arguments += " -Config ""$Config""" }
    if ($CompletedR1JobId) { $arguments += " -CompletedR1JobId $CompletedR1JobId" }
    $action = New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Set-Content -LiteralPath $pointer -Value $JobId -Encoding utf8
    Start-ScheduledTask -TaskName $taskName
    "Scheduled task started: $taskName ($Mode)"
    "Job ID: $JobId; logs: $job; final exit code: $job/exit_code.txt"
    exit 0
}

function Publish-Status([string]$State, [string]$Detail = '') {
    [ordered]@{
        job_id = $JobId
        kind = $Kind
        state = $State
        detail = $Detail
        r1_exit_code = $r1Exit
        rtdetr_run = $name
        rtdetr_training = $trainingState
        candidate_export = $exportState
        fixed_slot_score = $scoreState
        f2_h600 = $f2State
        config = $Config
        completed_r1_job_id = $CompletedR1JobId
        logs = $job
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $job 'status.json') -Encoding utf8
}

function Invoke-Stage([string]$Stage, [string[]]$PythonArgs) {
    $dir = Join-Path $job $Stage
    New-Item -ItemType Directory -Path $dir | Out-Null
    $result = Invoke-R5AChildProcess -PythonPath $python -PythonArgs $PythonArgs -WorkingDirectory $repo `
        -StdoutPath (Join-Path $dir 'stdout.log') -StderrPath (Join-Path $dir 'stderr.log') -PollSeconds 30 -OnPoll {
            $health = Get-R5AResourceHealth -WorkingDirectory $repo
            [pscustomobject]@{
                sampled_utc = $health.sampled_utc
                commit_percent = $health.commit_percent
                commit_error = $health.commit_error
                gpu_query = $health.gpu_query -join ' | '
            } | Export-Csv -LiteralPath (Join-Path $dir 'telemetry.csv') -NoTypeInformation -Append
        }
    Set-Content -LiteralPath (Join-Path $dir 'exit_code.txt') -Value $result.Code -Encoding ascii
    if (!$result.CleanupOk) { throw "Owned process tree did not exit: $dir" }
    return $result
}

function Invoke-RTStage([string]$Stage, [string]$Action, [string[]]$ExtraArgs = @()) {
    $common = @($runner, $Action, '--name', $name, '--weights', $weights, '--stop-file', $stopPath)
    if ($Config) { $common += @('--config', $Config) }
    return Invoke-Stage $Stage ($common + $ExtraArgs)
}

function Read-Checkpoint([string]$Stage) {
    $result = Invoke-RTStage $Stage 'inspect'
    if ($result.Code -eq 79) { return @{ Valid = $false; Reason = "$job/$Stage/stderr.log" } }
    if ($result.Code -ne 0) { throw "Checkpoint inspector exit $($result.Code): $job/$Stage" }
    $line = Select-String -LiteralPath (Join-Path $job "$Stage/stdout.log") -Pattern '^R7_RTDETR_CHECKPOINT ' |
        Select-Object -Last 1 -ExpandProperty Line
    return ($line.Substring('R7_RTDETR_CHECKPOINT '.Length) | ConvertFrom-Json -AsHashtable)
}

$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$mutex = [Threading.Mutex]::new($false, 'Local\MMD-R5A-GPU')
$owns = $false
$awake = $false
$code = 1
$detail = ''
$r1Exit = $null
$name = $RunName
$trainingState = 'not_started'
$exportState = 'not_started'
$scoreState = 'not_started'
$f2State = 'not_started'
try {
    try { $owns = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $owns = $true }
    if (!$owns) { throw 'Another MMD workload holds the shared GPU lock.' }
    Assert-GpuIdle
    $baseline = Get-R5AResourceHealth -WorkingDirectory $repo
    $baseline | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $job 'baseline.json') -Encoding utf8
    if (!$baseline.Ok) { throw "No healthy starting baseline: $($baseline.Reason)" }
    Add-Type -Name Power -Namespace MmdR7RT -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if ([MmdR7RT.Power]::SetThreadExecutionState(2147483649) -eq 0) { throw 'Failed to prevent idle sleep' }
    $awake = $true
    if ($Kind -eq 'Smoke') {
        $name = "mmd-r7-rtdetr-$JobId-smoke"
        $identity = Get-SmokeIdentity
        Publish-Status 'smoke-phase-1'
        $first = Invoke-RTStage 'smoke-phase-1' 'fit' @('--interrupt-after-epoch', '1')
        if ($first.Code -ne 75 -or (Test-Path -LiteralPath $stopPath)) { throw "Expected intentional epoch-1 exit 75: $($first.Code)" }
        $one = Read-Checkpoint 'checkpoint-phase-1'
        if ($one.completed_epochs -ne 1 -or $one.train_images -ne 1400 -or $one.validation_images -ne 600) { throw 'Invalid epoch-1 evidence.' }
        Publish-Status 'smoke-phase-2'
        $second = Invoke-RTStage 'smoke-phase-2' 'fit' @('--resume', '--interrupt-after-epoch', '2')
        if ($second.Code -ne 75 -or (Test-Path -LiteralPath $stopPath)) { throw "Expected intentional epoch-2 exit 75: $($second.Code)" }
        $two = Read-Checkpoint 'checkpoint-phase-2'
        if ($two.completed_epochs -ne 2 -or $two.updates -le $one.updates -or $two.elapsed_seconds -le $one.elapsed_seconds) {
            throw 'Resume did not advance the committed epoch, updates and elapsed time.'
        }
        if ($Config) {
            Publish-Status 'smoke-validation'
            $validation = Invoke-RTStage 'smoke-validation' 'validate' @('--output', (Join-Path $job 'smoke-validation-result'))
            if ($validation.Code -ne 0) { throw 'Configured Smoke H600 validation failed.' }
        }
        Publish-Status 'smoke-export'
        $preview = Join-Path $job 'smoke-preview'
        $export = Invoke-RTStage 'smoke-export' 'collect' @('--output', $preview, '--smoke-preview')
        if ($export.Code -ne 0) { throw "Smoke candidate export failed: $($export.Code)" }
        $report = Get-Content -LiteralPath (Join-Path $preview 'report.json') -Raw | ConvertFrom-Json
        if ($report.images -ne 24 -or $report.scope -ne 'holdout' -or !$report.preview -or
            $report.checkpoint_sha256 -ne $two.checkpoint_sha256 -or (Get-SmokeIdentity) -ne $identity) {
            throw 'Smoke-specific checkpoint, output or code differs.'
        }
        @{
            identity = $identity
            planned_epochs = $epochs
            completed_epochs = 2
            preview_count = 24
            checkpoint_sha256 = $two.checkpoint_sha256
            config = $Config
        } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $job 'rtdetr_smoke_success.json') -Encoding utf8
        $code = 0
    } elseif ($Kind -eq 'Night') {
        Assert-SmokePassed
        if ($CompletedR1JobId) {
            Publish-Status 'r1-full-verification'
            $sourceJob = Join-Path $root "job-$CompletedR1JobId"
            $r1Checkpoint = "runs/rgbdt/mmd-r7-r1-full-$CompletedR1JobId-r1-train/weights/last.pt"
            $verified = Invoke-Stage 'r1-full-verification' @('r7_night_recovery.py', 'verify-r1',
                '--checkpoint', $r1Checkpoint, '--source-job', $sourceJob)
            if ($verified.Code -ne 0) { throw 'Completed R1-full verification failed; refusing recovery.' }
            $r1Exit = 0
        } else {
            Publish-Status 'r1-full'
            New-Item -ItemType Directory -Path $r1Job | Out-Null
            if (Test-Path -LiteralPath $stopPath) { throw 'Stop requested before R1-full.' }
            # The old runner acquires the same mutex itself.
            $mutex.ReleaseMutex()
            $owns = $false
            $engine = (Get-Process -Id $PID).Path
            $arguments = '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "{0}" -Mode Run -Kind Train -JobId {1}-r1 -JobDirectory "{2}"' -f (Join-Path $repo 'run_mmd_r7_windows.ps1'), $JobId, $r1Job
            $child = Start-Process -FilePath $engine -ArgumentList $arguments -WorkingDirectory $repo -PassThru -Wait `
                -RedirectStandardOutput (Join-Path $r1Job 'stdout.log') -RedirectStandardError (Join-Path $r1Job 'stderr.log')
            $r1Exit = $child.ExitCode
            if ($r1Exit -eq 75 -or (Test-Path -LiteralPath $stopPath)) { $code = 75; throw 'R1-full was stopped.' }
            if ($r1Exit -ne 0 -and $r1Exit -ne 1) { throw "R1 prerequisite or shared environment failed: $r1Job" }
            if ($r1Exit -eq 1) {
                $r1Queue = Get-Content -LiteralPath (Join-Path $r1Job 'queue.json') -Raw | ConvertFrom-Json
                if ($r1Queue.Experiments.'R1-full'.State -ne 'FAILED') { throw "Unclassified R1 failure: $r1Job" }
            }
            try { $owns = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $owns = $true }
            if (!$owns) { throw 'Another MMD workload took the GPU after R1-full.' }
            Assert-GpuIdle
            $health = Get-R5AResourceHealth -Baseline $baseline -WorkingDirectory $repo
            if (!$health.Ok) { throw "Shared environment after R1-full: $($health.Reason)" }
            Assert-SmokePassed
        }
        $name = "mmd-r7-rtdetr-$JobId-night"
        $trainingState = 'running'
        Publish-Status 'rtdetr-training'
        $queue = Invoke-R5AQueue -Experiments @('RTDETR-L') -Estimates @{ 'RTDETR-L' = 8.0 } -ExpectedEpochs $epochs `
            -Clock { [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() } -ShouldStop { Test-Path -LiteralPath $stopPath } `
            -Publish {
                param($snapshot)
                $snapshot | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $job 'queue.json') -Encoding utf8
            } -Run {
                param($id, $attempt, $checkpoint)
                $stage = "train-attempt-$($attempt + 1)"
                $resume = @()
                if ($checkpoint) { $resume += '--resume' }
                $result = Invoke-RTStage $stage 'fit' $resume
                $text = @(Get-Content -LiteralPath (Join-Path $job "$stage/stdout.log") -Tail 200) +
                    @(Get-Content -LiteralPath (Join-Path $job "$stage/stderr.log") -Tail 200)
                $markerPath = "runs/rgbdt/$name/r7_rtdetr_complete.json"
                $complete = $false
                if ($result.Code -eq 0 -and (Test-Path -LiteralPath $markerPath)) {
                    $marker = Get-Content -LiteralPath $markerPath -Raw | ConvertFrom-Json
                    $last = "runs/rgbdt/$name/weights/last.pt"
                    $complete = $marker.run -eq $name -and $marker.completed_epochs -eq $epochs -and
                        $marker.planned_epochs -eq $epochs -and $marker.train_images -eq 1400 -and
                        $marker.validation_images -eq 600 -and (Test-Path -LiteralPath $last) -and
                        $marker.checkpoint_sha256 -eq (Get-FileHash -LiteralPath $last -Algorithm SHA256).Hash.ToLowerInvariant()
                }
                return @{
                    Code = $result.Code
                    EvidenceText = $text -join "`n"
                    Complete = $complete
                    CleanupOk = $result.CleanupOk
                    LogDir = Join-Path $job $stage
                    FailedEpoch = $null
                    RollingEpochSeconds = 0
                }
            } -Health {
                param($id, $failure)
                $probe = $failure.Classification -in @('CUDA_OOM', 'NATIVE_CRASH', 'GPU_UNAVAILABLE')
                return Wait-R5AResourceRecovery -Baseline $baseline -CudaProbe:$probe -PythonPath $python `
                    -WorkingDirectory $repo -LogDirectory (Join-Path $job 'recovery') -ShouldStop { Test-Path -LiteralPath $stopPath }
            } -Inspect {
                param($id, $attempt)
                $saved = Read-Checkpoint 'checkpoint-recovery'
                if ($saved.Valid -eq $false) { return $saved }
                return @{ Valid = $true; CompletedEpochs = $saved.completed_epochs; Path = $saved.path }
            }
        $code = $queue.Code
        $detail = $queue.Reason
        $trainingState = if ($code -eq 0) { 'completed' } else { $queue.Experiments['RTDETR-L'].State }
    }
    if (($Kind -eq 'Night' -and $code -eq 0) -or $Kind -eq 'Export') {
        $exportState = 'running'
        Publish-Status 'candidate-export'
        $output = Join-Path $job 'candidate-export'
        $stage = Invoke-RTStage 'candidate-export-logs' 'collect' @('--output', $output, '--scope', $Scope)
        $code = $stage.Code
        if ($code -ne 0) { throw "Candidate export failed: $code" }
        $exportState = 'completed'
        if ($Scope -eq 'holdout') {
            $scoreState = 'running'
            Publish-Status 'fixed-slot-score'
            $score = Invoke-Stage 'fixed-slot-score' @('r7_11m_complement.py', '--candidate-cache', (Join-Path $output 'candidates.json.gz'),
                '--candidate-report', (Join-Path $output 'report.json'), '--output', (Join-Path $job 'comparison.json'))
            $code = $score.Code
            $scoreState = if ($code -eq 0) { 'completed' } else { 'failed' }
            if ($code -ne 0) { $detail = "Candidate export is complete; fixed-slot score failed: $job/fixed-slot-score" }
        }
        if ($code -eq 0 -and $r1Exit -eq 1) { $code = 1; $detail = 'R1-full had a local failure. RT-DETR completed.' }
    }
    if ($Kind -eq 'Night' -and $r1Exit -eq 0 -and $code -ne 75 -and (!$CompletedR1JobId -or $code -eq 0)) {
        $health = Get-R5AResourceHealth -Baseline $baseline -WorkingDirectory $repo
        if (!$health.Ok) { throw "F2 cannot start with unhealthy shared resources: $($health.Reason)" }
        $f2State = 'collecting'
        Publish-Status 'f2-h600'
        $r1SourceId = if ($CompletedR1JobId) { $CompletedR1JobId } else { $JobId }
        $r1Checkpoint = "runs/rgbdt/mmd-r7-r1-full-$r1SourceId-r1-train/weights/last.pt"
        $f2Cache = "runs/val/mmd-r7-f2/r1-$r1SourceId-r1/holdout/candidates"
        $f2Common = @('--checkpoint', $r1Checkpoint, '--dataset', 'datasets/Train2000')
        $f2Collect = Invoke-Stage 'f2-h600-collect' (@('r7_f2_runtime.py', 'collect', '--scope', 'holdout',
            '--cache-root', $f2Cache, '--stop-file', $stopPath) + $f2Common)
        if ($f2Collect.Code -eq 0) {
            $f2State = 'scoring'
            if ($CompletedR1JobId) {
                $f2Score = Invoke-Stage 'f2-h600-score' @('r7_night_recovery.py', 'joint-score',
                    '--checkpoint', $r1Checkpoint, '--source-job', $sourceJob, '--new-cache-root', $f2Cache,
                    '--rtdetr-output', (Join-Path $job 'candidate-export'), '--output', (Join-Path $job 'f2-joint.json'))
            } else {
                $f2Score = Invoke-Stage 'f2-h600-score' (@('r7_f2_runtime.py', 'score', '--new-cache-root', $f2Cache,
                    '--output', (Join-Path $job 'f2-h600-diagnostic')) + $f2Common)
            }
            $f2State = if ($f2Score.Code -eq 0) { 'completed' } else { 'score_failed' }
            if ($code -eq 0) { $code = $f2Score.Code }
        } else {
            $f2State = 'collection_failed'
            if ($code -eq 0) { $code = $f2Collect.Code }
        }
    }
} catch {
    if (Test-Path -LiteralPath $stopPath) { $code = 75 }
    elseif ($code -eq 0) { $code = 1 }
    if ($exportState -eq 'running') { $exportState = 'failed' }
    if ($scoreState -eq 'running') { $scoreState = 'failed' }
    if ($f2State -in @('collecting', 'scoring')) { $f2State = 'failed' }
    $detail = $_.Exception.Message
    Set-Content -LiteralPath (Join-Path $job 'failure.txt') -Value $detail -Encoding utf8
} finally {
    if ($awake) { [void][MmdR7RT.Power]::SetThreadExecutionState(2147483648) }
    if ($owns) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
    $state = switch ($code) { 0 { 'completed' } 75 { 'stopped' } default { 'failed' } }
    Publish-Status $state $detail
    Set-Content -LiteralPath (Join-Path $job 'exit_code.txt') -Value $code -Encoding ascii
}
exit $code
