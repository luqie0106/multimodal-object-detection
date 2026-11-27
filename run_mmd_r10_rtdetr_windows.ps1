#Requires -Version 7.0
param(
    [Parameter(Mandatory)][ValidateSet('Smoke','Train','Status','Stop','Run')][string]$Mode,
    [ValidateSet('Smoke','Train')][string]$Kind,
    [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
    [switch]$Resume,
    [string]$TestZip
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'r5a_windows_queue.ps1')
. (Join-Path $PSScriptRoot 'r5a_windows_process.ps1')
$repo = $PSScriptRoot
Set-Location -LiteralPath $repo
$python = 'C:\Users\96451\.conda\envs\fusion\python.exe'
$runner = 'r10_rtdetr_full.py'
$config = 'mmd_r10_rtdetr_full.json'
$weights = 'weights/pretrained/rtdetr-l.pt'
$taskName = 'MMD-R10-RTDETR-Full'
$jobRoot = 'runs/val/mmd-r10-rtdetr-full-jobs'
$pointer = Join-Path $jobRoot 'current-job.txt'
$launcherPath = $PSCommandPath
$splitFiles = @('.e02-split/multimodal_70_30.yaml','.e02-split/multimodal_train_70.txt','.e02-split/multimodal_val_30.txt')
$sourceFiles = @($launcherPath,$runner,$config,$weights,'r7_rtdetr.py','train_bt.py','multimodal_config.py',
    'r5a_windows_queue.ps1','r5a_windows_process.ps1','ultralytics/engine/model.py',
    'ultralytics/engine/trainer.py','ultralytics/models/rtdetr/train.py','ultralytics/models/rtdetr/predict.py',
    'ultralytics/nn/tasks.py','ultralytics/cfg/default.yaml') + $splitFiles

function Get-Identity {
    $parts = @($sourceFiles | ForEach-Object { (Get-FileHash -LiteralPath $_ -Algorithm SHA256).Hash.ToLowerInvariant() })
    $dataFiles = @(Get-ChildItem -LiteralPath @('datasets/Train2000/visible','datasets/Train2000/labels') -File -Recurse |
        Sort-Object FullName)
    if ($dataFiles.Count -ne 4000) { throw "Expected 2000 RGB images and 2000 labels for exact smoke data identity; found $($dataFiles.Count)." }
    $parts += $dataFiles | ForEach-Object { "$($_.FullName.Substring($repo.Length))=$((Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant())" }
    $joined = $parts -join "`n"
    $bytes = [Text.Encoding]::UTF8.GetBytes($joined)
    return [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()
}
function Assert-GpuIdle {
    $active = @(Get-ScheduledTask | Where-Object { $_.State -eq 'Running' -and $_.TaskName -like 'MMD-*' -and $_.TaskName -ne $taskName })
    $pids = @(Invoke-R5ANvidiaQuery '--query-compute-apps=pid' | Where-Object { $_ -match '^\s*\d+\s*$' } | ForEach-Object { [int]$_ })
    $busy = @(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object { $_.Id -in $pids })
    if ($active.Count -or $busy.Count) { throw "MMD GPU workload active: $($active.TaskName -join ', ') $($busy.Id -join ', ')" }
}
if ($Mode -eq 'Status' -and !$JobId -and (Test-Path -LiteralPath $pointer)) { $JobId = (Get-Content -LiteralPath $pointer -Raw).Trim() }
if (!$JobId -and $Mode -in @('Smoke','Train')) { $JobId = Get-Date -Format 'yyyyMMdd-HHmmss' }
if (!$JobId) { throw 'Provide -JobId or launch a job first.' }
$job = Join-Path $jobRoot "job-$JobId"
$stopPath = Join-Path $job 'stop.requested'
if ($Mode -eq 'Status') {
    Get-Content -LiteralPath (Join-Path $job 'status.json') -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath (Join-Path $job 'exit_code.txt')) { "Final exit code: $((Get-Content (Join-Path $job 'exit_code.txt') -Raw).Trim())" }
    "Logs: $job"
    exit 0
}
if ($Mode -eq 'Stop') { New-Item -ItemType Directory -Path $job -Force | Out-Null; Set-Content -LiteralPath $stopPath -Value stop -Encoding ascii; "Cooperative stop requested: $stopPath"; exit 0 }
if ($Mode -ne 'Run') {
    if ($Resume -and $Mode -ne 'Train') { throw '-Resume is only valid for Train.' }
    if ((Test-Path -LiteralPath $job) -and !$Resume) { throw 'Job directory already exists; use a fresh JobId, or explicitly resume its training run.' }
    if ($Resume -and !(Test-Path -LiteralPath $job)) { throw 'Cannot resume an unknown job.' }
    Get-Item -LiteralPath (@($python,$runner,$config,$weights) + $sourceFiles) | Out-Null
    Assert-GpuIdle
    if ($Mode -eq 'Train') {
        $identity = Get-Identity
        $markerFiles = @(Get-ChildItem -LiteralPath $jobRoot -Filter 'rtdetr_smoke_success.json' -File -Recurse -ErrorAction SilentlyContinue)
        $passed = $false
        foreach ($file in $markerFiles) {
            $marker = Get-Content -LiteralPath $file.FullName -Raw | ConvertFrom-Json
            if ($marker.identity -eq $identity -and $marker.completed_epochs -eq 2 -and $marker.preview_count -eq 24 -and
                $marker.recipe_sha256 -eq (Get-FileHash -LiteralPath $config -Algorithm SHA256).Hash.ToLowerInvariant()) { $passed = $true; break }
        }
        if (!$passed) { throw 'Train is gated: no two-epoch resume smoke and 24-image preview match current source, split, weights and recipe hashes.' }
        if ($Resume -and (Test-Path -LiteralPath (Join-Path $job 'stop.requested'))) { Remove-Item -LiteralPath (Join-Path $job 'stop.requested') }
    }
    $scheduled = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($scheduled -and $scheduled.State -eq 'Running') { throw "Task is already running: $taskName" }
    New-Item -ItemType Directory -Path $job -Force | Out-Null
    $engine = (Get-Process -Id $PID).Path
    $resumeArg = if ($Resume) { ' -Resume' } else { '' }
    $arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -Kind {1} -JobId {2}{3}' -f $PSCommandPath,$Mode,$JobId,$resumeArg
    if ($TestZip) {
        $TestZip=(Get-Item -LiteralPath $TestZip).FullName
        $arguments += ' -TestZip "{0}"' -f $TestZip
    }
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

$ErrorActionPreference = 'Stop'
$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$name = "mmd-r10-rtdetr-full-$JobId-train"
$stageSuffix = Get-Date -Format 'yyyyMMdd-HHmmss'
if ($Resume) {
    $history=Join-Path $job "prior-$stageSuffix"
    New-Item -ItemType Directory -Path $history | Out-Null
    foreach ($file in @('status.json','queue.json','exit_code.txt','baseline.json')) {
        $prior=Join-Path $job $file
        if (Test-Path -LiteralPath $prior) { Copy-Item -LiteralPath $prior -Destination (Join-Path $history $file) }
    }
}
$code = 1
$detail = ''
$mutex = [Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
$owns = $false
$awake = $false
function Publish([string]$State,[string]$Detail='') {
    [ordered]@{job_id=$JobId;kind=$Kind;state=$State;detail=$Detail;run=$name;logs=$job} |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $job 'status.json') -Encoding utf8
}
function Invoke-Stage([string]$Stage,[string[]]$PythonArgsInput,[string]$Script=$runner) {
    $actualStage = "$Stage-$stageSuffix"
    $dir = Join-Path $job $actualStage; New-Item -ItemType Directory -Path $dir -Force | Out-Null
    $pythonArgs = if ($Script -eq $runner) { @($runner,'--config',$config) + $PythonArgsInput } else { @($Script) + $PythonArgsInput }
    $result = Invoke-R5AChildProcess -PythonPath $python -PythonArgs $pythonArgs -WorkingDirectory $repo `
        -StdoutPath (Join-Path $dir 'stdout.log') -StderrPath (Join-Path $dir 'stderr.log') -PollSeconds 30 -OnPoll {
            $h = Get-R5AResourceHealth -WorkingDirectory $repo
            [pscustomobject]@{sampled_utc=$h.sampled_utc;commit_percent=$h.commit_percent;gpu_query=$h.gpu_query -join ' | '} |
                Export-Csv -LiteralPath (Join-Path $dir 'telemetry.csv') -NoTypeInformation -Append
            Publish 'running' $actualStage
        }
    Set-Content -LiteralPath (Join-Path $dir 'exit_code.txt') -Value $result.Code -Encoding ascii
    if (!$result.CleanupOk) { throw "Owned process tree did not exit: $dir" }
    return $result
}
function Inspect([string]$Stage) {
    $actualStage = "$Stage-$stageSuffix"
    $result = Invoke-Stage $Stage @('inspect','--name',$name,'--weights',$weights,'--dataset','datasets/Train2000')
    if ($result.Code -ne 0) { throw "Checkpoint inspection failed: $actualStage ($($result.Code))" }
    $line = Select-String -LiteralPath (Join-Path $job "$actualStage/stdout.log") -Pattern '^R7_RTDETR_CHECKPOINT ' | Select-Object -Last 1 -ExpandProperty Line
    return ($line.Substring('R7_RTDETR_CHECKPOINT '.Length) | ConvertFrom-Json -AsHashtable)
}
try {
    try { $owns = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $owns=$true }
    if (!$owns) { throw 'Another MMD workload holds the shared GPU lock.' }
    Assert-GpuIdle
    $baseline = Get-R5AResourceHealth -WorkingDirectory $repo
    $baseline | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $job 'baseline.json') -Encoding utf8
    if (!$baseline.Ok) { throw "No healthy starting baseline: $($baseline.Reason)" }
    Add-Type -Name Power -Namespace MmdR10 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if ([MmdR10.Power]::SetThreadExecutionState(2147483649) -eq 0) { throw 'Failed to prevent idle sleep.' }
    $awake = $true
    if ($Kind -eq 'Smoke') {
        $name = "mmd-r10-rtdetr-full-$JobId-smoke"
        $identity = Get-Identity
        Publish 'smoke-epoch-1'
        $oneRun = Invoke-Stage 'smoke-epoch-1' @('fit','--name',$name,'--weights',$weights,'--dataset','datasets/Train2000','--stop-file',$stopPath,'--interrupt-after-epoch','1')
        if ($oneRun.Code -ne 75 -or (Test-Path $stopPath)) { throw "Expected epoch-1 intentional exit 75, got $($oneRun.Code)" }
        $one = Inspect 'checkpoint-epoch-1'
        if ($one.completed_epochs -ne 1 -or $one.train_images -ne 2000 -or $one.union_images -ne 2000) { throw 'Invalid full-data epoch-1 identity.' }
        Publish 'smoke-resume-epoch-2'
        $twoRun = Invoke-Stage 'smoke-resume-epoch-2' @('fit','--name',$name,'--weights',$weights,'--dataset','datasets/Train2000','--stop-file',$stopPath,'--resume','--interrupt-after-epoch','2')
        if ($twoRun.Code -ne 75 -or (Test-Path $stopPath)) { throw "Expected epoch-2 intentional exit 75, got $($twoRun.Code)" }
        $two = Inspect 'checkpoint-epoch-2'
        if ($two.completed_epochs -ne 2 -or $two.updates -le $one.updates -or $two.elapsed_seconds -le $one.elapsed_seconds) { throw 'Resume did not advance checkpoint state.' }
        Publish 'smoke-preview'
        $preview = Join-Path $job 'smoke-preview'
        $previewRun = Invoke-Stage 'smoke-preview' @('collect','--name',$name,'--weights',$weights,'--dataset','datasets/Train2000','--stop-file',$stopPath,'--output',$preview,'--smoke-preview')
        if ($previewRun.Code -ne 0) { throw "Smoke preview failed: $($previewRun.Code)" }
        $report = Get-Content -LiteralPath (Join-Path $preview 'report.json') -Raw | ConvertFrom-Json
        if ($report.images -ne 24 -or $report.checkpoint_sha256 -ne $two.checkpoint_sha256) { throw 'Smoke preview identity differs.' }
        [ordered]@{identity=$identity;recipe_sha256=(Get-FileHash -LiteralPath $config -Algorithm SHA256).Hash.ToLowerInvariant();
            planned_epochs=100;completed_epochs=2;preview_count=24;checkpoint_sha256=$two.checkpoint_sha256} |
            ConvertTo-Json | Set-Content -LiteralPath (Join-Path $job 'rtdetr_smoke_success.json') -Encoding utf8
        $code=0
    } else {
        $name = "mmd-r10-rtdetr-full-$JobId-train"
        $fitArgs = @('fit','--name',$name,'--weights',$weights,'--dataset','datasets/Train2000','--stop-file',$stopPath)
        $runDir = "runs/rgbdt/$name"
        if ($Resume) {
            if (!(Test-Path -LiteralPath (Join-Path $runDir 'weights/last.pt'))) { throw 'Resume requested but this run has no last.pt checkpoint.' }
            $checked = Inspect 'checkpoint-before-resume'
            if ($checked.completed_epochs -ge 100) { throw 'Completed run cannot be resumed.' }
            $fitArgs += '--resume'
        } elseif (Test-Path -LiteralPath $runDir) { throw "Run already exists; use -Resume only with its validated last.pt: $runDir" }
        Publish 'training'
        $queue = Invoke-R5AQueue -Experiments @('RTDETR-FULL') -Estimates @{ 'RTDETR-FULL' = 8.0 } -ExpectedEpochs 100 `
            -Clock { [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() } -ShouldStop { Test-Path -LiteralPath $stopPath } `
            -Publish {
                param($snapshot)
                $snapshot | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $job 'queue.json') -Encoding utf8
                Publish 'training' $snapshot.Reason
            } -Run {
                param($id,$attempt,$checkpoint)
                $stage = "train-attempt-$($attempt + 1)"
                $attemptArgs = @($fitArgs)
                if ($checkpoint -and $attemptArgs -notcontains '--resume') { $attemptArgs += '--resume' }
                $child = Invoke-Stage $stage $attemptArgs
                $text = @(Get-Content -LiteralPath (Join-Path $job "$stage-$stageSuffix/stdout.log") -Tail 120) +
                    @(Get-Content -LiteralPath (Join-Path $job "$stage-$stageSuffix/stderr.log") -Tail 120)
                $markerPath = Join-Path $runDir 'r7_rtdetr_complete.json'
                $complete = $false
                if ($child.Code -eq 0 -and (Test-Path -LiteralPath $markerPath)) {
                    $done = Get-Content -LiteralPath $markerPath -Raw | ConvertFrom-Json
                    $last = Join-Path $runDir 'weights/last.pt'
                    $complete = $done.completed_epochs -eq 100 -and $done.train_images -eq 2000 -and
                        $done.union_images -eq 2000 -and (Test-Path -LiteralPath $last) -and
                        $done.checkpoint_sha256 -eq (Get-FileHash -LiteralPath $last -Algorithm SHA256).Hash.ToLowerInvariant()
                }
                return @{Code=$child.Code;EvidenceText=$text -join "`n";Complete=$complete;CleanupOk=$child.CleanupOk;
                    LogDir=(Join-Path $job "$stage-$stageSuffix");FailedEpoch=$null;RollingEpochSeconds=0}
            } -Health {
                param($id,$failure)
                $probe = $failure.Classification -in @('CUDA_OOM','NATIVE_CRASH','GPU_UNAVAILABLE')
                return Wait-R5AResourceRecovery -Baseline $baseline -CudaProbe:$probe -PythonPath $python `
                    -WorkingDirectory $repo -LogDirectory (Join-Path $job 'recovery') -ShouldStop { Test-Path -LiteralPath $stopPath }
            } -Inspect {
                param($id,$attempt)
                $saved = Inspect 'checkpoint-recovery'
                return @{Valid=$true;CompletedEpochs=$saved.completed_epochs;Path=$saved.path}
            }
        $queue | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $job 'queue.json') -Encoding utf8
        $code = $queue.Code
        if ($code -eq 0 -and $TestZip) {
            $trainExit=Join-Path $queue.Experiments.'RTDETR-FULL'.Attempts[-1].LogDir 'exit_code.txt'
            Set-Content -LiteralPath (Join-Path $job 'training_exit_path.txt') -Value $trainExit
            $joint=@('--rt-kind','full','--rt-run',$name,'--rt-training-exit',$trainExit,
                '--rt-cache',(Join-Path $job 'test-candidates'),'--test-zip',$TestZip,
                '--result-dir',(Join-Path $job 'F3-RTfull'),'--stop-file',$stopPath)
            foreach ($stage in @('collect','pack','verify','project')) {
                if (Test-Path -LiteralPath $stopPath) { $code=75; throw 'Stopped before joint deployment stage' }
                Publish 'joint-deployment' $stage
                $result=Invoke-Stage "joint-$stage" (@($stage)+$joint) 'r10_joint_submission.py'
                if ($result.Code -ne 0) { $code=$result.Code; throw "Joint stage $stage failed: $code" }
            }
        }
    }
} catch {
    $detail=$_.Exception.Message
    if (Test-Path -LiteralPath $stopPath) { $code=75 }
    elseif ($code -in @(0,1)) { $code=80 }
}
finally {
    if ($awake) { [MmdR10.Power]::SetThreadExecutionState(2147483648) | Out-Null }
    Set-Content -LiteralPath (Join-Path $job 'exit_code.txt') -Value $code -Encoding ascii
    Publish $(if ($code -eq 0) {'completed'} elseif ($code -eq 75) {'stopped'} else {'failed'}) $detail
    if ($owns) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
exit $code
