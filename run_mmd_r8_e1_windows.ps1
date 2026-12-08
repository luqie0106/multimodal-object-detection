#Requires -Version 7.0
param(
    [Parameter(Mandatory)]
    [ValidateSet('Smoke', 'Train', 'Status', 'Stop', 'Run')]
    [string] $Mode,
    [ValidateSet('Smoke', 'Train')]
    [string] $Kind,
    [string] $JobId,
    [string] $JobDirectory,
    [ValidateSet('R0-full','B2Long-full')] [string] $Experiment = 'R0-full'
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
. (Join-Path $PSScriptRoot 'r5a_windows_queue.ps1')
. (Join-Path $PSScriptRoot 'r5a_windows_process.ps1')
$repo = $PSScriptRoot
$taskName = 'MMD-R8-E1-Full-' + $Experiment
$pythonPath = 'C:\Users\96451\.conda\envs\fusion\python.exe'
$dataset = 'datasets/Train2000'
$weights = 'weights/pretrained/yolo11s.pt'
$weightsUrl = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt'
$runner = 'r8_e1.py'
$trainSources = @($runner, 'train_bt.py', 'multimodal_config.py', 'ultralytics/engine/model.py', 'ultralytics/engine/trainer.py',
    'ultralytics/cfg/default.yaml')
$splitDirectory = '.e02-split'
$epochs = 150
$imgsz = 1024
$jobRoot = 'runs/val/mmd-r8-e1-jobs'
$pointer = Join-Path $jobRoot 'current-job.txt'
$expectedWeightsSha256 = '85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5'
Set-Location -LiteralPath $repo

function Get-RunName([string] $Id, [string] $Stage, [string] $Candidate = $Experiment) { "mmd-r8-e1-$Candidate-$Id-$Stage" }
function Assert-Inputs {
    Get-Item -LiteralPath (@($pythonPath, $dataset, $weights, 'r5a_windows_queue.ps1', 'r5a_windows_process.ps1',
        (Join-Path $splitDirectory 'multimodal_70_30.yaml'), (Join-Path $splitDirectory 'multimodal_train_70.txt'),
        (Join-Path $splitDirectory 'multimodal_val_30.txt')) + $trainSources) | Out-Null
    $actual = (Get-FileHash -LiteralPath $weights -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expectedWeightsSha256) { throw "R8 E1 pretrained weights hash mismatch: $actual" }
}
function Get-CodeDigest {
    $files = $trainSources + @((Join-Path $repo 'run_mmd_r8_e1_windows.ps1'), 'r5a_windows_queue.ps1', 'r5a_windows_process.ps1',
        (Join-Path $splitDirectory 'multimodal_70_30.yaml'), (Join-Path $splitDirectory 'multimodal_train_70.txt'),
        (Join-Path $splitDirectory 'multimodal_val_30.txt'))
    $parts = foreach ($file in $files) { "${file}:$((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant())" }
    $bytes = [Text.Encoding]::UTF8.GetBytes(($parts -join "`n"))
    $hasher = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($hasher.ComputeHash($bytes)).Replace('-', '').ToLowerInvariant() }
    finally { $hasher.Dispose() }
}
function Assert-GpuIdle {
    $tasks = @(Get-ScheduledTask | Where-Object {
        $_.State -eq 'Running' -and $_.TaskName -like 'MMD-*' -and
        $_.TaskName -ne $taskName -and $_.TaskName -ne 'MMD-R8-E0-CPU'
    })
    $gpuPids = @(Invoke-R5ANvidiaQuery '--query-compute-apps=pid' | Where-Object { $_ -match '^\s*\d+\s*$' } | ForEach-Object { [int]$_ })
    $busy = @(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object { $_.Id -in $gpuPids })
    if ($tasks.Count -or $busy.Count) { throw "MMD GPU workload active. Tasks: $($tasks.TaskName -join ', '); GPU Python PIDs: $($busy.Id -join ', ')" }
}
function Get-ChildResult([string] $LogDir, [string[]] $PythonArguments) {
    New-Item -ItemType Directory -Path $LogDir -ErrorAction Stop | Out-Null
    $result = Invoke-R5AChildProcess -PythonPath $pythonPath -PythonArgs (@($runner) + $PythonArguments) `
        -WorkingDirectory $repo -StdoutPath (Join-Path $LogDir 'stdout.log') `
        -StderrPath (Join-Path $LogDir 'stderr.log') -PollSeconds 30 -OnPoll {
            $resource = Get-R5AResourceHealth -WorkingDirectory $repo
            $snapshot = @()
            try { $snapshot = @(Invoke-R5ANvidiaQuery '--query-gpu=timestamp,temperature.gpu,power.draw,clocks.gr,clocks.mem,pstate' 5) }
            catch { $snapshot = @($_.Exception.Message) }
            [pscustomobject]@{ sampled_utc = $resource.sampled_utc; commit_used_mib = $resource.commit_used_mib
                commit_limit_mib = $resource.commit_limit_mib; gpu_memory_used_mib = $resource.gpu_used_mib
                nvidia_snapshot = ($snapshot -join '; ') } |
                Export-Csv -LiteralPath (Join-Path $LogDir 'telemetry.csv') -NoTypeInformation -Append
        }
    $result | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $LogDir 'process.json') -Encoding utf8
    Set-Content -LiteralPath (Join-Path $LogDir 'exit_code.txt') -Value $result.Code -Encoding Ascii
    if (!$result.CleanupOk) { throw "Owned process tree did not exit cleanly: $LogDir" }
    return $result
}
function Get-TrainAttemptLogPath([string] $JobDirectory, [string] $Candidate, [int] $Attempt) {
    if ($Candidate -notin @('R0-full','B2Long-full')) { throw "Unknown R8 E1 candidate: $Candidate" }
    if ($Attempt -lt 1) { throw 'Attempt number must be positive.' }
    Join-Path $JobDirectory (Join-Path $Candidate ("train-attempt-{0}" -f $Attempt))
}
function Get-BaseArgs([string] $RunName, [string] $StopPath, [string] $Candidate = $Experiment) {
    @('--experiment',$Candidate,'--run-name',$RunName,'--stop-file',$StopPath)
}
function Get-Inspection([string] $RunName, [string] $StopPath, [string] $LogDir, [string] $Candidate = $Experiment) {
    $path = Join-Path $repo "runs/rgbdt/$RunName/weights/last.pt"
    $inspectArgs = Get-BaseArgs $RunName $StopPath $Candidate
    $inspectArgs += '--inspect-checkpoint'
    $result = Get-ChildResult $LogDir $inspectArgs
    $text = @(Get-Content -LiteralPath (Join-Path $LogDir 'stdout.log') -ErrorAction SilentlyContinue)
    $marker = $text | Where-Object { $_ -like 'BT_CHECKPOINT *' } | Select-Object -Last 1
    if ($result.Code -ne 0 -or !$marker) { return @{ Valid=$false; CompletedEpochs=0; Path=$path; Reason="checkpoint inspector exit $($result.Code)" } }
    $data = $marker.Substring('BT_CHECKPOINT '.Length) | ConvertFrom-Json
    $path = (Get-Item -LiteralPath $path).FullName
    $identityMatches = ($data.path -eq $path -and $data.run -eq $RunName -and $data.planned_epochs -eq $epochs -and
        $data.modality -eq 'rgb' -and $data.train_images -eq 2000 -and $data.health_images -eq 600 -and
        $data.initial_weights_sha256 -eq $expectedWeightsSha256)
    return @{ Valid=($identityMatches -and $data.completed_epochs -ge 1); CompletedEpochs=[int]$data.completed_epochs
        Path=$path; updates=[long]$data.updates; optimizer_updates=[long]$data.optimizer_updates
        elapsed_seconds=[double]$data.elapsed_seconds
        train_images=[int]$data.train_images; health_images=[int]$data.health_images
        Reason=if($identityMatches){'inspected matching full-state checkpoint'}else{'checkpoint identity mismatch'} }
}
function Assert-SmokeEpochs([string] $RunName, [int] $ExpectedRows) {
    $csv = Join-Path $repo "runs/rgbdt/$RunName/results.csv"
    if (!(Test-Path -LiteralPath $csv)) { throw "Missing epoch metrics: $csv" }
    $rows = @(Import-Csv -LiteralPath $csv)
    if ($rows.Count -ne $ExpectedRows -or [int]$rows[-1].epoch -ne $ExpectedRows) {
        throw "Expected exactly $ExpectedRows completed epoch metric row(s) in $csv; found $($rows.Count)."
    }
}
function Assert-SmokePassed([string] $Candidate = $Experiment) {
    $digest = Get-CodeDigest
    $markers = @(Get-ChildItem -LiteralPath $jobRoot -Filter 'smoke_success.json' -File -Recurse -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending)
    foreach ($file in $markers) {
        $marker = Get-Content -LiteralPath $file.FullName -Raw | ConvertFrom-Json
        $checkpoint = if ($marker.run_name) { Join-Path $repo "runs/rgbdt/$($marker.run_name)/weights/last.pt" }
        if ($marker.experiment -eq $Candidate -and $marker.code_digest -eq $digest -and $marker.weights_sha256 -eq $expectedWeightsSha256 -and $marker.epochs -eq $epochs -and
            $marker.train_images -eq 2000 -and $marker.health_images -eq 600 -and
            $marker.first_completed_epochs -eq 1 -and $marker.resumed_completed_epochs -eq 2 -and
            $marker.resumed_updates -gt $marker.first_updates -and
            $marker.resumed_optimizer_updates -gt $marker.first_optimizer_updates -and
            (Test-Path -LiteralPath $checkpoint) -and
            (Get-FileHash -LiteralPath $checkpoint -Algorithm SHA256).Hash.ToLowerInvariant() -eq $marker.checkpoint_sha256) { return }
    }
    throw "No successful R8 E1 Smoke evidence matches $Candidate schedule and weights. Run Smoke first."
}
function Publish-Job([string] $State, [string] $Detail = '') {
    [ordered]@{ updated_utc=[DateTime]::UtcNow.ToString('o'); job_id=$JobId; kind=$Kind; state=$State; detail=$Detail
        logs=$jobDirectory; candidate_export='not_started' } |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $jobDirectory 'status.json') -Encoding utf8
}
function Test-PendingFileRenameOperations {
    # An absent value is the normal clean state and returns $null from GetValue. Key-open and permission errors
    # are not caught, so a real query failure still fails the job.
    param([scriptblock]$ReadValue = {
        (Get-Item -LiteralPath 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager' -ErrorAction Stop).GetValue('PendingFileRenameOperations', $null)
    })
    return [bool](& $ReadValue)
}
function Write-EnvironmentSnapshot {
    $scheme = try { (powercfg /getactivescheme 2>$null | Out-String).Trim() } catch { $null }
    $battery = try { @(Get-CimInstance -ClassName Win32_Battery -ErrorAction Stop | Select-Object Name, BatteryStatus, EstimatedChargeRemaining) } catch { @() }
    $pluggedIn = try { Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus -ErrorAction Stop |
        Select-Object -First 1 -ExpandProperty PowerOnline } catch { $null }
    $pending = [ordered]@{
        component_servicing = Test-Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Component Based Servicing\RebootPending'
        windows_update = Test-Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\WindowsUpdate\Auto Update\RebootRequired'
        pending_file_rename = Test-PendingFileRenameOperations
    }
    [ordered]@{ sampled_utc=[DateTime]::UtcNow.ToString('o'); plugged_in=$pluggedIn; active_power_plan=$scheme; battery=$battery; update_reboot_pending=$pending } |
        ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $jobDirectory 'environment.json') -Encoding utf8
}

if ($Mode -eq 'Status') {
    if (!$JobId) { if (Test-Path -LiteralPath $pointer) { $JobDirectory=(Get-Content -LiteralPath $pointer -Raw).Trim() } }
    if (!$JobDirectory -and $JobId) { $JobDirectory=Join-Path $jobRoot "job-$JobId" }
    if (!$JobDirectory -or !(Test-Path -LiteralPath $JobDirectory)) { Write-Output 'No R8 E1 job found.'; exit 0 }
    Get-Content -LiteralPath (Join-Path $JobDirectory 'status.json') -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath (Join-Path $JobDirectory 'exit_code.txt')) { Write-Output "Final exit code: $((Get-Content -LiteralPath (Join-Path $JobDirectory 'exit_code.txt') -Raw).Trim())" }
    Write-Output "Logs: $JobDirectory"
    exit 0
}
if ($Mode -eq 'Stop') {
    if (!$JobId) { throw 'Stop requires -JobId from the Status output.' }
    $JobDirectory=Join-Path $jobRoot "job-$JobId"
    if (!(Test-Path -LiteralPath $JobDirectory)) { throw "Unknown R8 E1 job: $JobId" }
    Set-Content -LiteralPath (Join-Path $JobDirectory 'stop.requested') -Value 'stop' -Encoding ascii
    Write-Output "Cooperative stop requested: $JobDirectory/stop.requested"
    exit 0
}
if ($Mode -in @('Smoke','Train')) {
    Assert-Inputs
    Assert-GpuIdle
    $scheduled = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($scheduled -and $scheduled.State -eq 'Running') { throw "R8 E1 task is already running: $taskName" }
    $jobId = Get-Date -Format 'yyyyMMdd-HHmmss'
    $jobDirectory=Join-Path $jobRoot "job-$jobId"
    New-Item -ItemType Directory -Path $jobDirectory -ErrorAction Stop | Out-Null
    $engine=(Get-Process -Id $PID).Path
    $arguments='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -Kind {1} -JobId {2} -JobDirectory "{3}" -Experiment {4}' -f $PSCommandPath,$Mode,$jobId,$jobDirectory,$Experiment
    $action=New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Set-Content -LiteralPath $pointer -Value $jobDirectory -Encoding utf8
    Start-ScheduledTask -TaskName $taskName
    Write-Output "Scheduled task started: $taskName ($Mode)"
    Write-Output "Job ID: $jobId; logs: $jobDirectory; final exit code: $jobDirectory/exit_code.txt"
    exit 0
}

if ($Mode -ne 'Run' -or !$Kind -or !$JobId -or !$JobDirectory) { throw 'Internal Run requires -Kind, -JobId and -JobDirectory.' }
$jobDirectory=$JobDirectory
$stopPath=Join-Path $jobDirectory 'stop.requested'
$mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
$ownsMutex=$false
$awake=$false
$finalCode=1
$finalDetail=''
try {
    try { $ownsMutex=$mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $ownsMutex=$true }
    if (!$ownsMutex) { throw 'Another R5-A/R7 GPU workload holds the shared GPU lock.' }
    Assert-Inputs
    Assert-GpuIdle
    Write-EnvironmentSnapshot
    $baseline=Get-R5AResourceHealth -WorkingDirectory $repo
    if (!$baseline.Ok) { throw "No healthy starting baseline: $($baseline.Reason)" }
    Add-Type -Name Power -Namespace MmdR7 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if ([MmdR7.Power]::SetThreadExecutionState(2147483649) -eq 0) { throw 'Failed to prevent idle sleep' }
    $awake=$true
    if ($Kind -eq 'Smoke') {
        $runName=Get-RunName $JobId 'smoke'
        $codeDigest=Get-CodeDigest
        $pythonArgs=Get-BaseArgs $runName $stopPath $Experiment
        $pythonArgs += @('--interrupt-after-epoch','1')
        Publish-Job 'smoke-phase-1'
        $first=Get-ChildResult (Join-Path $jobDirectory 'smoke-phase-1') $pythonArgs
        if ((Test-Path -LiteralPath $stopPath) -and $first.Code -eq 75) { $finalCode=75; throw 'User stop requested during smoke phase 1.' }
        if ($first.Code -ne 75) { throw "Smoke phase 1 expected cooperative exit 75, got $($first.Code)." }
        $one=Get-Inspection $runName $stopPath (Join-Path $jobDirectory 'checkpoint-phase-1')
        if (!$one.Valid -or $one.CompletedEpochs -ne 1 -or $one.updates -lt 1 -or $one.optimizer_updates -lt 1) { throw 'Smoke phase 1 checkpoint must prove one full epoch and nonzero EMA/optimizer updates.' }
        if ($one.train_images -ne 2000 -or $one.health_images -ne 600) { throw 'Smoke full-run identity must contain 2000 training and 600 diagnostic images.' }
        $firstStartLine = Select-String -LiteralPath (Join-Path $jobDirectory 'smoke-phase-1/stdout.log') `
            -Pattern '^BT_FULL_START ' | Select-Object -Last 1 -ExpandProperty Line
        if (!$firstStartLine) { throw 'Smoke phase 1 is missing BT_FULL_START evidence.' }
        $firstStart = ($firstStartLine.Substring('BT_FULL_START '.Length) | ConvertFrom-Json)
        if ($firstStart.start_epoch -ne 1 -or $firstStart.updates -ne 0 -or $firstStart.optimizer_updates -ne 0) { throw 'Smoke phase 1 did not start at epoch one with fresh update counters.' }
        Assert-SmokeEpochs $runName 1
        if (Test-Path -LiteralPath $stopPath) { $finalCode=75; throw 'User stop requested between smoke phases.' }
        $pythonArgs=Get-BaseArgs $runName $stopPath $Experiment
        $pythonArgs += @('--resume','--interrupt-after-epoch','2')
        Publish-Job 'smoke-phase-2'
        $second=Get-ChildResult (Join-Path $jobDirectory 'smoke-phase-2') $pythonArgs
        if ((Test-Path -LiteralPath $stopPath) -and $second.Code -eq 75) { $finalCode=75; throw 'User stop requested during smoke phase 2.' }
        if ($second.Code -ne 75) { throw "Smoke phase 2 expected cooperative exit 75, got $($second.Code)." }
        $two=Get-Inspection $runName $stopPath (Join-Path $jobDirectory 'checkpoint-phase-2')
        if (!$two.Valid -or $two.CompletedEpochs -ne 2 -or $two.updates -le $one.updates -or
            $two.optimizer_updates -le $one.optimizer_updates -or $two.elapsed_seconds -le $one.elapsed_seconds) {
            throw 'Smoke phase 2 must advance epoch, EMA updates, optimizer updates, and elapsed fit time.'
        }
        $secondStartLine = Select-String -LiteralPath (Join-Path $jobDirectory 'smoke-phase-2/stdout.log') `
            -Pattern '^BT_FULL_START ' | Select-Object -Last 1 -ExpandProperty Line
        if (!$secondStartLine) { throw 'Smoke phase 2 is missing BT_FULL_START evidence.' }
        $secondStart = ($secondStartLine.Substring('BT_FULL_START '.Length) | ConvertFrom-Json)
        if ($secondStart.start_epoch -ne 2 -or $secondStart.updates -ne $one.updates -or $secondStart.optimizer_updates -ne $one.optimizer_updates) { throw 'Resume did not start at the checkpoint next epoch with restored update counters.' }
        Assert-SmokeEpochs $runName 2
        $checkpointHash=(Get-FileHash -LiteralPath $two.Path -Algorithm SHA256).Hash.ToLowerInvariant()
        [ordered]@{ experiment=$Experiment; run_name=$runName; weights_sha256=$expectedWeightsSha256; checkpoint_sha256=$checkpointHash; code_digest=$codeDigest; train_images=$one.train_images; health_images=$one.health_images; first_updates=$one.updates; first_optimizer_updates=$one.optimizer_updates; resumed_updates=$two.updates; resumed_optimizer_updates=$two.optimizer_updates; epochs=$epochs; first_completed_epochs=1; resumed_completed_epochs=2; first_checkpoint=$one.Path; resumed_checkpoint=$two.Path } |
            ConvertTo-Json | Set-Content -LiteralPath (Join-Path $jobDirectory 'smoke_success.json') -Encoding utf8
        $finalCode=0
    } else {
        Assert-SmokePassed 'R0-full'
        Assert-SmokePassed 'B2Long-full'
        $queue=Invoke-R5AQueue -Experiments @('R0-full','B2Long-full') -Estimates @{ 'R0-full'=4.8; 'B2Long-full'=3.4 } -ExpectedEpochs $epochs `
            -Clock { [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() } -ShouldStop { Test-Path -LiteralPath $stopPath } `
            -Publish {
                param($snapshot)
                $snapshot | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $jobDirectory 'queue.json') -Encoding utf8
                $active = @($snapshot.Experiments.Values | Where-Object { $_.State -in @('RUNNING','RECOVERING') } | Select-Object -First 1)
                if ($active.Count) { Publish-Job $active[0].State $active[0].Id }
            } `
            -Run {
                param($id,$attempt,$checkpoint)
                $runName=Get-RunName $JobId 'train' $id
                $pythonArgs=Get-BaseArgs $runName $stopPath $id
                if ($checkpoint) { $pythonArgs += '--resume' }
                $log=Get-TrainAttemptLogPath $jobDirectory $id ($attempt+1)
                $result=Get-ChildResult $log $pythonArgs
                $all=@(Get-Content -LiteralPath (Join-Path $log 'stdout.log') -Tail 200 -ErrorAction SilentlyContinue)+@(Get-Content -LiteralPath (Join-Path $log 'stderr.log') -Tail 200 -ErrorAction SilentlyContinue)
                $markerPath=Join-Path $repo "runs/rgbdt/$runName/bt_complete.json"
                $complete=$false
                if ($result.Code -eq 0 -and (Test-Path -LiteralPath $markerPath)) {
                    $marker=Get-Content -LiteralPath $markerPath -Raw | ConvertFrom-Json
                    $checkpointPath=Join-Path $repo "runs/rgbdt/$runName/weights/last.pt"
                    $complete=($marker.run -eq $runName -and $marker.completed_epochs -eq $epochs -and
                        $marker.planned_epochs -eq $epochs -and $marker.train_images -eq 2000 -and
                        $marker.initial_weights_sha256 -eq $expectedWeightsSha256 -and (Test-Path -LiteralPath $checkpointPath) -and
                        (Get-FileHash -LiteralPath $checkpointPath -Algorithm SHA256).Hash.ToLowerInvariant() -eq $marker.checkpoint_sha256)
                }
                return @{ Code=$result.Code; EvidenceText=($all -join "`n"); Complete=$complete; CleanupOk=$result.CleanupOk; LogDir=$log; FailedEpoch=$null; RollingEpochSeconds=0 }
            } -Health {
                param($id,$failure)
                $probe=$failure.Classification -in @('CUDA_OOM','NATIVE_CRASH','GPU_UNAVAILABLE')
                $health=Wait-R5AResourceRecovery -PythonPath $pythonPath -WorkingDirectory $repo -Baseline $baseline -CudaProbe:$probe `
                    -LogDirectory (Get-TrainAttemptLogPath $jobDirectory $id 1) -ShouldStop { Test-Path -LiteralPath $stopPath }
                $health | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $jobDirectory ("health-{0}.json" -f $id)) -Encoding utf8
                return $health
            } -Inspect {
                param($id,$attempt)
                $inspectLog=Join-Path $jobDirectory ("checkpoint-recovery-{0}" -f $id)
                $result=Get-Inspection (Get-RunName $JobId 'train' $id) $stopPath $inspectLog $id
                return $result
            }
        $finalCode=$queue.Code
        $finalDetail=$queue.Reason
        $row=$queue.Experiments['R0-full']
        $first = $row.Attempts | Where-Object { $_.Classification -ne 'SUCCESS' } | Select-Object -First 1
        if ($first) {
            $finalDetail += "; first failure $($first.Classification): $($first.Evidence)"
        }
    }
} catch {
    $detail=$_.Exception.Message
    $finalDetail=$detail
    Set-Content -LiteralPath (Join-Path $jobDirectory 'failure.txt') -Value $detail -Encoding utf8
    if ($finalCode -ne 75) { $finalCode=1 }
    Publish-Job $(if($finalCode -eq 75){'stopped'}else{'failed'}) $finalDetail
} finally {
    $state = switch ($finalCode) { 0 { 'completed' } 75 { 'stopped' } default { 'failed' } }
    Publish-Job $state $finalDetail
    Set-Content -LiteralPath (Join-Path $jobDirectory 'exit_code.txt') -Value $finalCode -Encoding Ascii
    if ($awake) { [void][MmdR7.Power]::SetThreadExecutionState(2147483648) }
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
Write-Output "Final exit code: $finalCode"
exit $finalCode
