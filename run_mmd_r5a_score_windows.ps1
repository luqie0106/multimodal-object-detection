#Requires -Version 7.0
param(
    [Parameter(Mandatory)]
    [ValidateSet('Start', 'Run', 'Status', 'Stop')]
    [string] $Mode,
    [ValidateSet('A0', 'A1', 'A2', 'A3', 'A4', 'A5')]
    [string[]] $Experiments = @('A0', 'A1', 'A2', 'A3', 'A4', 'A5'),
    [ValidateRange(2, 10000)]
    [int] $BootstrapRepeats = 300,
    [string] $JobLogDirectory,
    [string] $ExperimentCsv
)

$ErrorActionPreference = 'Stop'
$repo = $PSScriptRoot
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$fusion = 'C:\Users\96451\.conda\envs\fusion'
$taskName = 'MMD-R5A-Score'
$jobLogs = 'runs/val/mmd-r5a-score-job-logs'
$jobLogPointer = 'runs/val/mmd-r5a-score-job-current.txt'
$candidateRoot = 'runs/val/mmd-r5a/candidates'
$output = "runs/val/mmd-r5a/results-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
$stopFile = 'runs/val/mmd-r5a-score.stop'
$split = 'runs/val/mmd-r5a-split.json'
$sources = @('r5a_collect_candidates.py', 'r5a_evaluate.py', 'r5a_train.py', 'mmd_r5a_experiments.json',
    'r5a_p2.py', 'train_bt.py', 'multimodal_config.py', 'e05_competition_eval.py', 'e06_inference_eval.py',
    'r3_long_eval.py', 'r4b_evaluate.py', 'bt1ab_candidate_eval.py', 'make_results_zip.py',
    'ultralytics/data/multimodal.py', 'ultralytics/data/dataset.py',
    'ultralytics/data/build.py', 'ultralytics/data/loaders.py', 'ultralytics/utils/tal.py')
Set-Location -LiteralPath $repo
if ($JobLogDirectory) { $jobLogs = $JobLogDirectory }
elseif ($Mode -eq 'Status' -and (Test-Path -LiteralPath $jobLogPointer)) {
    $jobLogs = (Get-Content -LiteralPath $jobLogPointer -Raw).Trim()
}

function Assert-GpuIdle {
    $activeTasks = @(Get-ScheduledTask | Where-Object {
        $_.State -eq 'Running' -and $_.TaskName -ne $taskName -and
        ($_.TaskName -like 'MMD-*' -or $_.TaskName -like 'R3-*')
    })
    $compute = @(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0) { throw 'Unable to query GPU compute processes' }
    $gpuPids = @($compute | Where-Object { $_ -match '^\s*\d+\s*$' } | ForEach-Object { [int]$_ })
    $busy = @(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object {
        $_.Id -in $gpuPids -and $_.ProcessName -match '^python(w|\d+(\.\d+)*)?$'
    })
    if ($activeTasks.Count -or $busy.Count) {
        throw "MMD GPU workload active. Tasks: $($activeTasks.TaskName -join ', '); GPU Python PIDs: $($busy.Id -join ', ')"
    }
}

function Write-ScoreState([string]$State, [string]$Experiment = '', [string]$Detail = '') {
    New-Item -ItemType Directory -Path $jobLogs -Force | Out-Null
    [ordered]@{ updated_utc = [DateTime]::UtcNow.ToString('o'); state = $State; experiment = $Experiment;
        remaining_queue = @($script:queue); stage_logs = @($script:stageLogDirs); detail = $Detail } |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $jobLogs 'status.json') -Encoding utf8
}

function Invoke-LoggedPython([string]$Label, [string[]]$PythonArgs, [switch]$Gpu) {
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $logDir = "runs/val/mmd-r5a-score-$Label-$stamp-logs"
    if (Test-Path -LiteralPath $logDir) { throw "Refusing to overwrite $logDir" }
    New-Item -ItemType Directory -Path $logDir | Out-Null
    if ($script:stageLogDirs) { $script:stageLogDirs.Add($logDir) }
    $quotedArgs = ($PythonArgs | ForEach-Object { '"{0}"' -f ($_ -replace '"', '""') }) -join ' '
    $command = '/d /s /c ""{0}" run --no-capture-output -p "{1}" python -B -u {2}"' -f $conda, $fusion, $quotedArgs
    $process = Start-Process -FilePath $env:ComSpec -ArgumentList $command -WorkingDirectory $repo -NoNewWindow `
        -RedirectStandardOutput (Join-Path $logDir 'stdout.log') -RedirectStandardError (Join-Path $logDir 'stderr.log') -PassThru
    $telemetryPath = Join-Path $logDir 'telemetry.csv'
    while (!$process.WaitForExit(30000)) {
        if ($Gpu) {
            try {
                $memory = Get-CimInstance -ClassName Win32_PerfFormattedData_PerfOS_Memory
                $gpuText = nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu,clocks.gr,clocks.mem --format=csv,noheader,nounits 2>$null
                $gpuFields = if ($LASTEXITCODE -eq 0 -and $gpuText) { @(([string]$gpuText).Split(',') | ForEach-Object { $_.Trim() }) } else { @() }
                [pscustomobject]@{
                    sampled_utc = [DateTime]::UtcNow.ToString('o')
                    commit_used_mib = [Math]::Round($memory.CommittedBytes / 1MB, 1)
                    commit_limit_mib = [Math]::Round($memory.CommitLimit / 1MB, 1)
                    gpu_memory_used_mib = if ($gpuFields.Count -ge 2) { $gpuFields[1] } else { '' }
                    gpu_memory_total_mib = if ($gpuFields.Count -ge 3) { $gpuFields[2] } else { '' }
                    gpu_utilization_pct = if ($gpuFields.Count -ge 4) { $gpuFields[3] } else { '' }
                    gpu_power_w = if ($gpuFields.Count -ge 5) { $gpuFields[4] } else { '' }
                    gpu_temperature_c = if ($gpuFields.Count -ge 6) { $gpuFields[5] } else { '' }
                    gpu_graphics_clock_mhz = if ($gpuFields.Count -ge 7) { $gpuFields[6] } else { '' }
                    gpu_memory_clock_mhz = if ($gpuFields.Count -ge 8) { $gpuFields[7] } else { '' }
                } | Export-Csv -LiteralPath $telemetryPath -NoTypeInformation -Append
                Write-ScoreState 'running' $script:currentExperiment
            } catch {
                Add-Content -LiteralPath (Join-Path $logDir 'telemetry_errors.log') -Value "[$([DateTime]::UtcNow.ToString('o'))] $($_.Exception.Message)"
            }
        }
    }
    $process.Refresh()
    $code = $process.ExitCode
    Set-Content -LiteralPath (Join-Path $logDir 'exit_code.txt') -Value $code -Encoding Ascii
    return @{ Code = $code; LogDir = $logDir }
}

if ($Mode -eq 'Status') {
    $task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($task) { $task | Select-Object TaskName, State } else { Write-Output "Task not registered: $taskName" }
    if (Test-Path -LiteralPath (Join-Path $jobLogs 'status.json')) { Get-Content -LiteralPath (Join-Path $jobLogs 'status.json') }
    if (Test-Path -LiteralPath (Join-Path $jobLogs 'exit_code.txt')) {
        Write-Output "Final exit code: $((Get-Content -LiteralPath (Join-Path $jobLogs 'exit_code.txt') -Raw).Trim())"
    }
    Write-Output 'Stage logs: runs/val/mmd-r5a-score-*-logs'
    exit 0
}

if ($Mode -eq 'Stop') {
    New-Item -ItemType Directory -Path (Split-Path -Parent $stopFile) -Force | Out-Null
    Set-Content -LiteralPath $stopFile -Value 'stop requested' -Encoding utf8
    Write-Output "Candidate collection will stop between experiments. Marker: $stopFile"
    exit 0
}

if ($Mode -eq 'Start') {
    Get-Item -LiteralPath (@($conda, $split, 'datasets/Train2000', 'mmd_r5a_experiments.json') + $sources) | Out-Null
    foreach ($id in $Experiments) {
        Get-Item -LiteralPath "runs/rgbdt/mmd-r5a-$($id.ToLowerInvariant())/r5a_complete.json" | Out-Null
    }
    if ((Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue).State -eq 'Running') { throw 'R5-A scoring task is already running.' }
    Assert-GpuIdle
    $jobLogs = "runs/val/mmd-r5a-score-job-$(Get-Date -Format 'yyyyMMdd-HHmmss')-logs"
    Set-Content -LiteralPath $jobLogPointer -Value $jobLogs -Encoding utf8
    if (Test-Path -LiteralPath $stopFile) { Remove-Item -LiteralPath $stopFile -Force }
    $engine = (Get-Process -Id $PID).Path
    $experimentCsv = $Experiments -join ','
    $arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -ExperimentCsv {1} -BootstrapRepeats {2} -JobLogDirectory "{3}"' -f $PSCommandPath, $experimentCsv, $BootstrapRepeats, $jobLogs
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
    $action = New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $taskName
    Write-Output "Scheduled task started: $taskName"
    Write-Output "State: $jobLogs/status.json"
    Write-Output 'Stage logs: runs/val/mmd-r5a-score-*-logs'
    Write-Output "Final exit code: $jobLogs/exit_code.txt"
    exit 0
}

New-Item -ItemType Directory -Path $jobLogs -ErrorAction Stop | Out-Null
$Experiments = @($ExperimentCsv.Split(',') | ForEach-Object { $_.Trim() })
foreach ($id in $Experiments) {
    if ($id -notin @('A0', 'A1', 'A2', 'A3', 'A4', 'A5')) { throw "Invalid experiment ID: $id" }
}
$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$env:PYTHONIOENCODING = 'utf-8'
$gpuLock = [Threading.Mutex]::new($false, 'Local\MMD-R5A-GPU')
$ownsGpuLock = $false
$sleepPrevented = $false
$finalCode = 1
$script:stageLogDirs = [System.Collections.Generic.List[string]]::new()
try {
    $ownsGpuLock = $gpuLock.WaitOne(0)
    if (!$ownsGpuLock) { throw 'Another R5-A workload holds the GPU lock' }
    Assert-GpuIdle
    Add-Type -Name Power -Namespace MmdR5AScore -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint flags);
'@
    if ([MmdR5AScore.Power]::SetThreadExecutionState(2147483649) -eq 0) { throw 'Failed to prevent idle sleep' }
    $sleepPrevented = $true
    $script:queue = @($Experiments)
    foreach ($id in $Experiments) {
        if (Test-Path -LiteralPath $stopFile) { $finalCode = 75; break }
        $script:currentExperiment = $id
        $slug = "mmd-r5a-$($id.ToLowerInvariant())"
        $cache = "$candidateRoot/$id.json.gz"
        $candidateDir = Split-Path -Parent $cache
        New-Item -ItemType Directory -Path $candidateDir -Force | Out-Null
        $script:queue = @($Experiments | Where-Object { $_ -ne $id })
        Write-ScoreState 'collecting_or_validating_candidates' $id
        $result = Invoke-LoggedPython -Label "candidates-$id" -Gpu -PythonArgs @(
            'r5a_collect_candidates.py', '--experiment', $id, '--run', "runs/rgbdt/$slug",
            '--split', $split, '--dataset', 'datasets/Train2000', '--output', $cache, '--device', '0'
        )
        if ($result.Code -ne 0) { throw "Candidate collection or cache validation failed for $id ($($result.Code)); see $($result.LogDir)" }
        if (Test-Path -LiteralPath $stopFile) { $finalCode = 75; break }
    }
    if ($finalCode -eq 75) { Write-ScoreState 'stopped' $script:currentExperiment 'Stop requested between models.' }
    else {
        if ($ownsGpuLock) {
            $gpuLock.ReleaseMutex()
            $ownsGpuLock = $false
        }
        if ($sleepPrevented) {
            [void][MmdR5AScore.Power]::SetThreadExecutionState(2147483648)
            $sleepPrevented = $false
        }
        Write-ScoreState 'evaluating_cpu' ''
        $evalOutput = "$output"
        $evalArgs = @('r5a_evaluate.py', '--experiments') + $Experiments + @('--output', $evalOutput, '--bootstrap-repeats', [string]$BootstrapRepeats)
        $result = Invoke-LoggedPython -Label 'evaluation' -PythonArgs $evalArgs
        if ($result.Code -ne 0) { throw "R5-A evaluation failed ($($result.Code)); see $($result.LogDir)" }
        $finalCode = 0
        Write-ScoreState 'completed' '' "Results: $evalOutput"
    }
} catch {
    $_ | Out-String | Add-Content -LiteralPath (Join-Path $jobLogs 'job.log') -Encoding utf8
    Write-ScoreState 'failed' $script:currentExperiment $_.Exception.Message
    $finalCode = 1
} finally {
    Set-Content -LiteralPath (Join-Path $jobLogs 'exit_code.txt') -Value $finalCode -Encoding Ascii
    if ($sleepPrevented) { [void][MmdR5AScore.Power]::SetThreadExecutionState(2147483648) }
    if ($ownsGpuLock) { $gpuLock.ReleaseMutex() }
    $gpuLock.Dispose()
}
exit $finalCode
