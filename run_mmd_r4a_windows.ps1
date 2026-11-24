param(
    [Parameter(Mandatory)] [ValidateSet('Preflight', 'Start', 'Run', 'Status')] [string] $Mode
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$repo = $PSScriptRoot
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$dataset = 'datasets/Train2000'
$weights = 'weights/pretrained/yolo11s.pt'
$split = 'runs/val/mmd-r4a-scene-reviewed.json'
$manifests = 'runs/val/mmd-r4a-fold0-manifests'
$task = 'MMD-R4A-Fold0'
$jobLogs = 'runs/val/mmd-r4a-fold0-job-logs'
$runs = @('runs/rgbdt/mmd-r4a-fold0-rgbdt', 'runs/rgbdt/mmd-r4a-fold0-rgb')
$collectOutput = 'runs/val/mmd-r4a-fold0-candidates.json.gz'
$sourceFiles = @(
    'r4a_preflight.py', 'r4a_scene_split.py', 'r4a_quality_geometry.py',
    'r4a_collect_candidates.py', 'train_bt.py', 'r3_long_eval.py',
    'r3_evaluate.py', 'e05_competition_eval.py', 'e06_inference_eval.py',
    'make_results_zip.py', 'postproc_eval.py', 'bt1ab_candidate_eval.py',
    'bt1ab_followup_eval.py', 'multimodal_config.py',
    'ultralytics/engine/trainer.py', 'ultralytics/cfg/default.yaml',
    '.e02-split/multimodal_70_30.yaml',
    '.e02-split/multimodal_train_70.txt', '.e02-split/multimodal_val_30.txt'
)

function Assert-GpuIdle {
    $activeTasks = @(Get-ScheduledTask | Where-Object {
        $_.State -eq 'Running' -and $_.TaskName -ne $task -and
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

function Invoke-FusionProcess([string[]] $PythonArgs, [string] $LogDir) {
    $cli = $PythonArgs -join ' '
    $command = '/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u {1}"' -f $conda, $cli
    $process = Start-Process -FilePath $env:ComSpec -ArgumentList $command -WorkingDirectory $repo `
        -NoNewWindow -RedirectStandardOutput "$LogDir/stdout.log" -RedirectStandardError "$LogDir/stderr.log" -Wait -PassThru
    $process.Refresh()
    return $process.ExitCode
}

function Invoke-Preflight([string] $LogDir) {
    Get-Item -LiteralPath (@($conda, $dataset, $weights, $split) + $sourceFiles) | Out-Null
    Assert-GpuIdle
    $env:YOLO_OFFLINE = 'true'
    $env:YOLO_AUTOINSTALL = 'false'
    $env:PYTHONIOENCODING = 'utf-8'
    New-Item -Path $LogDir -ItemType Directory -ErrorAction Stop | Out-Null
    $code = Invoke-FusionProcess -LogDir $LogDir -PythonArgs @(
        'r4a_preflight.py', '--dataset', $dataset, '--weights', $weights, '--split', $split
    )
    Set-Content -LiteralPath "$LogDir/exit_code.txt" -Value $code -Encoding Ascii
    if ($code -ne 0) { throw "R4-A Python preflight failed ($code); see $LogDir" }
}

if ($Mode -eq 'Status') {
    $scheduled = Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
    if ($null -eq $scheduled) { Write-Output "Task not registered: $task"; exit 0 }
    $scheduled | Select-Object TaskName, State
    if (Test-Path -LiteralPath "$jobLogs/exit_code.txt") {
        Write-Output "Final exit code: $((Get-Content -LiteralPath "$jobLogs/exit_code.txt" -Raw).Trim())"
    }
    Write-Output "Logs: $jobLogs; training logs: $($runs[0])-logs, $($runs[1])-logs; collection logs: runs/val/mmd-r4a-fold0-collect-logs"
    exit 0
}

$preflightLogDir = "runs/val/mmd-r4a-preflight-logs-$(Get-Date -Format 'yyyyMMdd-HHmmss')-$PID"
if ($Mode -eq 'Preflight') {
    Invoke-Preflight -LogDir $preflightLogDir
    Write-Output 'R4-A preflight passed; no workload was started.'
    Write-Output "Preflight logs: $preflightLogDir/stdout.log and $preflightLogDir/stderr.log"
    exit 0
}

if ($Mode -eq 'Start') {
    Invoke-Preflight -LogDir $preflightLogDir
    if ((Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue).State -eq 'Running') {
        throw "Scheduled task is already running: $task"
    }
    $outputs = @($manifests, $collectOutput, $jobLogs,
                 "$($runs[0])-logs", "$($runs[1])-logs",
                 'runs/val/mmd-r4a-fold0-collect-logs',
                 'runs/val/mmd-r4a-fold0-prepare-logs') + $runs
    $existing = @($outputs | Where-Object { Test-Path -LiteralPath $_ })
    if ($existing.Count) { throw "Refusing to overwrite existing R4-A outputs: $($existing -join ', ')" }
    $engine = (Get-Process -Id $PID).Path
    $arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run' -f $PSCommandPath
    $action = New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $task
    Write-Output "Scheduled task started: $task"
    Write-Output "Run log: $jobLogs/job.log"
    Write-Output "Final exit code: $jobLogs/exit_code.txt"
    Write-Output "Stage logs: $($runs[0])-logs, $($runs[1])-logs, runs/val/mmd-r4a-fold0-collect-logs"
    Write-Output "Preflight logs: $preflightLogDir/stdout.log and stderr.log"
    exit 0
}

if ($Mode -eq 'Run') {
    New-Item -Path $jobLogs -ItemType Directory -ErrorAction Stop | Out-Null
    $jobLog = Join-Path $jobLogs 'job.log'
    $finalCode = 1
    $lastStageCode = 1
    $gpuLock = [Threading.Mutex]::new($false, 'Local\MMD-R3-GPU')
    $ownsGpuLock = $false
    $sleepPrevented = $false
    try {
        try { $ownsGpuLock = $gpuLock.WaitOne(0) }
        catch [Threading.AbandonedMutexException] { $ownsGpuLock = $true }
        if (!$ownsGpuLock) { throw 'Another R3/R4 workload holds the common GPU lock' }
        Invoke-Preflight -LogDir "$jobLogs/preflight"

        Add-Type -Name Power -Namespace MmdR4A -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint flags);
'@
        if ([MmdR4A.Power]::SetThreadExecutionState(2147483649) -eq 0) { throw 'Failed to prevent idle sleep' }
        $sleepPrevented = $true

        function Invoke-R4AStage([string]$LogDir, [string[]]$PythonArgs) {
            $script:lastStageCode = 1
            New-Item -Path $LogDir -ItemType Directory -ErrorAction Stop | Out-Null
            Add-Content -LiteralPath $jobLog -Value "[$([DateTime]::UtcNow.ToString('o'))] start $($PythonArgs -join ' ')"
            $stageCode = 1
            try {
                $stageCode = Invoke-FusionProcess -LogDir $LogDir -PythonArgs $PythonArgs
            } finally {
                $script:lastStageCode = $stageCode
                Set-Content -LiteralPath "$LogDir/exit_code.txt" -Value $stageCode -Encoding Ascii
                Add-Content -LiteralPath $jobLog -Value "[$([DateTime]::UtcNow.ToString('o'))] exit $stageCode $LogDir"
            }
            if ($stageCode -ne 0) { throw "R4-A stage failed ($stageCode): $LogDir" }
        }

        Invoke-R4AStage -LogDir 'runs/val/mmd-r4a-fold0-prepare-logs' -PythonArgs @(
            'r4a_scene_split.py', 'prepare', '--split', $split, '--output', $manifests
        )
        $common = @(
            '--dataset', $dataset, '--weights', $weights,
            '--weights-url', 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt',
            '--train-list', "$manifests/fit.txt", '--val-list', "$manifests/select.txt",
            '--imgsz', '1024', '--batch', '4', '--epochs', '60', '--seed', '0', '--fixed-adamw'
        )
        foreach ($modality in @('rgbdt', 'rgb')) {
            $name = "mmd-r4a-fold0-$modality"
            Invoke-R4AStage -LogDir "runs/rgbdt/$name-logs" -PythonArgs (@(
                'train_bt.py', '--modality', $modality, '--name', $name
            ) + $common)
        }
        Invoke-R4AStage -LogDir 'runs/val/mmd-r4a-fold0-collect-logs' -PythonArgs @(
            'r4a_collect_candidates.py', '--split', $split, '--dataset', $dataset,
            '--rgbdt-run', $runs[0], '--rgb-run', $runs[1], '--output', $collectOutput
        )
        $finalCode = 0
    } catch {
        Add-Content -LiteralPath $jobLog -Value "[$([DateTime]::UtcNow.ToString('o'))] failure $($_.Exception.Message)"
        $finalCode = if ($lastStageCode -ne 0) { $lastStageCode } else { 1 }
    } finally {
        if ($sleepPrevented) { [void][MmdR4A.Power]::SetThreadExecutionState(2147483648) }
        Set-Content -LiteralPath "$jobLogs/exit_code.txt" -Value $finalCode -Encoding Ascii
        if ($ownsGpuLock) { $gpuLock.ReleaseMutex() }
        $gpuLock.Dispose()
    }
    exit $finalCode
}
