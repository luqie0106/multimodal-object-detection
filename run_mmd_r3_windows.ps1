param(
    [Parameter(Mandatory)] [ValidateSet('Diagnose', 'Smoke', 'CheckSmoke', 'Train', 'Resume', 'Score')] [string] $Mode,
    [ValidateSet('B2', 'B2Long', 'R0', 'R1')] [string] $Experiment = 'B2',
    [ValidateRange(1, 2147483647)] [int] $SmokeAttempt = 1,
    [ValidateRange(1, 2147483647)] [int] $ResumeAttempt = 1,
    [string] $Until,
    [switch] $Run
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$repo = $PSScriptRoot
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$dataset = 'datasets/Train2000'
$weights = 'weights/pretrained/yolo11s.pt'
$url = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt'
$expectedWeightsHash = '85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5'
$spec = @{
    B2 = @{ Seed = 1; Size = 1024; Epochs = 60; Smoke = 1; Hours = '1.7'; SmokeHours = '0.12' }
    B2Long = @{ Seed = 1; Size = 1024; Epochs = 150 }
    R0 = @{ Seed = 0; Size = 1024; Epochs = 150; Smoke = 1; SmokeHours = '0.12' }
    R1 = @{ Seed = 0; Size = 1280; Epochs = 150; Smoke = 6; SmokeHours = '0.35' }
}[$Experiment]
$experimentName = if ($Experiment -eq 'B2Long') { 'b2' } else { $Experiment.ToLowerInvariant() }
$name = "mmd-r3-$experimentName-rgb-$($spec.Size)-b4-$($spec.Epochs)ep-seed$($spec.Seed)"
$trainDir = "runs/rgbdt/$name"
$smokeDir = "$trainDir-smoke"
if ($SmokeAttempt -gt 1) { $smokeDir += "-retry$($SmokeAttempt - 1)" }

function Get-SmokePeak {
    if ($Experiment -eq 'B2Long') {
        # Original seed1 run and matching 150-epoch seed0 run already exercised the GPU.
        $peak = 0
        foreach ($reference in @(
            @{ Name = 'mmd-r3-b2-rgb-1024-b4-60ep-seed1'; Epochs = 60 },
            @{ Name = 'mmd-r3-r0-rgb-1024-b4-150ep-seed0'; Epochs = 150 }
        )) {
            $path = "runs/rgbdt/$($reference.Name)"
            $logs = "$path-logs"
            $rows = @(Import-Csv -LiteralPath "$path/results.csv")
            $log = Get-Content -LiteralPath "$logs/stdout.log" -Raw
            if ((Get-Content -LiteralPath "$logs/exit_code.txt" -Raw).Trim() -ne '0' -or
                $rows.Count -ne $reference.Epochs -or
                [int]$rows[-1].epoch -ne $reference.Epochs -or
                $log -notmatch 'AdamW\(lr=0\.000625, momentum=0\.9\)' -or
                $log -notmatch 'Validating [^\r\n]*best\.pt') {
                throw "Previous matching training not verified: $path"
            }
            $samples = [regex]::Matches($log, "BT epoch=(\d+)/$($reference.Epochs), [^\r\n]*batch=4, [^\r\n]*peak_reserved=(\d+) MiB")
            $observed = ($samples | ForEach-Object { [int]$_.Groups[2].Value } | Measure-Object -Maximum).Maximum
            if ($observed -le 0) { throw "Missing historical GPU memory samples: $path" }
            $peak = [Math]::Max($peak, $observed)
        }
        return [int]$peak
    }
    $smokeLogs = "$smokeDir-logs"
    if ((Get-Content -LiteralPath "$smokeLogs/exit_code.txt" -Raw).Trim() -ne '0') {
        throw "Smoke failed: $smokeLogs"
    }
    $log = Get-Content -LiteralPath "$smokeLogs/stdout.log" -Raw
    if ($log -notmatch "BT smoke passed $($spec.Smoke) fit epoch\(s\): AMP=on, batch=4,") {
        throw "Missing successful fit-smoke marker: $smokeLogs"
    }
    $samples = [regex]::Matches($log, "BT epoch=(\d+)/$($spec.Epochs), [^\r\n]*batch=4, [^\r\n]*peak_reserved=(\d+) MiB")
    $epochs = @($samples | ForEach-Object { [int]$_.Groups[1].Value } | Sort-Object -Unique)
    $peak = ($samples | ForEach-Object { [int]$_.Groups[2].Value } | Measure-Object -Maximum).Maximum
    if (($epochs -join ',') -ne ((1..$spec.Smoke) -join ',') -or $peak -le 0) {
        throw "Missing complete smoke memory samples: $smokeLogs"
    }
    return [int]$peak
}

if ($Mode -eq 'CheckSmoke') {
    Get-SmokePeak
    exit 0
}
$formal = $Experiment -ne 'B2' -and $Mode -in @('Train', 'Resume')
$bounded = $formal -and ($Experiment -ne 'B2Long' -or $Until)
if ($Mode -eq 'Resume' -and !$formal) { throw 'Resume is available only for long training' }
if ($Experiment -eq 'B2Long' -and $Mode -eq 'Smoke') { throw 'B2Long uses verified prior training via CheckSmoke' }
if ($bounded) {
    $deadline = [DateTimeOffset]::Parse($Until)
    if ([DateTimeOffset]::Now.AddMinutes(5) -ge $deadline) { throw 'GPU deadline is too close or has passed' }
}
$scoreDir = "runs/val/$name"
$sources = @('train_bt.py', 'run_mmd_r3_windows.ps1', 'ultralytics/engine/trainer.py', 'ultralytics/cfg/default.yaml')
$inputs = @($weights, '.e02-split/multimodal_train_70.txt', '.e02-split/multimodal_val_30.txt')
if ($Mode -in @('Diagnose', 'Score')) {
    $output = $scoreDir
    if ($Mode -eq 'Diagnose') { $output = 'runs/val/mmd-r3-candidate-diagnostics' }
    $entry = 'r3_evaluate.py'
    $inputs += @('runs/val/bt1ab-candidate-eval/candidates.json.gz',
                 'runs/val/bt1-followups/tta/a1024_flip.json.gz',
                 'runs/val/bt1-followups/tta/comparison.json')
    if ($Mode -eq 'Diagnose') { $inputs += 'runs/val/bt1-followups/nms/nms_candidates.json.gz' }
    $cli = '"{0}" --output "{1}" --dataset "{2}"' -f $entry, $output, $dataset
    $sources += @($entry, 'make_results_zip.py', 'e05_competition_eval.py', 'e06_inference_eval.py',
                  'postproc_eval.py', 'bt1ab_candidate_eval.py', 'bt1ab_followup_eval.py')
    if ($Mode -eq 'Score') {
        $checkpoint = "$trainDir/weights/best.pt"
        $cli += ' --checkpoint "{0}"' -f $checkpoint
        $inputs += $checkpoint
    }
} else {
    $entry = 'train_bt.py'
    $output = $trainDir
    $hours = $spec.Hours
    if ($Mode -eq 'Smoke') {
        $name = [IO.Path]::GetFileName($smokeDir)
        $output = $smokeDir
        $hours = $spec.SmokeHours
    }
    $cli = '"{0}" --weights "{1}" --weights-url "{2}" --modality rgb --name "{3}" --dataset "{4}" --epochs {5} --imgsz {6} --batch 4 --seed {7}' -f $entry, $weights, $url, $name, $dataset, $spec.Epochs, $spec.Size, $spec.Seed
    if ($hours) { $cli += ' --max-fit-hours {0}' -f $hours }
    if ($Experiment -ne 'B2') { $cli += ' --fixed-adamw' }
    if ($Mode -eq 'Smoke') { $cli += ' --smoke-fit-epochs {0}' -f $spec.Smoke }
    if ($formal) { $cli += ' --stop-file "runs/r3-trains.stop"' }
    if ($bounded) { $cli += ' --deadline-utc {0}' -f $deadline.ToUnixTimeSeconds() }
    if ($Mode -eq 'Resume') {
        $cli += ' --resume'
        $inputs += "$trainDir/weights/last.pt"
    }
}
$task = "MMD-$([IO.Path]::GetFileName($output))-$Mode"
$logs = Join-Path $repo "$output-logs"
if ($Mode -eq 'Resume') {
    $task += "-$ResumeAttempt"
    $logs = Join-Path $repo "$output-resume$ResumeAttempt-logs"
}
$stdout = Join-Path $logs 'stdout.log'
$stderr = Join-Path $logs 'stderr.log'
$exitFile = Join-Path $logs 'exit_code.txt'

function Assert-GpuIdle {
    if ($Mode -eq 'Diagnose') { return }
    $activeTasks = @(Get-ScheduledTask | Where-Object {
        $_.State -eq 'Running' -and $_.TaskName -ne $task -and
        (($_.TaskName -like 'MMD-*' -and $_.TaskName -notlike '*-Diagnose') -or
         ($Experiment -eq 'B2Long' -and $_.TaskName -like 'R3-R0-R1-*'))
    })
    $compute = @(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0) { throw 'Unable to query GPU compute processes' }
    # WDDM can list graphics clients. Only Python PIDs present in the GPU list indicate an active Python workload.
    $gpuPids = @($compute | Where-Object { $_ -match '^\s*\d+\s*$' } | ForEach-Object { [int]$_ })
    $busy = @(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object {
        $_.Id -in $gpuPids -and $_.ProcessName -match '^python(w|\d+(\.\d+)*)?$'
    })
    if ($activeTasks.Count -or $busy.Count) {
        throw "MMD GPU workload active. MMD tasks: $($activeTasks.TaskName -join ', '); GPU Python PIDs: $($busy.Id -join ', ')"
    }
}

if (($Mode -ne 'Resume' -and (Test-Path -LiteralPath $output)) -or (Test-Path -LiteralPath $logs)) {
    throw "Output or log directory already exists for $task"
}

if (!$Run) {
    Get-Item -LiteralPath (@($conda, $dataset) + $sources + $inputs) | Out-Null
    Assert-GpuIdle
    $arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode {1} -Experiment {2} -SmokeAttempt {3} -ResumeAttempt {4} -Run' -f $PSCommandPath, $Mode, $Experiment, $SmokeAttempt, $ResumeAttempt
    if ($bounded) { $arguments += ' -Until "{0}"' -f $deadline.ToString('o') }
    $action = New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path `
        -Argument $arguments `
        -WorkingDirectory $repo
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $limit = if ($formal) { [TimeSpan]::Zero } else { New-TimeSpan -Hours 5 }
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew `
        -ExecutionTimeLimit $limit
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings | Out-Null
    Start-ScheduledTask -TaskName $task
    Write-Output "Scheduled task started: $task"
    Write-Output "stdout: $stdout"
    Write-Output "stderr: $stderr"
    Write-Output "exit code file: $exitFile"
    return
}

New-Item -Path $logs -ItemType Directory | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$command = '/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u {1}"' -f $conda, $cli
$code = 1
$gpuLock = $null
$ownsGpuLock = $false
try {
    if ($Mode -ne 'Diagnose') {
        $gpuLock = [Threading.Mutex]::new($false, 'Local\MMD-R3-GPU')
        try { $ownsGpuLock = $gpuLock.WaitOne(0) }
        catch [Threading.AbandonedMutexException] { $ownsGpuLock = $true }
        if (!$ownsGpuLock) { throw 'Another R3 workload holds the GPU lock' }
    }
    Assert-GpuIdle
    if ($Mode -eq 'Train' -or $Mode -eq 'Resume') { Get-SmokePeak | Out-Null }
    if ($Mode -eq 'Score') {
        $trainExit = (Get-Content -LiteralPath "$trainDir-logs/exit_code.txt" -Raw).Trim()
        if ($trainExit -ne '0' -and
            (Get-Content -LiteralPath "$trainDir-resume$ResumeAttempt-logs/exit_code.txt" -Raw).Trim() -ne '0') {
            throw 'Training did not exit successfully'
        }
    }
    if ((Get-FileHash -LiteralPath $weights).Hash -ne $expectedWeightsHash) {
        throw 'YOLO11s initialization differs from the BT1-B checkpoint'
    }
    # Optional Mac HEAD at sync time. File hashes identify the actual inputs, including uncommitted edits.
    $gitHead = $null
    $sourceCommit = 'runs/r3-source-commit.txt'
    if (Test-Path -LiteralPath $sourceCommit -PathType Leaf) {
        $sha = ([string](Get-Content -LiteralPath $sourceCommit -Raw)).Trim()
        if ($sha -match '^(?:[0-9a-f]{40}|[0-9a-f]{64})$') { $gitHead = $sha }
    }
    @{
        git_head = $gitHead
        command = "python -B -u $cli"
        started_utc = [DateTime]::UtcNow.ToString('o')
        sha256 = @(Get-FileHash -LiteralPath ($sources + $inputs) | Select-Object Path, Hash)
    } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $logs 'provenance.json') -Encoding utf8
    $process = Start-Process -FilePath $env:ComSpec -ArgumentList $command -WorkingDirectory $repo -NoNewWindow `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr -Wait -PassThru
    $process.Refresh()
    $code = $process.ExitCode
    if ($formal -and $code -eq 0) {
        $code = 77
        if ([int]((Import-Csv -LiteralPath "$trainDir/results.csv" | Select-Object -Last 1).epoch) -ne $spec.Epochs) {
            throw 'Training exited before reaching 150 epoch'
        }
        $code = 0
    }
} catch {
    $_ | Out-String | Add-Content -LiteralPath $stderr -Encoding utf8
} finally {
    Set-Content -LiteralPath $exitFile -Value $code -Encoding Ascii
    if ($ownsGpuLock) { $gpuLock.ReleaseMutex() }
    if ($null -ne $gpuLock) { $gpuLock.Dispose() }
}
exit $code
