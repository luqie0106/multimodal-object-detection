param(
    [ValidatePattern('^[A-Za-z0-9-]+$')] [string] $RunId = 'mmd-r3-r0r1-b2long-150ep-score',
    [switch] $Preflight,
    [switch] $Run
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$repo = $PSScriptRoot
$engine = (Get-Process -Id $PID).Path
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$task = "MMD-$RunId"
$output = "runs/val/$RunId"
$logs = "$output-logs"
$stop = "$logs/stop.request"
$sources = @('r3_long_eval.py', 'r3_evaluate.py', 'make_results_zip.py', 'e05_competition_eval.py',
             'e06_inference_eval.py', 'postproc_eval.py', 'bt1ab_candidate_eval.py', 'bt1ab_followup_eval.py',
             'run_mmd_r3_long_score_windows.ps1')
$inputs = @('.e02-split/multimodal_val_30.txt',
            'runs/val/bt1ab-candidate-eval/candidates.json.gz',
            'runs/val/bt1-followups/tta/a1024_flip.json.gz',
            'runs/val/bt1-followups/tta/comparison.json',
            'runs/val/mmd-r3-b2-rgb-1024-b4-60ep-seed1/comparison.json',
            'runs/val/mmd-r3-b2-rgb-1024-b4-60ep-seed1/replacement_candidates.json.gz')

function Assert-GpuIdle {
    $active = @(Get-ScheduledTask | Where-Object {
        $_.State -eq 'Running' -and $_.TaskName -ne $task -and
        (($_.TaskName -like 'MMD-*' -and $_.TaskName -notlike '*-Diagnose') -or
         $_.TaskName -like 'R3-R0-R1-*' -or $_.TaskName -eq 'R3-B2Long-Train')
    })
    $compute = @(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0) { throw 'Unable to query GPU compute processes' }
    $gpuPids = @($compute | Where-Object { $_ -match '^\s*\d+\s*$' } | ForEach-Object { [int]$_ })
    $busy = @(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object {
        $_.Id -in $gpuPids -and $_.ProcessName -match '^python(w|\d+(\.\d+)*)?$'
    })
    if ($active.Count -or $busy.Count) {
        throw "GPU occupied. MMD tasks: $($active.TaskName -join ', '); GPU Python PIDs: $($busy.Id -join ', ')"
    }
}

Get-Item -LiteralPath (@($conda, 'datasets/Train2000') + $sources + $inputs) | Out-Null
if ($Preflight) {
    nvidia-smi
    Get-PSDrive -Name (Get-Item -LiteralPath $repo).PSDrive.Name | Select-Object Name, Used, Free
    Assert-GpuIdle
    $env:YOLO_OFFLINE = 'true'
    $env:YOLO_AUTOINSTALL = 'false'
    & $conda run --no-capture-output -n fusion python -B -u r3_long_eval.py --audit-only
    exit $LASTEXITCODE
}

if ((Test-Path -LiteralPath $output) -or (Test-Path -LiteralPath $logs)) {
    throw "Output or log directory already exists: $RunId"
}
if (!$Run) {
    Assert-GpuIdle
    $action = New-ScheduledTaskAction -Execute $engine `
        -Argument ('-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -RunId "{1}" -Run' -f $PSCommandPath, $RunId) `
        -WorkingDirectory $repo
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 2)
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings | Out-Null
    Start-ScheduledTask -TaskName $task
    Write-Output "Scheduled task started: $task"
    Write-Output "stdout: $logs/stdout.log"
    Write-Output "stderr: $logs/stderr.log"
    Write-Output "exit code file: $logs/exit_code.txt"
    return
}

New-Item -Path $logs -ItemType Directory | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$code = 1
$lock = $null
$ownsLock = $false
try {
    $lock = [Threading.Mutex]::new($false, 'Local\MMD-R3-GPU')
    try { $ownsLock = $lock.WaitOne(0) }
    catch [Threading.AbandonedMutexException] { $ownsLock = $true }
    if (!$ownsLock) { throw 'Another R3 workload holds the GPU lock' }
    Assert-GpuIdle
    $cli = 'r3_long_eval.py --output "{0}" --stop-file "{1}"' -f $output, $stop
    @{
        command = "python -B -u $cli"
        started_utc = [DateTime]::UtcNow.ToString('o')
        sha256 = @(Get-FileHash -LiteralPath ($sources + $inputs) | Select-Object Path, Hash)
    } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath "$logs/provenance.json" -Encoding utf8
    $command = '/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u {1}"' -f $conda, $cli
    $process = Start-Process -FilePath $env:ComSpec -ArgumentList $command -WorkingDirectory $repo -NoNewWindow `
        -RedirectStandardOutput "$logs/stdout.log" -RedirectStandardError "$logs/stderr.log" -Wait -PassThru
    $process.Refresh()
    $code = $process.ExitCode
    if ($code -eq 0 -and !(Test-Path -LiteralPath "$output/comparison.json")) { $code = 1 }
} catch {
    $_ | Out-String | Add-Content -LiteralPath "$logs/stderr.log" -Encoding utf8
} finally {
    Set-Content -LiteralPath "$logs/exit_code.txt" -Value $code -Encoding Ascii
    if ($ownsLock) { $lock.ReleaseMutex() }
    if ($null -ne $lock) { $lock.Dispose() }
}
exit $code
