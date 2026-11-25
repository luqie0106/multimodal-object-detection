#Requires -Version 7.0
param(
    [Parameter(Mandatory)]
    [ValidateSet('Start', 'Run', 'Status')]
    [string]$Mode,
    [string]$Stamp
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$taskName = 'MMD-R5A-R6'
$root = 'runs/val/mmd-r5a-r6'
$pointer = "$root/current-job.txt"
$ids = @('A0', 'A1', 'A2', 'A3', 'A4', 'A5')
$engine = (Get-Process -Id $PID).Path
Set-Location -LiteralPath $PSScriptRoot

function Assert-R5AComplete {
    foreach ($id in $ids) {
        $path = "runs/rgbdt/mmd-r5a-$($id.ToLowerInvariant())/r5a_complete.json"
        if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "$id has no training completion marker: $path" }
        $marker = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
        if ($marker.experiment -ne $id -or $marker.completed_epochs -ne 60) {
            throw "$id has no valid 60-epoch training completion marker: $path"
        }
    }
}

function Assert-ScoringComplete([string]$Directory) {
    $status = Get-Content -LiteralPath "$Directory/status.json" -Raw | ConvertFrom-Json
    if ($status.state -ne 'completed') { throw "Scoring did not finish: $Directory" }
    $f1 = Get-Content -LiteralPath "$Directory/results/comparison.json" -Raw | ConvertFrom-Json -AsHashtable
    $e = Get-Content -LiteralPath "$Directory/scene-e/comparison.json" -Raw | ConvertFrom-Json -AsHashtable
    if ($f1.protocol -ne 'r5a-f1-replacement-v1' -or $e.protocol -ne 'r5a-evaluation-v1' -or
        $e.images -ne 300 -or $f1.cases.Count -ne 7 -or $e.experiments.Count -ne 6) {
        throw 'Scoring reports do not contain the complete F1 and E300 comparisons'
    }
    $cases = @('F1') + @($ids | ForEach-Object { "F1-$_" })
    foreach ($case in $cases) {
        if ($null -eq $f1.cases[$case].scores.historical_600.competition_score['mAP50-95']) {
            throw "Missing historical F1 score for $case"
        }
        Get-Item -LiteralPath "$Directory/results/$case/results.zip" | Out-Null
    }
    foreach ($id in $ids) {
        if ($null -eq $e.experiments[$id].competition_score['mAP50-95']) { throw "Missing E300 score for $id" }
        Get-Item -LiteralPath "$Directory/scene-e/${id}_results.zip" | Out-Null
    }
}

function Write-PipelineState([string]$State, [string]$Phase, [string]$Detail = '') {
    @{
        state = $State
        phase = $Phase
        job = $job
        phase_directory = if ($Phase) { "$job/$Phase" } else { $null }
        updated_utc = [DateTime]::UtcNow.ToString('o')
        detail = $Detail
    } | ConvertTo-Json | Set-Content -LiteralPath "$job/status.json" -Encoding utf8
}

if ($Mode -eq 'Status') {
    Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue | Select-Object TaskName, State
    if (!(Test-Path -LiteralPath $pointer)) { exit 0 }
    $job = (Get-Content -LiteralPath $pointer -Raw).Trim()
    Get-Content -LiteralPath "$job/status.json"
    if (Test-Path -LiteralPath "$job/exit_code.txt") {
        "Final exit code: $((Get-Content -LiteralPath "$job/exit_code.txt" -Raw).Trim())"
    }
    exit 0
}

if ($Mode -eq 'Start') {
    Assert-R5AComplete
    $active = @(Get-ScheduledTask | Where-Object {
        $_.State -eq 'Running' -and ($_.TaskName -like 'MMD-*' -or $_.TaskName -like 'R3-*')
    })
    if ($active.Count) { throw "An MMD job is still running: $($active.TaskName -join ', ')" }
    Get-Item -LiteralPath @('run_mmd_r5a_f1_windows.ps1', 'run_mmd_r6_windows.ps1',
        'r5a_f1_replacement.py', 'r5a_evaluate.py', 'r6_train.py', 'mmd_r6_experiments.json',
        'r5a_windows_process.ps1') | Out-Null

    $Stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $job = "$root/job-$Stamp"
    New-Item -ItemType Directory -Path $job | Out-Null
    $arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -Stamp {1}' -f $PSCommandPath, $Stamp
    $action = New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $PSScriptRoot
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Write-PipelineState 'submitted' ''
    Set-Content -LiteralPath $pointer -Value $job -Encoding utf8
    try { Start-ScheduledTask -TaskName $taskName }
    catch {
        Write-PipelineState 'failed' '' $_.Exception.Message
        Set-Content -LiteralPath "$job/exit_code.txt" -Value 1 -Encoding ascii
        throw
    }
    "Scheduled task submitted: $taskName"
    "Status and logs: $job"
    "Final exit code: $job/exit_code.txt"
    exit 0
}

if ($Stamp -notmatch '^\d{8}-\d{6}$') { throw 'Run requires the scheduled job timestamp' }
$job = "$root/job-$Stamp"
if (!(Test-Path -LiteralPath $job -PathType Container)) { throw "Missing scheduled job directory: $job" }
$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$env:PYTHONIOENCODING = 'utf-8'
$phase = ''
$code = 1
try {
    Assert-R5AComplete
    foreach ($phase in 'score', 'smoke', 'train') {
        $directory = "$job/$phase"
        New-Item -ItemType Directory -Path $directory | Out-Null
        Write-PipelineState 'running' $phase
        if ($phase -eq 'score') {
            $launcher = 'run_mmd_r5a_f1_windows.ps1'
            $launcherArgs = @('-Mode', 'Run', '-JobDirectory', $directory, '-Pipeline')
        } else {
            $launcher = 'run_mmd_r6_windows.ps1'
            $kind = if ($phase -eq 'smoke') { 'Smoke' } else { 'Train' }
            $launcherArgs = @('-Mode', 'Run', '-Selection', 'Both', '-Source', 'r1', '-Kind', $kind,
                '-Stamp', $Stamp, '-JobDirectory', $directory, '-Pipeline')
        }
        & $engine -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $launcher @launcherArgs `
            1> "$directory/launcher.stdout.log" 2> "$directory/launcher.stderr.log"
        $childCode = $LASTEXITCODE
        if ($childCode -ne 0) {
            $code = $childCode
            throw "$phase launcher exited $childCode. See $directory"
        }
        if ((Get-Content -LiteralPath "$directory/exit_code.txt" -Raw).Trim() -ne '0') {
            throw "$phase has no successful completion record. See $directory"
        }
        if ($phase -eq 'score') { Assert-ScoringComplete $directory }
    }
    Write-PipelineState 'completed' $phase
    $code = 0
} catch {
    Write-PipelineState 'failed' $phase $_.Exception.Message
} finally {
    Set-Content -LiteralPath "$job/exit_code.txt" -Value $code -Encoding ascii
}
exit $code
