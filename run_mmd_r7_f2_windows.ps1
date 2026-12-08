#Requires -Version 7.0
param(
    [Parameter(Mandatory)][ValidateSet('Holdout', 'Test', 'Run', 'Status', 'Stop')][string]$Mode,
    [ValidateSet('Holdout', 'Test')][string]$Kind,
    [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
    [ValidatePattern('^\d{8}-\d{6}(-r1)?$')][string]$R1JobId,
    [ValidateSet('F2-replace', 'F2-add')][string]$Variant = 'F2-replace',
    [string]$TestZip
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'r5a_windows_process.ps1')
$repo = $PSScriptRoot
Set-Location -LiteralPath $repo
$python = 'C:\Users\96451\.conda\envs\fusion\python.exe'
$runner = 'r7_f2_runtime.py'
$root = 'runs/val/mmd-r7-f2'
$pointer = Join-Path $root 'current-job.txt'
$taskName = 'MMD-R7-F2'
if (!$JobId -and $Mode -eq 'Status' -and (Test-Path -LiteralPath $pointer)) {
    $JobId = (Get-Content -LiteralPath $pointer -Raw).Trim()
}
if (!$JobId -and $Mode -in @('Holdout','Test')) { $JobId = Get-Date -Format 'yyyyMMdd-HHmmss' }
if (!$JobId) { throw 'Provide -JobId or launch an F2 job first.' }
$job = Join-Path $root "job-$JobId"
$stopPath = Join-Path $job 'stop.requested'

if ($Mode -eq 'Status') {
    Get-Content -LiteralPath (Join-Path $job 'status.json') -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath (Join-Path $job 'exit_code.txt')) {
        "Final exit code: $((Get-Content -LiteralPath (Join-Path $job 'exit_code.txt') -Raw).Trim())"
    }
    "Logs: $job"
    exit 0
}
if ($Mode -eq 'Stop') {
    Set-Content -LiteralPath $stopPath -Value stop -Encoding ascii
    "Cooperative stop requested: $stopPath"
    exit 0
}

if (!$R1JobId) { throw 'Provide -R1JobId for the completed R1-full training job.' }
$checkpoint = "runs/rgbdt/mmd-r7-r1-full-$R1JobId-train/weights/last.pt"
$oldCache = 'runs/val/mmd-test1000-candidates-v1/candidates'
$test = $Mode -eq 'Test' -or ($Mode -eq 'Run' -and $Kind -eq 'Test')
$scope = if ($test) { 'test' } else { 'holdout' }
$dataset = if ($test) { 'datasets/Test1000' } else { 'datasets/Train2000' }
$newCache = Join-Path $root "r1-$R1JobId/$scope/candidates"

function Assert-GpuIdle {
    $active = @(Get-ScheduledTask | Where-Object {
        $_.State -eq 'Running' -and $_.TaskName -like 'MMD-*' -and $_.TaskName -ne $taskName
    })
    if ($active.Count) { throw "Another MMD job is active: $($active.TaskName -join ', ')" }
}

if ($Mode -ne 'Run') {
    Get-Item -LiteralPath @($python, $runner, $checkpoint, $dataset) | Out-Null
    if ($test) {
        if (!$TestZip) { throw 'Provide -TestZip with the original Test1000.zip on this Windows machine.' }
        $TestZip = (Get-Item -LiteralPath $TestZip).FullName
    }
    Assert-GpuIdle
    $scheduled = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($scheduled -and $scheduled.State -eq 'Running') { throw "Task is already running: $taskName" }
    New-Item -ItemType Directory -Path $job | Out-Null
    $engine = (Get-Process -Id $PID).Path
    $arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -Kind {1} -JobId {2} -R1JobId {3} -Variant {4}' -f $PSCommandPath, $Mode, $JobId, $R1JobId, $Variant
    if ($test) { $arguments += " -TestZip ""$TestZip""" }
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

function Invoke-Stage([string]$Stage, [string[]]$PythonArgs, [string]$Script = $runner) {
    Publish-F2Status $Stage 'running'
    $dir = Join-Path $job $Stage
    New-Item -ItemType Directory -Path $dir | Out-Null
    $result = Invoke-R5AChildProcess -PythonPath $python -PythonArgs (@($Script) + $PythonArgs) -WorkingDirectory $repo `
        -StdoutPath (Join-Path $dir 'stdout.log') -StderrPath (Join-Path $dir 'stderr.log')
    Set-Content -LiteralPath (Join-Path $dir 'exit_code.txt') -Value $result.Code -Encoding ascii
    if (!$result.CleanupOk) { throw "Owned process tree did not exit: $dir" }
    return $result.Code
}

$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$mutex = [Threading.Mutex]::new($false, 'Local\MMD-R5A-GPU')
$owns = $false
$code = 1
$stage = 'preflight'
$output = Join-Path $job $Variant
function Publish-F2Status([string]$CurrentStage, [string]$State) {
    @{state=$State; r1_job_id=$R1JobId; stage=$CurrentStage; scope=$scope;
      variant=$Variant; output=$output; exit_code=$null} | ConvertTo-Json |
        Set-Content -LiteralPath (Join-Path $job 'status.json') -Encoding utf8
}
try {
    try { $owns = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $owns = $true }
    if (!$owns) { throw 'Another MMD workload holds the shared GPU lock.' }
    Assert-GpuIdle
    $health = Get-R5AResourceHealth -WorkingDirectory $repo
    if (!$health.Ok) { throw "No healthy starting baseline: $($health.Reason)" }
    if ($test) {
        $sourceId = $R1JobId -replace '-r1$', ''
        $sourceJob = "runs/val/mmd-r7-rtdetr-jobs/job-$sourceId"
        $code = Invoke-Stage 'r1-checkpoint-check' @('verify-r1', '--checkpoint', $checkpoint,
            '--source-job', $sourceJob) 'r7_night_recovery.py'
        if ($code -ne 0) { $stage = 'r1-checkpoint-check'; throw 'R1-full CPU integrity check failed.' }
        $code = Invoke-Stage 'f1-cache-check' @('verify-f1-cache', '--cache-root', $oldCache, '--variant', $Variant, '--dataset', $dataset)
        if ($code -ne 0) { $stage = 'f1-cache-check'; throw "Missing or invalid original F1 cache: $code" }
    }
    $common = @('--checkpoint', $checkpoint, '--dataset', $dataset)
    $stage = 'collect'
    $code = Invoke-Stage $stage (@('collect', '--scope', $scope, '--cache-root', $newCache, '--stop-file', $stopPath) + $common)
    if ($code -ne 0) { throw "F2 candidate collection failed: $code" }
    if ($test) {
        $packageArgs = @('--variant', $Variant, '--test-zip', $TestZip, '--old-cache-root', $oldCache, '--new-cache-root', $newCache)
        $stage = 'pack'
        $code = Invoke-Stage $stage (@('pack', '--output', $output) + $common + $packageArgs)
        if ($code -ne 0) { throw "F2 packing failed: $code" }
        $stage = 'verify'
        $code = Invoke-Stage $stage (@('verify', '--output', $output) + $common + $packageArgs)
        if ($code -ne 0) { throw "F2 verification failed: $code" }
        $stage = 'project-version'
        $code = Invoke-Stage $stage @('--result-dir', $output,
            '--output', (Join-Path $output 'project_version.zip')) 'r7_f2_code_package.py'
    } else {
        $stage = 'score'
        $output = Join-Path $job 'h600-diagnostic'
        $code = Invoke-Stage $stage (@('score', '--new-cache-root', $newCache, '--output', $output) + $common)
    }
} catch {
    if ($code -eq 0) { $code = 1 }
    $_.Exception.Message | Set-Content -LiteralPath (Join-Path $job 'failure.txt') -Encoding utf8
} finally {
    if ($owns) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
    Set-Content -LiteralPath (Join-Path $job 'exit_code.txt') -Value $code -Encoding ascii
    @{
        state = $(if ($code -eq 0) { 'completed' } elseif ($code -eq 75) { 'stopped' } else { 'failed' })
        r1_job_id = $R1JobId
        stage = $stage
        scope = $scope
        variant = $Variant
        output = $output
        exit_code = $code
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $job 'status.json') -Encoding utf8
}
exit $code
