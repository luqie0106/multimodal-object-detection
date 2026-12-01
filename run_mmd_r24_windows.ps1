# R24 phase launcher. Start schedules a detached task; Run is the task worker.
# Status reports the scheduled-task state and the current attempt's log paths.
#Requires -Version 7.0
param(
    [Parameter(Mandatory)][ValidateSet('Start','Run','Status')][string]$Mode,
    [Parameter(Mandatory)][ValidateSet('prepare','smoke','run','finalize')][string]$Phase,
    [ValidatePattern('^runs/val/mmd-r24(?:[-/][a-zA-Z0-9_]+)*$')][string]$Output = 'runs/val/mmd-r24-a',
    [string]$Config = 'mmd_r24.json',
    [string]$AOutput = 'runs/val/mmd-r24-a',
    [ValidateSet('A','B')][string]$Arch = 'A',
    [ValidateSet('cpu','cuda')][string]$Device = 'cuda',
    [string]$PythonPath,
    [switch]$AllowB,
    [switch]$AllowConfirm,
    [string]$AttemptLog
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Get-R24TaskName {
    param([string]$OutputPath, [string]$TaskPhase)
    $identity = [Text.Encoding]::UTF8.GetBytes("$OutputPath|$TaskPhase")
    $digest = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($identity)).Substring(0,16)
    return "MMD-R24-$TaskPhase-$digest"
}

function ConvertTo-R24WindowsArgument {
    param([AllowEmptyString()][string]$Value)
    $v = [string]$Value
    $builder = [Text.StringBuilder]::new('"')
    $slashes = 0
    foreach ($char in $v.ToCharArray()) {
        if ($char -eq '\') { $slashes++; continue }
        if ($char -eq '"') {
            [void]$builder.Append(('\' * (2 * $slashes + 1))).Append('"')
            $slashes = 0
            continue
        }
        if ($slashes) { [void]$builder.Append(('\' * $slashes)); $slashes = 0 }
        [void]$builder.Append($char)
    }
    if ($slashes) { [void]$builder.Append(('\' * (2 * $slashes))) }
    [void]$builder.Append('"')
    return $builder.ToString()
}

function Get-R24AttemptDirectories {
    param([string]$OutputPath, [string]$TaskPhase)
    $base = Join-Path $OutputPath ("logs/$TaskPhase")
    if (!(Test-Path -LiteralPath $base)) { return @() }
    return @(Get-ChildItem -LiteralPath $base -Directory -Filter 'attempt-*' | Sort-Object Name -Descending)
}

function Get-R24PythonPath {
    param([string]$ConfiguredPath)
    if ($ConfiguredPath) { return $ConfiguredPath }
    $configured = $env:MMD_R24_PYTHON
    if ($configured) { return $configured }
    return 'C:\Users\96451\.conda\envs\fusion\python.exe'
}

function Save-R24GpuDiagnostic {
    # Diagnostic only, never blocking. WDDM lists desktop C+G apps under compute-apps, so the process
    # list cannot tell a CUDA job from the desktop. Exclusivity is the shared GPU mutex; the real CUDA
    # smoke is the device/VRAM admission test.
    try {
        & nvidia-smi 2>&1 | Out-String | Set-Content -LiteralPath (Join-Path $AttemptLog 'gpu_diagnostic.txt') -Encoding utf8
    } catch { "nvidia-smi diagnostic failed: $_" | Set-Content -LiteralPath (Join-Path $AttemptLog 'gpu_diagnostic.txt') -Encoding utf8 }
}

$taskName = Get-R24TaskName $Output $Phase
$logBase = Join-Path $Output "logs/$Phase"
$currentPointer = Join-Path $logBase 'current_attempt.txt'

if ($Mode -eq 'Status') {
    $task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    $state = if ($task) { [string]$task.State } else { 'NotRegistered' }
    $attemptPath = if (Test-Path -LiteralPath $currentPointer) { (Get-Content -LiteralPath $currentPointer -Raw).Trim() } else { $null }
    if (!$attemptPath -or !(Test-Path -LiteralPath $attemptPath)) {
        $latest = @(Get-R24AttemptDirectories $Output $Phase | Select-Object -First 1)
        if ($latest.Count) { $attemptPath = $latest[0].FullName }
    }
    if ($attemptPath) {
        "Launch status: $state; logs: $attemptPath/stdout.log, $attemptPath/stderr.log"
        $exitFile = Join-Path $attemptPath 'exit_code.txt'
        if (Test-Path -LiteralPath $exitFile) { "Workload exit code: $((Get-Content -LiteralPath $exitFile -Raw).Trim())" }
    } else { "Launch status: $state; logs: not created" }
    exit 0
}

if ($Mode -eq 'Start') {
    $existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($existing -and $existing.State -in @('Running','Queued')) { throw "R24 $Phase task for this output is already active: $taskName" }

    $attemptName = 'attempt-{0}-{1}' -f [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'), ([guid]::NewGuid().ToString('N').Substring(0,8))
    $attemptPath = Join-Path $logBase $attemptName
    New-Item -ItemType Directory -Path $attemptPath -Force | Out-Null
    Set-Content -LiteralPath $currentPointer -Value $attemptPath -Encoding utf8

    $engine = (Get-Process -Id $PID).Path
    $childArgs = @('-NoProfile','-NonInteractive','-WindowStyle','Hidden','-ExecutionPolicy','Bypass',
        '-File',$PSCommandPath,'-Mode','Run','-Phase',$Phase,'-Output',$Output,'-Config',$Config,
        '-Arch',$Arch,'-Device',$Device,'-AttemptLog',$attemptPath,'-AOutput',$AOutput)
    if ($PythonPath) { $childArgs += @('-PythonPath',$PythonPath) }
    if ($AllowB) { $childArgs += '-AllowB' }
    if ($AllowConfirm) { $childArgs += '-AllowConfirm' }
    $argumentLine = ($childArgs | ForEach-Object { ConvertTo-R24WindowsArgument ([string]$_) }) -join ' '
    $action = New-ScheduledTaskAction -Execute $engine -Argument $argumentLine -WorkingDirectory $PSScriptRoot
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $taskName
    "Launch status: Launched R24 $Phase ($Arch, $Device); logs: $attemptPath/stdout.log, $attemptPath/stderr.log; exit: $attemptPath/exit_code.txt"
    exit 0
}

if (!$AttemptLog -or !(Test-Path -LiteralPath $AttemptLog)) { throw 'Run requires an existing -AttemptLog created by Start.' }
. (Join-Path $PSScriptRoot 'r5a_windows_process.ps1')
$python = Get-R24PythonPath $PythonPath
$ownsGpu = $false
$gpuMutex = $null
$exitCode = 80
try {
    if (!(Test-Path -LiteralPath $python)) { throw "Configured Python executable does not exist: $python" }
    if ($Device -eq 'cuda' -and $Phase -in @('smoke','run')) {
        $gpuMutex = [Threading.Mutex]::new($false, 'Local\MMD-R5A-GPU')
        try { $ownsGpu = $gpuMutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $ownsGpu = $true }
        if (!$ownsGpu) { throw 'Another MMD workload holds the shared GPU lock; refusing CUDA smoke/run.' }
        Save-R24GpuDiagnostic
    }

    $env:PYTHONUTF8 = '1'
    $env:PYTHONPATH = $PSScriptRoot
    if ($Device -eq 'cpu') { $env:CUDA_VISIBLE_DEVICES = '-1' }
    $pythonArgs = @((Join-Path $PSScriptRoot 'r24_refine.py'),$Phase,'--config',$Config,'--output',$Output,'--arch',$Arch,'--device',$Device,'--a-output',$AOutput)
    if ($AllowB) { $pythonArgs += '--allow-b' }
    if ($AllowConfirm) { $pythonArgs += '--allow-confirm' }
    $result = Invoke-R5AChildProcess -PythonPath $python -PythonArgs $pythonArgs -WorkingDirectory $PSScriptRoot `
        -StdoutPath (Join-Path $AttemptLog 'stdout.log') -StderrPath (Join-Path $AttemptLog 'stderr.log') -PollSeconds 10
    $exitCode = [int]$result.Code
    $result | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $AttemptLog 'process.json') -Encoding utf8
} catch {
    $_ | Out-String | Set-Content -LiteralPath (Join-Path $AttemptLog 'launcher_failure.txt') -Encoding utf8
    $exitCode = 80
} finally {
    if ($ownsGpu) { $gpuMutex.ReleaseMutex() }
    if ($gpuMutex) { $gpuMutex.Dispose() }
    Set-Content -LiteralPath (Join-Path $AttemptLog 'exit_code.txt') -Value $exitCode -Encoding ascii
}
