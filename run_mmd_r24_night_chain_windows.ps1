# R24 unattended night chain. Start registers a detached scheduled task; Run is the worker.
# Waits for the already-running A run, then applies the frozen R24 conditions locally:
#   A ok -> A statistics.eligible_B -> B smoke -> B run (-AllowB) -> B fixed-seed confirmation if B admitted.
# Reuses run_mmd_r24_windows.ps1 for every phase. Stops the chain on any real failure (no auto-repair).
# Holds only ES_SYSTEM_REQUIRED (no sleep); display and power settings are never touched.
#Requires -Version 7.0
param(
    [Parameter(Mandatory)][ValidateSet('Start','Run')][string]$Mode,
    [string]$AttemptLog,
    [double]$TotalGpuSeconds = 14400,
    [switch]$ResumeAfterA
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$taskName = 'MMD-R24-night-chain'
$aOut = 'runs/val/mmd-r24-a'
$bOut = 'runs/val/mmd-r24-b'

if ($Mode -eq 'Start') {
    $existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($existing -and $existing.State -in @('Running','Queued')) { throw "$taskName is already active" }
    $attempt = Join-Path $PSScriptRoot ('runs/ops/mmd-r24-night/attempt-{0}-{1}' -f [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'), [guid]::NewGuid().ToString('N').Substring(0,8))
    New-Item -ItemType Directory -Path $attempt -Force | Out-Null
    $engine = (Get-Process -Id $PID).Path
    $argLine = "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Mode Run -AttemptLog `"$attempt`" -TotalGpuSeconds $TotalGpuSeconds$(if($ResumeAfterA){' -ResumeAfterA'})"
    $action = New-ScheduledTaskAction -Execute $engine -Argument $argLine -WorkingDirectory $PSScriptRoot
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $taskName
    "Launch status: Launched $taskName; log: $attempt/chain.log; exit: $attempt/exit_code.txt"
    exit 0
}

$log = Join-Path $AttemptLog 'chain.log'
function Write-Chain([string]$m) { "$([DateTime]::UtcNow.ToString('o')) $m" | Add-Content -LiteralPath $log -Encoding utf8 }

function Get-UsedGpuSeconds {
    $total = 0.0
    foreach ($o in @($aOut, $bOut)) {
        $p = Join-Path $PSScriptRoot $o
        if (!(Test-Path -LiteralPath $p)) { continue }
        foreach ($f in Get-ChildItem -LiteralPath $p -Recurse -Filter process.json) {
            $j = Get-Content -LiteralPath $f.FullName -Raw | ConvertFrom-Json
            if ($j.PSObject.Properties['gpu_residency_charge'] -and $j.gpu_residency_charge) {
                $e = if ($j.PSObject.Properties['elapsed_seconds'] -and $null -ne $j.elapsed_seconds) { [double]$j.elapsed_seconds }
                     else { [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() - [double]$j.started_utc }
                $total += $e
            }
        }
    }
    return $total
}

function Wait-Attempt([string]$pointerFile) {
    $att = (Get-Content -LiteralPath $pointerFile -Raw).Trim()
    if (![IO.Path]::IsPathRooted($att)) { $att = Join-Path $PSScriptRoot $att }
    $exitFile = Join-Path $att 'exit_code.txt'
    while (!(Test-Path -LiteralPath $exitFile)) { Start-Sleep -Seconds 20 }
    return [int](Get-Content -LiteralPath $exitFile -Raw).Trim()
}

function Invoke-Phase([string]$phase, [string]$arch, [string]$out, [string[]]$extra) {
    $a = @('-NoProfile','-NonInteractive','-File',(Join-Path $PSScriptRoot 'run_mmd_r24_windows.ps1'),'-Mode','Start',
           '-Phase',$phase,'-Arch',$arch,'-Device','cuda','-Output',$out,'-Config','mmd_r24.json') + $extra
    $text = (& pwsh @a 2>&1 | Out-String)
    Write-Chain "start ${phase}/${arch}: $($text.Trim())"
    if ($LASTEXITCODE -ne 0) { throw "launcher Start failed for ${phase}/${arch}" }
    $code = Wait-Attempt (Join-Path $PSScriptRoot "$out/logs/$phase/current_attempt.txt")
    Write-Chain "finished ${phase}/${arch} exit=$code"
    if ($code -ne 0) { throw "${phase}/${arch} exited $code; chain stopped, failure site kept" }
}

$code = 1
$awake = $false
try {
    Add-Type -Name Power -Namespace MmdR24Night -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if ([MmdR24Night.Power]::SetThreadExecutionState(2147483649) -eq 0) { throw 'Unable to hold system-awake state' }
    $awake = $true
    Write-Chain 'chain started; waiting for A run'

    if ($ResumeAfterA) { Write-Chain 'ResumeAfterA: A finalize repaired and rerun (exit 0); using A statistics.json' }
    else {
        $aCode = Wait-Attempt (Join-Path $PSScriptRoot "$aOut/logs/run/current_attempt.txt")
        Write-Chain "A run exit=$aCode"
        if ($aCode -ne 0) { throw 'A run failed; B not triggered, waiting for morning review' }
    }

    $a = Get-Content -LiteralPath (Join-Path $PSScriptRoot "$aOut/statistics.json") -Raw | ConvertFrom-Json
    Write-Chain "A decision=$($a.decision) eligible_confirm=$($a.eligible_confirm) eligible_B=$($a.eligible_B); used_gpu_s=$([int](Get-UsedGpuSeconds))"
    if (!$a.eligible_B) { Write-Chain 'B not eligible; chain complete'; $code = 0 }
    elseif ((Get-UsedGpuSeconds) + 7200 -gt $TotalGpuSeconds) { Write-Chain 'Remaining GPU budget < B cap (7200s); B deferred to morning'; $code = 0 }
    else {
        Invoke-Phase 'smoke' 'B' $bOut @()
        Invoke-Phase 'run' 'B' $bOut @('-AOutput',$aOut,'-AllowB')
        $b = Get-Content -LiteralPath (Join-Path $PSScriptRoot "$bOut/statistics.json") -Raw | ConvertFrom-Json
        Write-Chain "B decision=$($b.decision) eligible_confirm=$($b.eligible_confirm); used_gpu_s=$([int](Get-UsedGpuSeconds))"
        if ($b.eligible_confirm -and (Get-UsedGpuSeconds) + 3600 -le $TotalGpuSeconds) {
            Invoke-Phase 'run' 'B' $bOut @('-AOutput',$aOut,'-AllowB','-AllowConfirm')
        } elseif ($b.eligible_confirm) { Write-Chain 'B admitted but remaining budget < confirm cap (3600s); confirmation deferred' }
        Write-Chain 'chain complete'
        $code = 0
    }
} catch {
    Write-Chain "STOPPED: $_"
    $code = 80
} finally {
    if ($awake) { [void][MmdR24Night.Power]::SetThreadExecutionState(2147483648) }
    Set-Content -LiteralPath (Join-Path $AttemptLog 'exit_code.txt') -Value $code -Encoding ascii
}
