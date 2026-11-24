param(
    [string] $Until = '2026-11-24T12:00:00+09:00',
    [ValidateRange(1, 2147483647)] [int] $R0SmokeAttempt = 1,
    [ValidateRange(1, 2147483647)] [int] $R1SmokeAttempt = 1,
    [switch] $B2Long,
    [switch] $Run
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$deadline = if (!$B2Long -or $PSBoundParameters.ContainsKey('Until')) { [DateTimeOffset]::Parse($Until) } else { $null }
$task = if ($B2Long) { 'R3-B2Long-Train' } else { 'R3-R0-R1-Trains' }
$launcher = Join-Path $PSScriptRoot 'run_mmd_r3_windows.ps1'
$engine = (Get-Process -Id $PID).Path
$stopFile = 'runs/r3-trains.stop'

if (Test-Path -LiteralPath $stopFile) { throw "Stop requested: $stopFile" }
if ($null -ne $deadline -and [DateTimeOffset]::Now.AddMinutes(5) -ge $deadline) { throw 'GPU deadline is too close or has passed' }

if (!$Run) {
    if ((Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue).State -eq 'Running') {
        throw "Scheduled task is already running: $task"
    }
    $arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -R0SmokeAttempt {1} -R1SmokeAttempt {2} -Run' -f $PSCommandPath, $R0SmokeAttempt, $R1SmokeAttempt
    if ($B2Long) { $arguments += ' -B2Long' }
    if ($null -ne $deadline) { $arguments += ' -Until "{0}"' -f $deadline.ToString('o') }
    $action = New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $PSScriptRoot
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $task
    Get-ScheduledTask -TaskName $task | Select-Object TaskName, State
    if ($null -ne $deadline) { Write-Output "GPU deadline (Windows local): $($deadline.LocalDateTime)" }
    return
}

$attempts = @{ R0 = $R0SmokeAttempt; R1 = $R1SmokeAttempt; B2Long = 1 }
$dirs = @{
    R0 = 'runs/rgbdt/mmd-r3-r0-rgb-1024-b4-150ep-seed0'
    R1 = 'runs/rgbdt/mmd-r3-r1-rgb-1280-b4-150ep-seed0'
    B2Long = 'runs/rgbdt/mmd-r3-b2-rgb-1024-b4-150ep-seed1'
}
$experiments = if ($B2Long) { @('B2Long') } else { @('R0', 'R1') }
$peaks = @{}
foreach ($experiment in $experiments) {
    $peak = & $engine -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $launcher `
        -Mode CheckSmoke -Experiment $experiment -SmokeAttempt $attempts[$experiment]
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $peaks[$experiment] = [int]$peak
    $path = $dirs[$experiment]
    if ((Test-Path -LiteralPath $path) -or (Test-Path -LiteralPath "$path-logs")) {
        throw "Formal output already exists: $path"
    }
}

# Keep Windows awake while this interactive scheduled task owns the overnight run.
Add-Type -Name Power -Namespace MmdR3 -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint flags);
'@
if ([MmdR3.Power]::SetThreadExecutionState(2147483649) -eq 0) { throw 'Failed to prevent idle sleep' }

try {
    foreach ($experiment in $experiments) {
        if ((Test-Path -LiteralPath $stopFile) -or ($null -ne $deadline -and [DateTimeOffset]::Now.AddMinutes(5) -ge $deadline)) { exit 75 }
        $path = $dirs[$experiment]
        # -Run executes Python synchronously and returns the final workload status.
        $common = @('-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', $launcher,
                    '-Experiment', $experiment, '-SmokeAttempt', $attempts[$experiment], '-Run')
        if ($null -ne $deadline) { $common += @('-Until', $deadline.ToString('o')) }
        & $engine @common -Mode Train
        $code = $LASTEXITCODE
        if ($code -eq 76 -and $peaks[$experiment] -lt 5120 -and
            (Test-Path -LiteralPath "$path/weights/last.pt" -PathType Leaf) -and
            !(Test-Path -LiteralPath $stopFile) -and ($null -eq $deadline -or [DateTimeOffset]::Now.AddMinutes(5) -lt $deadline)) {
            & $engine @common -Mode Resume -ResumeAttempt 1
            $code = $LASTEXITCODE
            if ($code -eq 0 -and (Get-Content -LiteralPath "$path-resume1-logs/exit_code.txt" -Raw).Trim() -ne '0') { $code = 1 }
        } elseif ($code -eq 0 -and (Get-Content -LiteralPath "$path-logs/exit_code.txt" -Raw).Trim() -ne '0') {
            $code = 1
        }
        if ($code -ne 0) { exit $code }
    }
} finally {
    [void][MmdR3.Power]::SetThreadExecutionState(2147483648)
}
