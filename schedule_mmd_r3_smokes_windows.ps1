param(
    [Parameter(Mandatory)] [string] $At,
    [Parameter(Mandatory)] [string] $Until,
    [switch] $Run
)

$ErrorActionPreference = 'Stop'
$start = [DateTimeOffset]::Parse($At)
$deadline = [DateTimeOffset]::Parse($Until)
$task = 'R3-R0-R1-Smokes'
$limit = New-TimeSpan -Hours 1
$repo = $PSScriptRoot
$launcher = Join-Path $repo 'run_mmd_r3_windows.ps1'
$engine = (Get-Process -Id $PID).Path

if (!$Run) {
    if ($start -le [DateTimeOffset]::Now -or ($deadline - $start) -lt $limit) {
        throw 'Expected a future start and at least one hour reserved before the deadline'
    }
    $action = New-ScheduledTaskAction -Execute $engine `
        -Argument ('-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -At "{1}" -Until "{2}" -Run' -f $PSCommandPath, $start.ToString('o'), $deadline.ToString('o')) `
        -WorkingDirectory $repo
    $trigger = New-ScheduledTaskTrigger -Once -At $start.LocalDateTime
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit $limit
    Register-ScheduledTask -TaskName $task -Action $action -Trigger $trigger -Principal $principal -Settings $settings | Out-Null
    Get-ScheduledTaskInfo -TaskName $task | Select-Object TaskName, NextRunTime
    return
}

$now = [DateTimeOffset]::Now
if ($now -lt $start -or ($deadline - $now) -lt $limit) {
    throw 'Outside the reserved GPU window'
}

foreach ($experiment in @('R0', 'R1')) {
    & $engine -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $launcher -Experiment $experiment -Mode Smoke -Run
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
