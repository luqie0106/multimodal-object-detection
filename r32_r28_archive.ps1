# Event-driven closeout, separate from training task. No GPU lock, model updates or recovery.
#Requires -Version 7.0
param([ValidateSet('Start','Run')][string]$Mode='Start', [ValidatePattern('^[0-9]+$')][string]$Attempt='01')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$name='mmd-r28-x-1024-cpu3'
$dir=Join-Path $PSScriptRoot "runs/ops/r32-archive/$name/attempt-$Attempt"
$taskname="MMD-R32-R28-archive-$Attempt"
if ($Mode -eq 'Start') {
    if (Test-Path $dir) {throw "Archive attempt already exists: $dir"}
    $null=New-Item -ItemType Directory $dir -Force
    $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -File `"$PSCommandPath`" -Mode Run -Attempt $Attempt" -WorkingDirectory $PSScriptRoot
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    $null=Register-ScheduledTask -TaskName $taskname -Action $action -Principal $principal -Settings $settings
    Start-ScheduledTask -TaskName $taskname
    "Launched R28 closeout listener; logs $dir/stdout.log $dir/stderr.log; exit $dir/exit_code.txt"
    exit 0
}
$code=1
try {
    (Get-Process -Id $PID).PriorityClass='BelowNormal'
    & (Get-Process -Id $PID).Path -NoProfile -File .\run_mmd_r28_windows.ps1 -Mode Wait -Phase managed -Name $name > "$dir/wait.stdout.log" 2> "$dir/wait.stderr.log"
    if ($LASTEXITCODE -ne 0) {throw "R28 wait returned $LASTEXITCODE"}
    $p=Start-Process -FilePath '.r11-envs/deim/Scripts/python.exe' -ArgumentList @('r32_r28_archive.py') -WorkingDirectory $PSScriptRoot -NoNewWindow -PassThru -RedirectStandardOutput "$dir/stdout.log" -RedirectStandardError "$dir/stderr.log"
    $null=$p.Handle; $p.PriorityClass='BelowNormal'; $p.WaitForExit(); $p.Refresh()
    if ($null -eq $p.ExitCode) {throw 'Missing native exit code'}
    $code=$p.ExitCode
} catch {$_ | Out-String | Set-Content "$dir/launcher-error.txt"} finally {
    Set-Content "$dir/exit.tmp" -Value $code -Encoding ascii
    Move-Item "$dir/exit.tmp" "$dir/exit_code.txt"
}
exit $code
