param(
  [string]$Root = 'C:/Users/96451/projects/mmd',
  [Parameter(Mandatory=$true)][string]$Job,
  [switch]$Start
)
$ErrorActionPreference = 'Stop'
$Python = Join-Path $Root '.r11-envs/deim/Scripts/python.exe'
if ($Start) {
  $name = 'MMD-R39-CPU-' + (Split-Path $Job -Leaf)
  $action = New-ScheduledTaskAction -Execute $Python -Argument ('"{0}" --root "{1}" --job "{2}"' -f (Join-Path $Job 'r39_windows_cpu.py'), $Root, $Job) -WorkingDirectory $Job
  $principal = New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
  $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 7) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
  Register-ScheduledTask -TaskName $name -Action $action -Principal $principal -Settings $settings | Out-Null
  Start-ScheduledTask -TaskName $name
  Write-Output "launched=$name stdout=$Job/stdout.log stderr=$Job/stderr.log exit=$Job/exit_code.txt"
} else {
  throw 'Use -Start for the single bounded CPU acceptance task'
}
