#Requires -Version 7.0
param([ValidateSet('Start','Run','Status')][string]$Mode='Start')
$ErrorActionPreference='Stop';Set-Location $PSScriptRoot
$log='runs/val/mmd-r14-cross-review/logs';$taskName='MMD-R14-Cross-Review-CPU'
if($Mode -eq 'Status'){
 "Status: $((Get-ScheduledTask $taskName).State); logs: $log/stdout.log, $log/stderr.log"
 if(Test-Path "$log/exit_code.txt"){"Exit code: $(Get-Content "$log/exit_code.txt")"};exit
}
if($Mode -eq 'Start'){
 if(Test-Path $log){throw 'Existing review logs retained; do not overwrite'}
 New-Item -ItemType Directory $log -Force|Out-Null
 $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument ('-NoProfile -NonInteractive -File "{0}" -Mode Run' -f $PSCommandPath) -WorkingDirectory $PSScriptRoot
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask $taskName -Action $action -Principal $principal -Settings $settings -Force|Out-Null
 Start-ScheduledTask $taskName;"Launched; logs: $log/stdout.log, $log/stderr.log; exit: $log/exit_code.txt";exit
}
. "$PSScriptRoot/r5a_windows_process.ps1"
$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1'
try{
 $r=Invoke-R5AChildProcess -PythonPath 'C:\Users\96451\.conda\envs\fusion\python.exe' -PythonArgs @('r14_cross_review.py') -WorkingDirectory $PSScriptRoot -StdoutPath "$log/stdout.log" -StderrPath "$log/stderr.log" -PollSeconds 10
 $r|ConvertTo-Json|Set-Content "$log/process.json";Set-Content "$log/exit_code.txt" $r.Code
}catch{$_|Out-String|Set-Content "$log/failure.txt";Set-Content "$log/exit_code.txt" 80}
