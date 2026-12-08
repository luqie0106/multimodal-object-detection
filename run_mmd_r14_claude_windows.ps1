#Requires -Version 7.0
# R14 Claude CPU replay on Windows. Detached via a scheduled task (survives SSH disconnect); no GPU lock.
param(
 [Parameter(Mandatory)][ValidateSet('Start','Run','Status')][string]$Mode,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
 [string[]]$Phases = @('e0'),
 [ValidateRange(1,4)][int]$Procs = 2
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$root='runs/val/mmd-r14-claude/win-jobs'
$py='C:\Users\96451\.conda\envs\fusion\python.exe'
$task='CPU-R14-Claude'
if(!$JobId -and $Mode -eq 'Start'){$JobId=Get-Date -Format 'yyyyMMdd-HHmmss'}
if(!$JobId -and (Test-Path "$root/current-job.txt")){$JobId=(Get-Content "$root/current-job.txt" -Raw).Trim()}
if(!$JobId){throw 'Provide -JobId or start a job first'}
$job="$root/job-$JobId"
if($Mode -eq 'Status'){
 Get-ChildItem $job -Recurse -Filter exit_code.txt | ForEach-Object { "{0}: {1}" -f $_.Directory.Name,(Get-Content $_ -Raw).Trim() }
 if(Test-Path "$job/exit_code.txt"){ "Final exit code: $((Get-Content "$job/exit_code.txt" -Raw).Trim())" } else { 'Running or not finished' }
 "Logs: $job";exit 0
}
if($Mode -eq 'Start'){
 Get-Item -LiteralPath $py | Out-Null
 $t=Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
 if($t -and $t.State -eq 'Running'){throw 'R14 Claude CPU task already running'}
 New-Item -ItemType Directory -Path $job -Force | Out-Null
 $engine=(Get-Process -Id $PID).Path
 $a='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -JobId {1} -Procs {2} -Phases {3}' -f $PSCommandPath,$JobId,$Procs,($Phases -join ',')
 $action=New-ScheduledTaskAction -Execute $engine -Argument $a -WorkingDirectory $PSScriptRoot
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
 Set-Content "$root/current-job.txt" $JobId
 Start-ScheduledTask -TaskName $task
 "Started $JobId (phases $($Phases -join ','), procs $Procs); logs: $job; final exit: $job/exit_code.txt";exit 0
}
# Run mode: sequential phases, each with separate stdout/stderr/exit code; stop at first failure.
$code=0
$env:R14_PROCS="$Procs";$env:OMP_NUM_THREADS='1';$env:PYTHONIOENCODING='utf-8'
foreach($phase in ($Phases -join ',').Split(',')){
 $dir="$job/$phase";New-Item -ItemType Directory -Path $dir -Force | Out-Null
 $p=Start-Process -FilePath $py -ArgumentList @('-B','-W','ignore','r14_claude_research.py',$phase) -WorkingDirectory $PSScriptRoot `
   -RedirectStandardOutput "$dir/stdout.log" -RedirectStandardError "$dir/stderr.log" -NoNewWindow -PassThru -Wait
 $p.WaitForExit()
 Set-Content "$dir/exit_code.txt" $p.ExitCode -Encoding ascii
 if($p.ExitCode -ne 0){$code=$p.ExitCode;break}
}
Set-Content "$job/exit_code.txt" $code -Encoding ascii
exit $code
