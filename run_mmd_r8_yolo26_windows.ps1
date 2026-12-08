#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('Preflight','Smoke','Run','Status','Stop')][string]$Mode,
 [ValidatePattern('^[a-f0-9]{64}$')][string]$WeightsSha256,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
. "$PSScriptRoot/r5a_windows_process.ps1"
$py='C:\Users\96451\.conda\envs\fusion\python.exe'
$root='runs/val/mmd-r8-yolo26-smoke';$pointer="$root/current-job.txt";$task='MMD-R8-YOLO26-Smoke'
if(!$JobId -and $Mode -in @('Smoke','Preflight')){$JobId=Get-Date -Format 'yyyyMMdd-HHmmss'}
if(!$JobId -and (Test-Path $pointer)){$JobId=(Get-Content $pointer -Raw).Trim()}
$job="$root/job-$JobId";$name="mmd-r8-yolo26-$JobId-smoke"
if($Mode -eq 'Status'){
 Get-Content "$job/status.json"
 if(Test-Path "$job/exit_code.txt"){ "Final exit code: $((Get-Content "$job/exit_code.txt" -Raw).Trim())" }
 "Logs: $job";exit 0
}
if($Mode -eq 'Stop'){
 if(!(Test-Path $job)){throw 'Unknown smoke job'}
 Set-Content "$job/stop.requested" -Value stop;"Stop requested: $job/stop.requested";exit 0
}
if(!$WeightsSha256){throw 'Provide the explicitly registered official initial weights SHA-256.'}
function Assert-GpuIdle {
 $active=@(Get-ScheduledTask | Where-Object {$_.State -eq 'Running' -and $_.TaskName -like 'MMD-*' -and $_.TaskName -notin @($task,'MMD-R8-E0-CPU')})
 $pids=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid' | Where-Object {$_ -match '^\s*\d+\s*$'} | ForEach-Object{[int]$_})
 $busy=@(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object {$_.Id -in $pids})
 if($active.Count -or $busy.Count){throw 'GPU workload active; do not interrupt it.'}
}
function Stage([string]$Label,[string]$Script,[string[]]$Arguments,[int]$Expected=0){
 if(Test-Path "$job/stop.requested"){throw 'User stopped smoke'}
 New-Item -ItemType Directory -Path "$job/$Label" | Out-Null
 $r=Invoke-R5AChildProcess -PythonPath $py -PythonArgs (@($Script)+$Arguments) -WorkingDirectory $PSScriptRoot -StdoutPath "$job/$Label/stdout.log" -StderrPath "$job/$Label/stderr.log" -PollSeconds 30
 Set-Content "$job/$Label/exit_code.txt" -Value $r.Code -Encoding ascii
 $r | ConvertTo-Json -Depth 6 | Set-Content "$job/$Label/process.json"
 if($r.Code -ne $Expected -or !$r.CleanupOk){throw "$Label failed: $($r.Code); expected $Expected"}
}
if($Mode -eq 'Preflight'){
 New-Item -ItemType Directory -Path $job | Out-Null
 Stage 'preflight' 'r8_yolo26.py' @('preflight','--name',$name,'--weights-sha256',$WeightsSha256)
 "CPU preflight passed; logs: $job/preflight";exit 0
}
if($Mode -eq 'Smoke'){
 Assert-GpuIdle
 New-Item -ItemType Directory -Path $job | Out-Null
 $engine=(Get-Process -Id $PID).Path
 $argsText='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -JobId {1} -WeightsSha256 {2}' -f $PSCommandPath,$JobId,$WeightsSha256
 $action=New-ScheduledTaskAction -Execute $engine -Argument $argsText -WorkingDirectory $PSScriptRoot
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
 Set-Content $pointer -Value $JobId
 Start-ScheduledTask -TaskName $task
 "YOLO26 smoke started: $JobId; logs: $job; final exit: $job/exit_code.txt";exit 0
}
$code=1;$owned=$false;$awake=$false;$mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
try{
 try{$owned=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
 if(!$owned){throw 'Shared GPU lock is held'}
 Assert-GpuIdle
 Add-Type -Name Power -Namespace MmdY26 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
 if([MmdY26.Power]::SetThreadExecutionState(2147483649) -eq 0){throw 'Failed to prevent sleep'};$awake=$true
 $base=@('--name',$name,'--weights-sha256',$WeightsSha256,'--stop-file',"$job/stop.requested")
 Stage 'preflight' 'r8_yolo26.py' (@('preflight')+$base)
 Stage 'smoke-phase-1' 'r8_yolo26.py' (@('fit','--interrupt-after-epoch','1')+$base) 75
 Stage 'checkpoint-phase-1' 'r8_yolo26.py' (@('inspect')+$base)
 Stage 'smoke-phase-2' 'r8_yolo26.py' (@('fit','--resume','--interrupt-after-epoch','2')+$base) 75
 Stage 'checkpoint-phase-2' 'r8_yolo26.py' (@('inspect')+$base)
 Stage 'smoke-export' 'r8_yolo26.py' (@('collect','--smoke-preview','--output',"$job/candidate-preview")+$base)
 Stage 'smoke-admission' 'r8_yolo26_gate.py' @('seal','--smoke-job-dir',$job,'--weights-sha256',$WeightsSha256)
 $code=0
}catch{$_ | Out-String | Set-Content "$job/failure.txt";if(Test-Path "$job/stop.requested"){$code=75}}
finally{
 @{state=$(if($code -eq 0){'completed'}else{'failed'});job_id=$JobId;run=$name;exit_code=$code} | ConvertTo-Json | Set-Content "$job/status.json"
 Set-Content "$job/exit_code.txt" -Value $code -Encoding ascii
 if($awake){[void][MmdY26.Power]::SetThreadExecutionState(2147483648)}
 if($owned){$mutex.ReleaseMutex()};$mutex.Dispose()
}
"YOLO26 smoke final exit code: $code; logs: $job";exit $code
