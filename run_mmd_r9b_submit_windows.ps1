#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('Start','Recover','Run','Status','Stop')][string]$Mode,
 [ValidateSet('Start','Recover')][string]$Kind,
 [ValidateSet('default','enhanced')][string]$Recipe='default',
 [string]$TestZip,
 [string]$RTCache='runs/val/mmd-r9b-submit/source-20261126-101940/candidate-export',
 [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
. "$PSScriptRoot/r5a_windows_process.ps1"
$task='MMD-R9B-Submit';$root='runs/val/mmd-r9b-submit';$pointer="$root/current-job.txt"
$python='C:\Users\96451\.conda\envs\fusion\python.exe'
if(!$JobId -and $Mode -in @('Start','Recover')){$JobId=Get-Date -Format 'yyyyMMdd-HHmmss'}
if(!$JobId -and (Test-Path $pointer)){$JobId=(Get-Content $pointer -Raw).Trim()}
if(!$JobId){throw 'Provide JobId or launch a preparation first'}
$job="$root/job-$JobId"
if($Mode -eq 'Status'){
 Get-Content "$job/status.json"
 if(Test-Path "$job/exit_code.txt"){"Final exit code: $((Get-Content "$job/exit_code.txt" -Raw).Trim())"}
 "Logs: $job";exit 0
}
if($Mode -eq 'Stop'){
 if(!(Test-Path $job)){throw 'Unknown job'}
 Set-Content "$job/stop.requested" -Value stop -Encoding ascii
 "Cooperative stop requested: $job/stop.requested";exit 0
}
function Assert-GpuIdle {
 $active=@(Get-ScheduledTask | Where-Object {$_.State -eq 'Running' -and $_.TaskName -match '^MMD[-_]' -and $_.TaskName -ne $task -and $_.TaskName -ne 'MMD-R8-E0-CPU'})
 $pids=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid' | Where-Object {$_ -match '^\s*\d+\s*$'} | ForEach-Object {[int]$_})
 $busy=@(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object {$_.Id -in $pids})
 if($active.Count -or $busy.Count){throw 'Another workload is active; leave R8 unchanged and run this after it finishes'}
}
if(!$TestZip){throw 'Provide official -TestZip; no automatic dataset search'}
if($Mode -in @('Start','Recover')){
 if(Test-Path $job){throw 'Preserve existing job evidence; use a fresh JobId'}
 if($Mode -eq 'Start'){Assert-GpuIdle}
 if($Mode -eq 'Recover' -and !(Test-Path "$RTCache/report.json")){throw 'CPU recovery requires an existing completed raw RT cache'}
 $scheduled=Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
 if($scheduled -and $scheduled.State -eq 'Running'){throw 'R9B preparation is already running'}
 Get-Item -LiteralPath @($python,$TestZip,"mmd_r9b_$Recipe.json") | Out-Null
 $TestZip=(Get-Item -LiteralPath $TestZip).FullName
 New-Item -ItemType Directory -Path $job | Out-Null
 $engine=(Get-Process -Id $PID).Path
 $arguments=@('-NoProfile','-NonInteractive','-WindowStyle','Hidden','-ExecutionPolicy','Bypass','-File',$PSCommandPath,
  '-Mode','Run','-Kind',$Mode,'-Recipe',$Recipe,'-TestZip',$TestZip,'-RTCache',$RTCache,'-JobId',$JobId)
 $encodedArguments=($arguments | ForEach-Object {ConvertTo-R5AWindowsArgument ([string]$_)}) -join ' '
 $action=New-ScheduledTaskAction -Execute $engine -Argument $encodedArguments -WorkingDirectory $PSScriptRoot
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
 Set-Content $pointer -Value $JobId -Encoding utf8
 Start-ScheduledTask -TaskName $task
 "R9B preparation launched: $JobId; recipe=$Recipe; logs=$job; final exit=$job/exit_code.txt"
 exit 0
}
if(!$Kind){throw 'Internal Run requires -Kind'}
function Publish([string]$State){
 @{job_id=$JobId;state=$State;kind=$Kind;recipe=$Recipe;cache=$RTCache;output="$job/$Recipe"} | ConvertTo-Json | Set-Content "$job/status.json" -Encoding utf8
}
function Stage([string]$Name){
 if(Test-Path "$job/stop.requested"){throw 'User requested stop'}
 Publish $Name
 $log="$job/$Name";New-Item -ItemType Directory -Path $log | Out-Null
 $arguments=@('r9b_submission.py',$Name,'--recipe',"mmd_r9b_$Recipe.json",'--test-zip',$TestZip,
   '--rt-cache',$RTCache,'--result-dir',"$job/$Recipe",'--stop-file',"$job/stop.requested")
 $child=Invoke-R5AChildProcess -PythonPath $python -PythonArgs $arguments -WorkingDirectory $PSScriptRoot -StdoutPath "$log/stdout.log" -StderrPath "$log/stderr.log" -PollSeconds 30
 Set-Content "$log/exit_code.txt" -Value $child.Code -Encoding ascii
 $child | ConvertTo-Json -Depth 5 | Set-Content "$log/process.json" -Encoding utf8
 if($child.Code -ne 0 -or !$child.CleanupOk){throw "Stage $Name failed: $($child.Code)"}
}
$code=1;$owned=$false;$awake=$false
$mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
try{
 if($Kind -eq 'Start'){
  try{$owned=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
  if(!$owned){throw 'Another workload holds the shared GPU lock'}
  Assert-GpuIdle
  Add-Type -Name Power -Namespace MmdR9B -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
  if([MmdR9B.Power]::SetThreadExecutionState(2147483649) -eq 0){throw 'Failed to prevent idle sleep'}
  $awake=$true
 }
 Stage 'preflight'
 # Recovery never calls the only inference entry, even if its cache is invalid.
 if($Kind -eq 'Start'){Stage 'collect'}
 Stage 'pack';Stage 'verify';Stage 'project'
 $code=0
}catch{
 $_ | Out-String | Set-Content "$job/failure.txt" -Encoding utf8
 if(Test-Path "$job/stop.requested"){$code=75}
}finally{
 Set-Content "$job/exit_code.txt" -Value $code -Encoding ascii
 Publish $(if($code -eq 0){'completed'}elseif($code -eq 75){'stopped'}else{'failed'})
 if($awake){[void][MmdR9B.Power]::SetThreadExecutionState(2147483648)}
 if($owned){$mutex.ReleaseMutex()};$mutex.Dispose()
}
"R9B preparation final exit code: $code; logs=$job"
exit $code
