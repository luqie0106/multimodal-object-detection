#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('Start','Run','Status','Stop')][string]$Mode,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
 [string]$TestZip
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
. "$PSScriptRoot/r5a_windows_process.ps1"
$root='runs/val/mmd-r10-joint-cpu'
$pointer="$root/current-job.txt"
# Deliberately outside MMD-* GPU task names: this task never imports a CUDA model.
$task='CPU-R10-F3-RT1400'
$py='C:\Users\96451\.conda\envs\fusion\python.exe'
if(!$JobId -and $Mode -eq 'Start'){$JobId=Get-Date -Format 'yyyyMMdd-HHmmss'}
if(!$JobId -and (Test-Path $pointer)){$JobId=(Get-Content $pointer -Raw).Trim()}
if(!$JobId){throw 'Provide -JobId or start a job first'}
$job="$root/job-$JobId"
if($Mode -eq 'Status'){
 Get-Content "$job/status.json"
 if(Test-Path "$job/exit_code.txt"){ "Final exit code: $((Get-Content "$job/exit_code.txt" -Raw).Trim())" }
 "Logs: $job";exit 0
}
if($Mode -eq 'Stop'){
 if(!(Test-Path $job)){throw 'Unknown CPU job'}
 Set-Content "$job/stop.requested" stop -Encoding ascii
 "Stop requested: $job/stop.requested";exit 0
}
if(!$TestZip){throw '-TestZip is required'}
if($Mode -eq 'Start'){
 Get-Item -LiteralPath $py,$TestZip | Out-Null
 $scheduled=Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
 if($scheduled -and $scheduled.State -eq 'Running'){throw 'CPU task already running'}
 $TestZip=(Get-Item -LiteralPath $TestZip).FullName
 New-Item -ItemType Directory -Path $job | Out-Null
 $engine=(Get-Process -Id $PID).Path
 $arguments='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -JobId {1} -TestZip "{2}"' -f $PSCommandPath,$JobId,$TestZip
 $action=New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $PSScriptRoot
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
 Set-Content $pointer $JobId
 Start-ScheduledTask -TaskName $task
 "CPU joint task started: $JobId; logs: $job; final exit: $job/exit_code.txt";exit 0
}
$code=1
$stage='preflight'
try{
 foreach($stage in @('preflight','pack','verify','project')){
  if(Test-Path "$job/stop.requested"){$code=75;throw 'User requested stop'}
  @{state=$stage;job_id=$JobId;output="$job/F3-RT1400"} | ConvertTo-Json | Set-Content "$job/status.json"
  $dir="$job/$stage"
  New-Item -ItemType Directory -Path $dir | Out-Null
  $arguments=@('r10_joint_submission.py',$stage,'--rt-kind','1400','--test-zip',$TestZip,
    '--result-dir',"$job/F3-RT1400",'--stop-file',"$job/stop.requested")
  $r=Invoke-R5AChildProcess -PythonPath $py -PythonArgs $arguments -WorkingDirectory $PSScriptRoot -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -PollSeconds 30
  Set-Content "$dir/exit_code.txt" $r.Code -Encoding ascii
  $r | ConvertTo-Json -Depth 6 | Set-Content "$dir/process.json"
  $code=$r.Code
  if($code -ne 0 -or !$r.CleanupOk){if($code -eq 0){$code=1};throw "CPU stage $stage failed: $code"}
 }
}catch{
 $_ | Out-String | Set-Content "$job/failure.txt"
 if($code -eq 0){$code=1}
}finally{
 @{state=$(if($code -eq 0){'completed'}elseif($code -eq 75){'stopped'}else{'failed'});stage=$stage;job_id=$JobId;output="$job/F3-RT1400"} | ConvertTo-Json | Set-Content "$job/status.json"
 Set-Content "$job/exit_code.txt" $code -Encoding ascii
}
"CPU final exit code: $code; logs: $job";exit $code
