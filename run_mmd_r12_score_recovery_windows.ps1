#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('Start','Run','Status')][string]$Mode,
 [Parameter(Mandatory)][ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
 [ValidateSet('FinalScore','Best')][string]$Kind,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$AfterV08JobId
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$job="runs/val/mmd-r12-score-recovery/job-$JobId"
if($Mode -eq 'Status'){Get-Content "$job/status.json";if(Test-Path "$job/exit_code.txt"){Get-Content "$job/exit_code.txt"};exit}
if($Mode -eq 'Start'){
 if(!$Kind){throw 'Specify Kind'}
 if($Kind -eq 'Best' -and !$AfterV08JobId){throw 'Best requires V08 JobId'}
 if(Test-Path $job){throw 'Use a fresh JobId'}
 $taskName="MMD-R12-$Kind-Recovery"
 $task=Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
 if($task -and $task.State -in @('Running','Queued')){throw 'Recovery task is active'}
 New-Item -ItemType Directory $job -Force|Out-Null
 @{job_id=$JobId;kind=$Kind;after_v08_job_id=$AfterV08JobId}|ConvertTo-Json|Set-Content "$job/plan.json"
 $engine=(Get-Process -Id $PID).Path
 $args='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -JobId {1}' -f $PSCommandPath,$JobId
 $action=New-ScheduledTaskAction -Execute $engine -Argument $args -WorkingDirectory $PSScriptRoot
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force|Out-Null
 Start-ScheduledTask $taskName
 "Started $Kind $JobId; logs: $job; exit: $job/exit_code.txt";exit
}
. "$PSScriptRoot/r5a_windows_process.ps1"
$plan=Get-Content "$job/plan.json" -Raw|ConvertFrom-Json
$fusion='C:\Users\96451\.conda\envs\fusion\python.exe';$rf=Join-Path $PSScriptRoot '.r12-envs/rfdetr/Scripts/python.exe'
$source='runs/val/mmd-r12-jobs/job-20261128-201216/rf-candidates'
$deim='runs/val/mmd-r12-jobs/job-20261127-221714/deim-candidates'
$name='mmd-r12-rf-M-1024-b2-a8-20261127-221714-train';$profile='M-1024-b2-a8'
$mutex=$null;$owned=$false;$awake=$false
function Publish($state,$stage){@{state=$state;stage=$stage;job_id=$JobId;kind=$plan.kind}|ConvertTo-Json|Set-Content "$job/status.json"}
function Stage($label,$python,[string[]]$arguments){
 $dir="$job/logs/$label";New-Item -ItemType Directory $dir -Force|Out-Null;Publish 'running' $label
 $r=Invoke-R5AChildProcess -PythonPath $python -PythonArgs $arguments -WorkingDirectory $PSScriptRoot -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -PollSeconds 30
 Set-Content "$dir/exit_code.txt" $r.Code -Encoding ascii;$r|ConvertTo-Json -Depth 6|Set-Content "$dir/process.json"
 if($r.Code -ne 0 -or !$r.CleanupOk){throw "Stage $label failed: $($r.Code)"}
}
try{
 if($plan.kind -eq 'FinalScore'){
  Stage 'verify-final' $fusion @('r12_rf_verify_candidates.py',$source)
  Stage 'rf-score' $fusion @('r12_candidate_eval.py','--candidate-family','rf','--candidate-dir',$source,'--output',"$job/rf-score")
  Stage 'joint-score' $fusion @('r12_candidate_eval.py','--joint','--deim-dir',$deim,'--rf-dir',$source,'--output',"$job/joint-score")
 }elseif($plan.kind -eq 'Best'){
  $v08="runs/val/mmd-r13-v08-jobs/job-$($plan.after_v08_job_id)"
  Publish 'waiting' 'v08'
  while(!(Test-Path "$v08/exit_code.txt")){Start-Sleep 30}
  $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
  while(!$owned){try{$owned=$mutex.WaitOne(1000)}catch [Threading.AbandonedMutexException]{$owned=$true}}
  $pids=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid'|Where-Object{$_ -match '^\s*\d+\s*$'}|ForEach-Object{[int]$_})
  if(@(Get-Process -Name 'python*' -ErrorAction SilentlyContinue|Where-Object{$_.Id -in $pids}).Count){throw 'Existing CUDA Python workload remains active'}
  $health=Get-R5AResourceHealth -WorkingDirectory $PSScriptRoot;if(!$health.Ok){throw "GPU/system health not ready: $($health.Reason)"}
  Add-Type -Name Power -Namespace MmdR12Score -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
  if([MmdR12Score.Power]::SetThreadExecutionState(2147483649) -eq 0){throw 'Cannot prevent idle sleep'};$awake=$true
  Stage 'best-collect' $rf @('r12_rf_export_recovery.py','--name',$name,'--profile',$profile,'--weights','best','--output',"$job/best-candidates")
  if($awake){[void][MmdR12Score.Power]::SetThreadExecutionState(2147483648);$awake=$false}
  $mutex.ReleaseMutex();$owned=$false
  Stage 'best-score' $fusion @('r12_candidate_eval.py','--candidate-family','rf','--candidate-dir',"$job/best-candidates",'--output',"$job/best-score")
 }else{throw 'Unknown saved kind'}
 Publish 'completed' 'complete';Set-Content "$job/exit_code.txt" 0 -Encoding ascii
}catch{
 $_|Format-List * -Force|Out-String|Set-Content "$job/failure.txt"
 Publish 'failed' 'failed';Set-Content "$job/exit_code.txt" 80 -Encoding ascii
}finally{
 if($awake){[void][MmdR12Score.Power]::SetThreadExecutionState(2147483648)}
 if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()}
}
