#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('Start','Run','Status')][string]$Mode,
 [Parameter(Mandatory)][ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
 [ValidateRange(1,600)][int]$Limit=6,
 [ValidateSet('final','best')][string]$Weights='final',
 [ValidatePattern('^\d{8}-\d{6}$')][string]$ReplayFromJobId
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$job="runs/val/mmd-r12-rf-parity/job-$JobId"
$task="MMD-R12-RF-PARITY-$JobId"
if($Mode -eq 'Status'){
 Get-Content "$job/status.json"
 if(Test-Path "$job/exit_code.txt"){Get-Content "$job/exit_code.txt"}
 exit
}
if($Mode -eq 'Start'){
 if(Test-Path $job){throw 'Use a fresh JobId'}
 New-Item -ItemType Directory "$job/logs" -Force|Out-Null
  if($ReplayFromJobId -and !(Test-Path "runs/val/mmd-r12-rf-parity/job-$ReplayFromJobId/result/predict_default.json.gz")){throw 'Missing completed three-branch inference cache'}
  @{limit=$Limit;weights=$Weights;replay_from_job_id=$ReplayFromJobId;script_sha256=(Get-FileHash r12_rf_parity_audit.py -Algorithm SHA256).Hash;evidence_sha256=(Get-FileHash r12_rf_parity_evidence.py -Algorithm SHA256).Hash}|ConvertTo-Json|Set-Content "$job/plan.json"
 @{state='registered';gate='V08 and Best 20261128-202110 complete'}|ConvertTo-Json|Set-Content "$job/status.json"
 $engine=(Get-Process -Id $PID).Path
 $taskArguments='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -JobId {1}' -f $PSCommandPath,$JobId
 $action=New-ScheduledTaskAction -Execute $engine -Argument $taskArguments -WorkingDirectory $PSScriptRoot
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings|Out-Null
 Start-ScheduledTask $task
 "Audit registered: $JobId; logs: $job/logs; exit: $job/exit_code.txt";exit
}
. "$PSScriptRoot/r5a_windows_process.ps1"
$mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU');$owned=$false;$code=80
try{
 $plan=Get-Content "$job/plan.json" -Raw|ConvertFrom-Json
  if($plan.script_sha256 -ne (Get-FileHash r12_rf_parity_audit.py -Algorithm SHA256).Hash){throw 'Audit source changed'}
  if($plan.evidence_sha256 -ne (Get-FileHash r12_rf_parity_evidence.py -Algorithm SHA256).Hash){throw 'Evidence source changed'}
  $result="$job/result"
  if($plan.replay_from_job_id){
   $result="runs/val/mmd-r12-rf-parity/job-$($plan.replay_from_job_id)/result"
   Set-Content "$job/result_path.txt" $result
   @{state='running';stage='cpu-metadata-recovery'}|ConvertTo-Json|Set-Content "$job/status.json"
   if(!(Test-Path "$result/inference.json")){
    $r=Invoke-R5AChildProcess -PythonPath "$PSScriptRoot/.r12-envs/rfdetr/Scripts/python.exe" -PythonArgs @('r12_rf_parity_audit.py','recover','--weights',$plan.weights,'--limit',"$($plan.limit)",'--output',$result) -WorkingDirectory $PSScriptRoot -StdoutPath "$job/logs/recover.stdout.log" -StderrPath "$job/logs/recover.stderr.log" -PollSeconds 30
    $r|ConvertTo-Json -Depth 6|Set-Content "$job/logs/recover.process.json"
    $code=$r.Code;Set-Content "$job/logs/recover_exit_code.txt" $code -Encoding ascii
    if($code -ne 0 -or !$r.CleanupOk){throw "Metadata recovery failed: $code"}
   }
  }else{
 @{state='waiting';gate='V08 and Best 20261128-202110 complete'}|ConvertTo-Json|Set-Content "$job/status.json"
 $gates=@('runs/val/mmd-r13-v08-jobs/job-20261128-202110/exit_code.txt','runs/val/mmd-r12-score-recovery/job-20261128-202110/exit_code.txt')
 while(@($gates|Where-Object{!(Test-Path $_)}).Count){Start-Sleep 30}
 while(!$owned){try{$owned=$mutex.WaitOne(1000)}catch [Threading.AbandonedMutexException]{$owned=$true}}
 $pids=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid'|Where-Object{$_ -match '^\s*\d+\s*$'}|ForEach-Object{[int]$_})
 if(@(Get-Process -Name 'python*' -ErrorAction SilentlyContinue|Where-Object{$_.Id -in $pids}).Count){throw 'Existing CUDA Python workload remains active'}
 $health=Get-R5AResourceHealth -WorkingDirectory $PSScriptRoot
 if(!$health.Ok){throw "GPU/system health not ready: $($health.Reason)"}
 @{state='running';weights=$plan.weights;limit=$plan.limit}|ConvertTo-Json|Set-Content "$job/status.json"
 $r=Invoke-R5AChildProcess -PythonPath "$PSScriptRoot/.r12-envs/rfdetr/Scripts/python.exe" -PythonArgs @('r12_rf_parity_audit.py','cuda','--weights',$plan.weights,'--limit',"$($plan.limit)",'--output',"$job/result") -WorkingDirectory $PSScriptRoot -StdoutPath "$job/logs/stdout.log" -StderrPath "$job/logs/stderr.log" -PollSeconds 30
 $r|ConvertTo-Json -Depth 6|Set-Content "$job/logs/process.json"
  $code=$r.Code
  Set-Content "$job/logs/inference_exit_code.txt" $code -Encoding ascii
  if(!$r.CleanupOk -and $code -eq 0){$code=80}
  if($code -ne 0){throw "Parity inference failed: $code"}
  $mutex.ReleaseMutex();$owned=$false
  }
  @{state='running';stage='cpu-replay';weights=$plan.weights;limit=$plan.limit}|ConvertTo-Json|Set-Content "$job/status.json"
  $r=Invoke-R5AChildProcess -PythonPath "$PSScriptRoot/.r12-envs/rfdetr/Scripts/python.exe" -PythonArgs @('r12_rf_parity_audit.py','replay','--output',$result) -WorkingDirectory $PSScriptRoot -StdoutPath "$job/logs/replay.stdout.log" -StderrPath "$job/logs/replay.stderr.log" -PollSeconds 30
  $r|ConvertTo-Json -Depth 6|Set-Content "$job/logs/replay.process.json"
  $code=$r.Code;Set-Content "$job/logs/replay_exit_code.txt" $code -Encoding ascii
  if(!$r.CleanupOk -and $code -eq 0){$code=80}
}catch{$_|Format-List * -Force|Out-String|Set-Content "$job/failure.txt"}finally{
 if($owned){$mutex.ReleaseMutex()};$mutex.Dispose()
 Set-Content "$job/exit_code.txt" $code -Encoding ascii
 @{state=$(if($code -eq 0){'completed'}else{'failed'});exit_code=$code}|ConvertTo-Json|Set-Content "$job/status.json"
}
exit $code
