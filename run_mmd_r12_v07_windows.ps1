#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('Start','Run','Status','Stop')][string]$Mode,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$AfterR12JobId,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$ResumeR12JobId,
 [string]$TestZip,
 [string]$R10JobId='20261127-082551'
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$repo=$PSScriptRoot;$py='C:\Users\96451\.conda\envs\fusion\python.exe'
$root='runs/val/mmd-r12-v07-jobs';$pointer="$root/current-job.txt"
if(!$JobId -and $Mode -eq 'Start'){$JobId=Get-Date -Format 'yyyyMMdd-HHmmss'}
if(!$JobId -and (Test-Path $pointer)){$JobId=(Get-Content $pointer -Raw).Trim()}
if(!$JobId){throw 'Provide the V07 JobId'}
$job="$root/job-$JobId";$stop="$job/stop.requested"
if($Mode -eq 'Status'){Get-Content "$job/status.json";if(Test-Path "$job/exit_code.txt"){Get-Content "$job/exit_code.txt"};"Logs: $job";exit 0}
if($Mode -eq 'Stop'){Set-Content $stop stop -Encoding ascii;"V07 cooperative stop requested: $stop";exit 0}
function CodeIdentity{
 $files=@('r12_v07_submission.py','run_mmd_r12_v07_windows.ps1','r10_joint_submission.py','r9b_fusion.py','postproc_eval.py','r9_cpu/d2_rt_duplicates_lib.py','mmd_r10_rtdetr_full.json')
 return (($files | ForEach-Object{"$_=$((Get-FileHash $_ -Algorithm SHA256).Hash)"}) -join "`n")
}
if($Mode -eq 'Start'){
 if(!$TestZip){throw 'Require -TestZip'}
 if($AfterR12JobId -and $ResumeR12JobId){throw 'Choose either prior-R12 waiting or V07-first R12 resume handoff'}
 if($ResumeR12JobId){Get-Item "runs/val/mmd-r12-jobs/job-$ResumeR12JobId/plan.json" | Out-Null}
 if(Test-Path $job){throw 'Use a fresh V07 JobId; existing results are preserved'}
 Get-Item $py,$TestZip | Out-Null
 $active=Get-ScheduledTask -TaskName WAIT-R12-V07 -ErrorAction SilentlyContinue
 if($active -and $active.State -eq 'Running'){throw 'V07 is already running'}
 New-Item -ItemType Directory $job -Force | Out-Null
 @{test_zip=(Get-Item $TestZip).FullName;after_r12_job_id=$AfterR12JobId;resume_r12_job_id=$ResumeR12JobId;r10_job_id=$R10JobId;code_identity=(CodeIdentity)} | ConvertTo-Json | Set-Content "$job/plan.json"
 $engine=(Get-Process -Id $PID).Path
 $arguments='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -JobId {1}' -f $PSCommandPath,$JobId
 $action=New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName WAIT-R12-V07 -Action $action -Principal $principal -Settings $settings -Force | Out-Null
 Set-Content $pointer $JobId;Start-ScheduledTask WAIT-R12-V07
 "V07 started: $JobId; logs: $job; exit: $job/exit_code.txt";exit 0
}
$env:YOLO_OFFLINE='true';$env:YOLO_AUTOINSTALL='false'
$code=1;$owned=$false;$mutex=$null;$stage='initializing';$awake=$false
function CheckStop{if(Test-Path $stop){$script:code=75;throw 'User requested V07 stop'}}
function Publish($state){@{state=$state;stage=$stage;job_id=$JobId;logs=$job} | ConvertTo-Json | Set-Content "$job/status.json"}
try{
 . "$repo/r5a_windows_process.ps1"
 $plan=Get-Content "$job/plan.json" -Raw | ConvertFrom-Json
 if($plan.code_identity -ne (CodeIdentity)){throw 'V07 source/config changed after scheduling'}
 $r10="runs/val/mmd-r10-rtdetr-full-jobs/job-$($plan.r10_job_id)"
 if($plan.after_r12_job_id){
 $dependency="runs/val/mmd-r12-jobs/job-$($plan.after_r12_job_id)"
 $stage='waiting-for-restored-R12';Publish 'waiting'
 while(!(Test-Path "$dependency/exit_code.txt")){CheckStop;Start-Sleep 30}
 if((Get-Content "$dependency/exit_code.txt" -Raw).Trim() -ne '0'){throw 'Restored R12 did not exit0; preserve its GPU priority and review before V07'}
 }
 $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
 while(!$owned){CheckStop;try{$owned=$mutex.WaitOne(1000)}catch [Threading.AbandonedMutexException]{$owned=$true}}
 $pids=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid' | Where-Object{$_ -match '^\s*\d+\s*$'} | ForEach-Object{[int]$_})
 if(@(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object{$_.Id -in $pids}).Count){throw 'Existing CUDA Python workload remains active'}
 $health=Get-R5AResourceHealth -WorkingDirectory $repo;if(!$health.Ok){throw "GPU/system health not ready: $($health.Reason)"}
 Add-Type -Name Power -Namespace MmdV07 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
 if([MmdV07.Power]::SetThreadExecutionState(2147483649) -eq 0){throw 'Cannot prevent idle sleep'};$awake=$true
 $trainingExit=(Get-Content "$r10/training_exit_path.txt" -Raw).Trim()
 $common=@('--v06-result',"$r10/F3-RTfull",'--rt-run',"mmd-r10-rtdetr-full-$($plan.r10_job_id)-train",'--rt-training-exit',$trainingExit,
  '--rt-cache',"$r10/test-candidates",'--test-zip',[string]$plan.test_zip,'--high-cache',"$job/rtfull1280-candidates",'--result-dir',"$job/V07",'--stop-file',$stop)
 foreach($stage in @('preflight','collect','pack','verify','audit','project')){
  CheckStop;Publish 'running';$dir="$job/$stage";New-Item -ItemType Directory $dir | Out-Null
  $r=Invoke-R5AChildProcess -PythonPath $py -PythonArgs (@('r12_v07_submission.py',$stage)+$common) -WorkingDirectory $repo -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -PollSeconds 30
  Set-Content "$dir/exit_code.txt" $r.Code -Encoding ascii;$r | ConvertTo-Json -Depth 6 | Set-Content "$dir/process.json"
  $code=$r.Code;if($code -ne 0 -or !$r.CleanupOk){if($code -eq 0){$code=80};throw "V07 stage $stage failed: $code"}
 }
 $code=0
}catch{$_ | Format-List * -Force | Out-String | Set-Content "$job/failure.txt";if(Test-Path $stop){$code=75}elseif($code -in @(0,1)){$code=80}}
finally{
 if($awake){[void][MmdV07.Power]::SetThreadExecutionState(2147483648)}
 if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()}
 Set-Content "$job/exit_code.txt" $code -Encoding ascii;Publish $(if($code -eq 0){'completed'}elseif($code -eq 75){'stopped'}else{'failed'})
}
if($code -eq 0 -and $plan.resume_r12_job_id){
 $stage='r12-resume-handoff'
 # GPU mutex is already released above; only schedule the prepared R12 continuation.
 $engine=(Get-Process -Id $PID).Path
 & $engine -NoProfile -NonInteractive -File "$repo/run_mmd_r12_windows.ps1" -Mode Queue -JobId ([string]$plan.resume_r12_job_id) -Resume 1> "$job/r12-resume.stdout.log" 2> "$job/r12-resume.stderr.log"
 $handoff=$LASTEXITCODE
 @{r12_job_id=$plan.resume_r12_job_id;launch_exit_code=$handoff;v07_materials_verified=$true} | ConvertTo-Json | Set-Content "$job/r12-resume.json"
 if($handoff -ne 0){$code=80;Set-Content "$job/exit_code.txt" $code -Encoding ascii;Publish 'handoff-failed'}
}
exit $code
