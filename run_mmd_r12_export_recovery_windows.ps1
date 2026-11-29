#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('Start','Run','Status')][string]$Mode,
 [Parameter(Mandatory)][ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$V08JobId
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$root='runs/val/mmd-r12-jobs';$job="$root/job-$JobId";$old="$root/job-20261127-221714"
if($Mode -eq 'Status'){Get-Content "$job/status.json";if(Test-Path "$job/exit_code.txt"){Get-Content "$job/exit_code.txt"};if(Test-Path "$job/best/status.json"){Get-Content "$job/best/status.json"};exit}
if($Mode -eq 'Start'){
 if(!$V08JobId){throw 'V08JobId required'}
 if(Test-Path $job){throw 'Use a fresh successor JobId'}
 $active=Get-ScheduledTask -TaskName 'MMD-R12-EXPORT-RECOVERY' -ErrorAction SilentlyContinue
 if($active -and $active.State -in @('Running','Queued')){throw 'Recovery task is active'}
 $oldStages=Get-Content "$old/stages.json" -Raw|ConvertFrom-Json
 foreach($key in @('deim-train','deim-collect','deim-score','deim-native-score','rf-train','rf-M-1024-b2-a8-inspect-db2f4fbd')){if(!$oldStages.$key.success -or $oldStages.$key.code -ne 0){throw "Original stage not successful: $key"}}
 if($oldStages.'rf-collect'.success -or $oldStages.'rf-collect'.code -ne 1 -or (Get-Content "$old/exit_code.txt" -Raw).Trim() -ne '80'){throw 'Unexpected original failure'}
 New-Item -ItemType Directory $job|Out-Null
 @{job_id=$JobId;source_job='20261127-221714';v08_job_id=$V08JobId;script_sha256=(Get-FileHash 'r12_rf_export_recovery.py' -Algorithm SHA256).Hash}|ConvertTo-Json|Set-Content "$job/plan.json"
 $engine=(Get-Process -Id $PID).Path
 $args='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -JobId {1}' -f $PSCommandPath,$JobId
 $action=New-ScheduledTaskAction -Execute $engine -Argument $args -WorkingDirectory $PSScriptRoot
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName 'MMD-R12-EXPORT-RECOVERY' -Action $action -Principal $principal -Settings $settings -Force|Out-Null
 Start-ScheduledTask 'MMD-R12-EXPORT-RECOVERY'
 "Recovery started: $JobId; logs: $job; exit: $job/exit_code.txt";exit
}
. "$PSScriptRoot/r5a_windows_process.ps1"
$plan=Get-Content "$job/plan.json" -Raw|ConvertFrom-Json
$rf=Join-Path $PSScriptRoot '.r12-envs/rfdetr/Scripts/python.exe';$fusion='C:\Users\96451\.conda\envs\fusion\python.exe'
$name='mmd-r12-rf-M-1024-b2-a8-20261127-221714-train';$profile='M-1024-b2-a8'
$mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU');$owned=$false;$awake=$false
Add-Type -Name Power -Namespace MmdR12Recovery -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
function LockGpu {
 while(!$script:owned){try{$script:owned=$mutex.WaitOne(1000)}catch [Threading.AbandonedMutexException]{$script:owned=$true}}
 $pids=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid'|Where-Object{$_ -match '^\s*\d+\s*$'}|ForEach-Object{[int]$_})
 if(@(Get-Process -Name 'python*' -ErrorAction SilentlyContinue|Where-Object{$_.Id -in $pids}).Count){throw 'Existing CUDA Python workload remains active'}
 $health=Get-R5AResourceHealth -WorkingDirectory $PSScriptRoot;if(!$health.Ok){throw "GPU/system health not ready: $($health.Reason)"}
}
function UnlockGpu {if($script:owned){$mutex.ReleaseMutex();$script:owned=$false}}
function Stage($label,$python,[string[]]$arguments,$base){
 $dir="$base/logs/$label";New-Item -ItemType Directory $dir -Force|Out-Null
 @{state='running';stage=$label;job_id=$JobId}|ConvertTo-Json|Set-Content "$base/status.json"
 $r=Invoke-R5AChildProcess -PythonPath $python -PythonArgs $arguments -WorkingDirectory $PSScriptRoot -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -PollSeconds 30
 Set-Content "$dir/exit_code.txt" $r.Code -Encoding ascii;$r|ConvertTo-Json -Depth 6|Set-Content "$dir/process.json"
 if($r.Code -ne 0 -or !$r.CleanupOk){throw "Stage $label failed: $($r.Code)"}
}
try{
 if($plan.script_sha256 -ne (Get-FileHash 'r12_rf_export_recovery.py' -Algorithm SHA256).Hash){throw 'Export source changed'}
 LockGpu
 if([MmdR12Recovery.Power]::SetThreadExecutionState(2147483649) -eq 0){throw 'Cannot prevent idle sleep'};$awake=$true
 Stage 'rf-collect' $rf @('r12_rf_export_recovery.py','--name',$name,'--profile',$profile,'--weights','final','--output',"$job/rf-candidates") $job
 Stage 'rf-score' $fusion @('r12_candidate_eval.py','--candidate-family','rf','--candidate-dir',"$job/rf-candidates",'--output',"$job/rf-score") $job
 Stage 'joint-score' $fusion @('r12_candidate_eval.py','--joint','--deim-dir',"$old/deim-candidates",'--rf-dir',"$job/rf-candidates",'--output',"$job/joint-score") $job
 UnlockGpu
 if($awake){[void][MmdR12Recovery.Power]::SetThreadExecutionState(2147483648);$awake=$false}
 @{state='completed';stage='final-and-joint-complete';job_id=$JobId}|ConvertTo-Json|Set-Content "$job/status.json"
 Set-Content "$job/exit_code.txt" 0 -Encoding ascii
}catch{
 $_|Format-List * -Force|Out-String|Set-Content "$job/failure.txt"
 UnlockGpu
 if($awake){[void][MmdR12Recovery.Power]::SetThreadExecutionState(2147483648);$awake=$false}
 @{state='failed';stage='final-or-joint';job_id=$JobId}|ConvertTo-Json|Set-Content "$job/status.json"
 Set-Content "$job/exit_code.txt" 80 -Encoding ascii
 $mutex.Dispose();exit 80
}
# V08 is the priority: do not compete with it, even while it waits for its own mutex.
$best="$job/best";New-Item -ItemType Directory $best|Out-Null
try{
 @{state='waiting';stage='v08';job_id=$JobId}|ConvertTo-Json|Set-Content "$best/status.json"
 $v08="runs/val/mmd-r13-v08-jobs/job-$($plan.v08_job_id)"
 while(!(Test-Path "$v08/exit_code.txt")){Start-Sleep 30}
 LockGpu
 if([MmdR12Recovery.Power]::SetThreadExecutionState(2147483649) -eq 0){throw 'Cannot prevent idle sleep'};$awake=$true
 Stage 'collect' $rf @('r12_rf_export_recovery.py','--name',$name,'--profile',$profile,'--weights','best','--output',"$best/candidates") $best
 Stage 'score' $fusion @('r12_candidate_eval.py','--candidate-family','rf','--candidate-dir',"$best/candidates",'--output',"$best/score-result") $best
 UnlockGpu
 @{state='completed';stage='best-complete';job_id=$JobId}|ConvertTo-Json|Set-Content "$best/status.json";Set-Content "$best/exit_code.txt" 0 -Encoding ascii
}catch{
 $_|Format-List * -Force|Out-String|Set-Content "$best/failure.txt";UnlockGpu
 @{state='failed';stage='best';job_id=$JobId}|ConvertTo-Json|Set-Content "$best/status.json";Set-Content "$best/exit_code.txt" 80 -Encoding ascii
}finally{if($awake){[void][MmdR12Recovery.Power]::SetThreadExecutionState(2147483648)};$mutex.Dispose()}
