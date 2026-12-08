#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('Start','Run','Status')][string]$Mode,
 [Parameter(Mandatory)][ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$SixJobId='20261128-205929',
 [ValidateSet('final','best')][string]$Weights='final'
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$job="runs/val/mmd-r12-rf-native/job-$JobId";$task="MMD-R12-RF-NATIVE-$JobId"
if($Mode -eq 'Status'){Get-Content "$job/status.json";if(Test-Path "$job/exit_code.txt"){Get-Content "$job/exit_code.txt"};exit}
if($Mode -eq 'Start'){
 if(Test-Path $job){throw 'Use a fresh JobId'}
 $six="runs/val/mmd-r12-rf-parity/job-$SixJobId/result"
 $audit=Get-Content "$six/audit.json" -Raw|ConvertFrom-Json
 if(!$audit.evaluator_parity_passed -or $audit.records.Count -ne 6){throw 'Six-image closure required'}
 New-Item -ItemType Directory "$job/logs","$job/source" -Force|Out-Null
 $hashes=@{};foreach($name in @('r12_rf_native_confirm.py','r12_rf_parity_audit.py','r12_rf_parity_evidence.py','run_mmd_r12_rf_native_windows.ps1')){
  $hashes[$name]=(Get-FileHash $name -Algorithm SHA256).Hash;Copy-Item $name "$job/source"
 }
  @{six=$six;weights=$Weights;source_sha256=$hashes}|ConvertTo-Json -Depth 5|Set-Content "$job/plan.json"
 $engine=(Get-Process -Id $PID).Path
 $arguments='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -JobId {1}' -f $PSCommandPath,$JobId
 $action=New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $PSScriptRoot
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings|Out-Null
 Start-ScheduledTask $task
 "Native confirmation started: $JobId; logs: $job/logs; exit: $job/exit_code.txt";exit
}
. "$PSScriptRoot/r5a_windows_process.ps1"
$owned=$false;$mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU');$code=80
try{
 $plan=Get-Content "$job/plan.json" -Raw|ConvertFrom-Json
 foreach($p in $plan.source_sha256.PSObject.Properties){if($p.Value -ne (Get-FileHash $p.Name -Algorithm SHA256).Hash){throw 'Confirmation source changed'}}
 @{state='waiting';stage='gpu'}|ConvertTo-Json|Set-Content "$job/status.json"
 while(!$owned){try{$owned=$mutex.WaitOne(1000)}catch [Threading.AbandonedMutexException]{$owned=$true}}
 $pids=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid'|Where-Object{$_ -match '^\s*\d+\s*$'}|ForEach-Object{[int]$_})
 if(@(Get-Process -Name 'python*' -ErrorAction SilentlyContinue|Where-Object{$_.Id -in $pids}).Count){throw 'Existing CUDA Python workload remains active'}
 $health=Get-R5AResourceHealth -WorkingDirectory $PSScriptRoot;if(!$health.Ok){throw "Resource health: $($health.Reason)"}
 foreach($stage in @('collect','score')){
  @{state='running';stage=$stage}|ConvertTo-Json|Set-Content "$job/status.json"
  $weights='final';if($plan.weights){$weights=$plan.weights}
  $r=Invoke-R5AChildProcess -PythonPath "$PSScriptRoot/.r12-envs/rfdetr/Scripts/python.exe" -PythonArgs @('r12_rf_native_confirm.py',$stage,'--weights',$weights,'--six',$plan.six,'--output',"$job/result") -WorkingDirectory $PSScriptRoot -StdoutPath "$job/logs/$stage.stdout.log" -StderrPath "$job/logs/$stage.stderr.log" -PollSeconds 30
  $r|ConvertTo-Json -Depth 6|Set-Content "$job/logs/$stage.process.json";Set-Content "$job/logs/$stage.exit_code.txt" $r.Code -Encoding ascii
  $code=$r.Code;if(!$r.CleanupOk -and $code -eq 0){$code=80};if($code -ne 0){throw "Native $stage failed: $code"}
  if($owned){$mutex.ReleaseMutex();$owned=$false}
 }
}catch{if($code -eq 0){$code=80};$_|Format-List * -Force|Out-String|Set-Content "$job/failure.txt"}finally{
 if($owned){$mutex.ReleaseMutex()};$mutex.Dispose()
 Set-Content "$job/exit_code.txt" $code -Encoding ascii
 @{state=$(if($code -eq 0){'completed'}else{'failed'});exit_code=$code}|ConvertTo-Json|Set-Content "$job/status.json"
}
exit $code
