#Requires -Version 7.0
param([Parameter(Mandatory)][ValidateSet('prepare','export','produce','receipt')][string]$Stage,
      [Parameter(Mandatory)][ValidatePattern('^[a-z0-9-]+$')][string]$Attempt,[switch]$Worker)
$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$base=Join-Path $root "runs/ops/r43-production/attempts/$Attempt";$task="MMD-R43-Production-$Attempt"
if(!$Worker){
 if(Test-Path $base){throw 'Existing attempt'}
 $busy=@(Get-ScheduledTask|Where-Object {$_.TaskName -like 'MMD*' -and $_.State -in @('Running','Queued')})
 if($busy.Count){throw 'Active task'}
 New-Item -ItemType Directory $base|Out-Null
 $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument "-NoProfile -NonInteractive -File `"$PSCommandPath`" -Stage $Stage -Attempt $Attempt -Worker" -WorkingDirectory $root
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::FromHours(5)) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings|Out-Null
 Start-ScheduledTask $task
 "Launch status: started $task; stdout=$base/stdout.log; stderr=$base/stderr.log; exit=$base/exit_code.txt";exit 0
}
$code=80;$mutex=$null;$owned=$false;$awake=$false
try{
 if(Test-Path "$base/run.started"){throw 'Existing attempt cannot rerun'}
 New-Item -ItemType File "$base/run.started"|Out-Null
 Add-Type -Name Power -Namespace MmdC4Production -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
 if(![MmdC4Production.Power]::SetThreadExecutionState([uint32]2147483649)){throw 'Sleep hold failed'};$awake=$true
 $env:PYTHONUTF8='1';$env:PYTHONPATH=$root;$env:PYTHONUNBUFFERED='1';$env:PYTHONDONTWRITEBYTECODE='1';$env:CUDA_VISIBLE_DEVICES='-1'
 foreach($n in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')){[Environment]::SetEnvironmentVariable($n,'2','Process')}
 $py='C:/Users/96451/.conda/envs/fusion/python.exe'
 if($Stage -eq 'export'){
  $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU');try{$owned=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
  if(!$owned){throw 'GPU mutex occupied'}
  . "$root/r18_windows_gpu.ps1"
  $busy=@(Get-ScheduledTask|Where-Object {$_.TaskName -like 'MMD*' -and $_.TaskName -ne $task -and $_.State -in @('Running','Queued')})
  $python=@(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'")
  if($busy.Count -or $python.Count -or @(Get-R18BlockingGpuProcesses).Count){throw 'GPU occupied'}
  $py=Join-Path $root '.r11-envs/deim/Scripts/python.exe';$env:CUDA_VISIBLE_DEVICES='0'
 }
 . "$root/r5a_windows_process.ps1"
 $r=Invoke-R5AChildProcess -PythonPath $py -PythonArgs @("research/r43_production/$Stage.py") -WorkingDirectory $root -StdoutPath "$base/stdout.log" -StderrPath "$base/stderr.log" -DeadlineUtc ([DateTimeOffset]::UtcNow.AddHours(4).ToUnixTimeSeconds()) -PollSeconds 5
 $r|ConvertTo-Json -Depth 12|Set-Content "$base/process.json"
 $code=if(!$r.CleanupOk){81}elseif($r.TimedOut){75}else{[int]$r.Code}
}catch{($_|Out-String)|Set-Content "$base/failure.txt"}finally{
 if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()}
 if($awake){[void][MmdC4Production.Power]::SetThreadExecutionState([uint32]2147483648)}
 Set-Content "$base/exit_code.txt" $code
}
exit $code
