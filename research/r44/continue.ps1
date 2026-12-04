#Requires -Version 7.0
param([Parameter(Mandatory)][ValidateSet('summarize','calibrated','decoupled','hybrid','receipt')][string]$Stage,
 [Parameter(Mandatory)][ValidatePattern('^[a-z0-9-]+$')][string]$Attempt,[switch]$Worker)
$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$base=Join-Path $root "runs/research/mmd-r44/$Attempt";$logs=Join-Path $base 'logs';$task="MMD-R44-$Attempt"
if(!$Worker){
 if(Test-Path $base){throw 'Existing attempt'}
 if(!(Test-Path runs/ops/r43-production/mac-delivery-receipt.json)){throw 'Complete production delivery first'}
 $busy=@(Get-ScheduledTask|Where-Object {$_.TaskName -like 'MMD*' -and $_.State -in @('Running','Queued')})
 if($busy.Count){throw 'Existing workload'}
 New-Item -ItemType Directory $logs|Out-Null
 $protocol=if($Stage -eq 'hybrid'){'hybrid_protocol.json'}elseif($Stage -eq 'receipt'){'protocol.json'}elseif($Stage -eq 'decoupled'){'decoupled_protocol.json'}elseif($Stage -eq 'summarize'){'protocol.json'}else{'calibrated_protocol.json'}
 $script=if($Stage -eq 'hybrid'){'hybrid.py'}elseif($Stage -eq 'receipt'){'receipt.py'}elseif($Stage -eq 'summarize'){'finalize.py'}elseif($Stage -eq 'decoupled'){'decoupled.py'}else{'calibrated.py'}
 @{utc=[datetime]::UtcNow.ToString('o');stage=$Stage;source_sha256=(Get-FileHash "research/r44/$script" -Algorithm SHA256).Hash.ToLower();protocol_sha256=(Get-FileHash "research/r44/$protocol" -Algorithm SHA256).Hash.ToLower();workers=4;threads=1;priority='BelowNormal'}|ConvertTo-Json|Set-Content "$base/launch.json"
 $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument "-NoProfile -NonInteractive -File `"$PSCommandPath`" -Stage $Stage -Attempt $Attempt -Worker" -WorkingDirectory $root
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::FromHours(3)) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings|Out-Null;Start-ScheduledTask $task
 "Launch status: started $task; stdout=$logs/stdout.log; stderr=$logs/stderr.log; exit=$logs/exit_code.txt";exit 0
}
$code=1;$awake=$false
try{
 if(Test-Path "$base/run.started"){throw 'Existing attempt cannot rerun'}
 New-Item -ItemType File "$base/run.started"|Out-Null
 (Get-Process -Id $PID).PriorityClass='BelowNormal'
 Add-Type -Name Power -Namespace MmdR44Continue -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
 if(![MmdR44Continue.Power]::SetThreadExecutionState([uint32]2147483649)){throw 'Sleep hold failed'};$awake=$true
 $env:CUDA_VISIBLE_DEVICES='-1';$env:PYTHONUNBUFFERED='1';$env:PYTHONUTF8='1';$env:PYTHONDONTWRITEBYTECODE='1';$env:PYTHONPATH=$root
 foreach($n in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')){[Environment]::SetEnvironmentVariable($n,'1','Process')}
 $args=if($Stage -eq 'hybrid'){@('research/r44/hybrid.py','--output',"$base/evidence")}elseif($Stage -eq 'receipt'){@('research/r44/receipt.py','--output',"$base/evidence")}elseif($Stage -eq 'summarize'){@('research/r44/finalize.py','--source','runs/research/mmd-r44/architecture-01/evidence','--output',"$base/evidence")}elseif($Stage -eq 'decoupled'){@('research/r44/decoupled.py','--output',"$base/evidence")}else{@('research/r44/calibrated.py','--output',"$base/evidence")}
 . "$root/r5a_windows_process.ps1"
 $r=Invoke-R5AChildProcess -PythonPath C:/Users/96451/.conda/envs/fusion/python.exe -PythonArgs $args -WorkingDirectory $root -StdoutPath "$logs/stdout.log" -StderrPath "$logs/stderr.log" -DeadlineUtc ([DateTimeOffset]::UtcNow.AddHours(2.9).ToUnixTimeSeconds()) -PollSeconds 5
 $r|ConvertTo-Json -Depth 12|Set-Content "$base/process.json"
 $code=if(!$r.CleanupOk){81}elseif($r.TimedOut){75}else{[int]$r.Code}
}catch{$_|Out-File "$logs/launcher-error.log";$code=1}finally{
 if($awake){[void][MmdR44Continue.Power]::SetThreadExecutionState([uint32]2147483648)}
 Set-Content "$logs/exit_code.txt" $code
}
exit $code
