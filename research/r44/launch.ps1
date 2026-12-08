param([Parameter(Mandatory)][ValidatePattern('^[a-z0-9-]+$')][string]$Attempt,[switch]$Worker)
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
 @{utc=[datetime]::UtcNow.ToString('o');source_sha256=(Get-FileHash research/r44/run.py -Algorithm SHA256).Hash.ToLower();protocol_sha256=(Get-FileHash research/r44/protocol.json -Algorithm SHA256).Hash.ToLower();workers=4;threads=1;priority='BelowNormal'}|ConvertTo-Json|Set-Content "$base/launch.json"
 $action=New-ScheduledTaskAction -Execute (Get-Command pwsh).Source -Argument "-NoProfile -NonInteractive -File `"$PSCommandPath`" -Attempt $Attempt -Worker" -WorkingDirectory $root
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::FromHours(3)) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings|Out-Null;Start-ScheduledTask $task
 "Launch status: started $task; stdout=$logs/stdout.log; stderr=$logs/stderr.log; exit=$logs/exit_code.txt";exit 0
}
$code=1
try{
 (Get-Process -Id $PID).PriorityClass='BelowNormal'
 $env:CUDA_VISIBLE_DEVICES='-1';$env:PYTHONUNBUFFERED='1';$env:PYTHONUTF8='1';$env:PYTHONDONTWRITEBYTECODE='1'
 foreach($n in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')){[Environment]::SetEnvironmentVariable($n,'1','Process')}
 $p=Start-Process C:/Users/96451/.conda/envs/fusion/python.exe -ArgumentList @('-B','research/r44/run.py','--output',"$base/evidence") -NoNewWindow -PassThru -RedirectStandardOutput "$logs/stdout.log" -RedirectStandardError "$logs/stderr.log"
 $null=$p.Handle;$p.PriorityClass='BelowNormal';$p.WaitForExit();$p.Refresh();$code=$p.ExitCode
 if($null -eq $code){throw 'Missing exit code'}
}catch{$_|Out-File "$logs/launcher-error.log";$code=1}finally{Set-Content "$logs/exit_code.txt" $code}
exit $code
