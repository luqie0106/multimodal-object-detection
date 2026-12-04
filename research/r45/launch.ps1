#Requires -Version 7.0
param([Parameter(Mandatory)][ValidateSet('admission','formal','resume','pause','repair-export','accept')][string]$Mode,
 [Parameter(Mandatory)][ValidatePattern('^[a-z0-9-]+$')][string]$Attempt,
 [ValidateSet('large','base','small')][string]$Size='large',[switch]$Worker,
 [ValidatePattern('^[a-z0-9-]+$')][string]$StageId)
$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$base=Join-Path $root "runs/ops/r45/$Attempt";$logs=Join-Path $base 'logs'
$python=Join-Path $root '.r45-envs/ltdetr/Scripts/python.exe'
if($Mode -eq 'pause'){
 if(!(Test-Path "$base/formal/request.json")){throw 'No formal run to pause'}
 @{utc=[datetime]::UtcNow.ToString('o');requested=$true}|ConvertTo-Json|Set-Content "$base/formal/PAUSE_REQUESTED"
 "Status: pause requested at next optimizer boundary; checkpoint=$base/formal/native/checkpoints/last.ckpt; receipt=$base/formal/pause_complete.json";exit 0
}
if(!$StageId){$StageId=if($Mode -in @('resume','repair-export','accept')){"$Mode-$([datetime]::UtcNow.ToString('yyyyMMddHHmmssfff'))"}else{$Mode}}
$task="MMD-R45-$Attempt-$StageId"
if(!$Worker){
 if(!(Test-Path $python)){throw 'Isolated environment missing'}
 if(Test-Path "$logs/$StageId.exit_code.txt"){throw 'Existing stage receipt; use a fresh attempt or explicit resume'}
 $busy=@(Get-ScheduledTask|Where-Object {$_.TaskName -like 'MMD*' -and $_.State -in @('Running','Queued')})
 if($busy.Count){throw 'Existing MMD workload'}
 New-Item -ItemType Directory $logs -Force|Out-Null
 if($Mode -in @('formal','resume')){
  if(!(Test-Path "$base/admission/accepted.json")){throw 'Real1024 acceptance required'}
  $accepted=Get-Content "$base/admission/accepted.json" -Raw|ConvertFrom-Json
  if($accepted.model -ne $Size){throw 'Accepted model differs'}
  foreach($f in 'runtime.py','portable_data.py','state_audit.py','protocol.json'){
   if($accepted.source_sha256.$f -ne (Get-FileHash "research/r45/$f" -Algorithm SHA256).Hash.ToLower()){throw "Deployed $f differs from accepted source"}}
 }
 @{utc=[datetime]::UtcNow.ToString('o');mode=$Mode;size=$Size;attempt=$Attempt;priority='Normal';
 sources=@(Get-ChildItem $PSScriptRoot -File|ForEach-Object {@{name=$_.Name;sha256=(Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower()}})}|ConvertTo-Json -Depth 6|Set-Content "$logs/$StageId.launch.json"
 $action=New-ScheduledTaskAction -Execute (Get-Command pwsh).Source -Argument "-NoProfile -NonInteractive -File `"$PSCommandPath`" -Mode $Mode -Attempt $Attempt -Size $Size -StageId $StageId -Worker" -WorkingDirectory $root
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings|Out-Null
 Start-ScheduledTask $task
 "Launch status: started $task; stdout=$logs/*.stdout.log; stderr=$logs/*.stderr.log; exit=$logs/$StageId.exit_code.txt";exit 0
}
$code=1;$awake=$false
function Run-Stage($Name,$Exe,$Arguments,$Allow=0){
 $p=Start-Process $Exe -ArgumentList $Arguments -NoNewWindow -PassThru -RedirectStandardOutput "$logs/$Name.stdout.log" -RedirectStandardError "$logs/$Name.stderr.log"
 $null=$p.Handle;$p.PriorityClass='Normal';$p.WaitForExit();$p.Refresh()
 if($null -eq $p.ExitCode){throw 'Missing child exit code'}
 Set-Content "$logs/$Name.exit_code.txt" $p.ExitCode
 if($p.ExitCode -ne 0 -and $p.ExitCode -ne $Allow){$script:workCode=$p.ExitCode;throw "$Name exit: $($p.ExitCode)"}
}
try{
 (Get-Process -Id $PID).PriorityClass='Normal'
 Add-Type -Name Power -Namespace MmdR45 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
 if(![MmdR45.Power]::SetThreadExecutionState([uint32]2147483649)){throw 'Sleep hold failed'};$awake=$true
 $env:PYTHONUNBUFFERED='1';$env:PYTHONUTF8='1';$env:PYTHONDONTWRITEBYTECODE='1';$env:PYTHONNOUSERSITE='1';$env:PYTHONPATH=$root
 $env:LIGHTLY_TRAIN_MODEL_CACHE_DIR="$root/weights/pretrained/ltdetr";$env:LIGHTLY_TRAIN_CACHE_DIR="$root/cache/r45"
 $env:OMP_NUM_THREADS='2';$env:MKL_NUM_THREADS='2';$env:OPENBLAS_NUM_THREADS='1'
 if($Mode -eq 'repair-export'){
  Run-Stage $StageId $python @('-B','research/r45/runtime.py','export','--out',"$base/admission/export",'--checkpoint',"$base/admission/native/exported_models/exported_last.pt",'--smoke')
 }elseif($Mode -eq 'accept'){
  Run-Stage $StageId $python @('-B','research/r45/accept.py','--base',$base,'--size',$Size)
 }elseif($Mode -eq 'admission'){
  New-Item -ItemType Directory "$base/admission" -Force|Out-Null
  '{"after_step":2}'|Set-Content "$base/admission/PAUSE_REQUESTED"
  Run-Stage 'admit-save' $python @('-B','research/r45/runtime.py','train','--size',$Size,'--out',"$base/admission",'--smoke') 75
  Run-Stage 'admit-resume' $python @('-B','research/r45/runtime.py','train','--size',$Size,'--out',"$base/admission",'--smoke','--resume')
  Run-Stage 'admit-export' $python @('-B','research/r45/runtime.py','export','--out',"$base/admission/export",'--checkpoint',"$base/admission/native/exported_models/exported_last.pt",'--smoke')
 }else{
  $extra=if($Mode -eq 'resume'){@('--resume')}else{@()}
  Run-Stage $StageId $python (@('-B','research/r45/runtime.py','train','--size',$Size,'--out',"$base/formal")+$extra)
  Run-Stage 'export-final' $python @('-B','research/r45/runtime.py','export','--out',"$base/endpoint-final",'--checkpoint',"$base/formal/native/exported_models/exported_last.pt")
  $best="$base/formal/native/exported_models/exported_best.pt"
  if(Test-Path $best){Run-Stage 'export-best' $python @('-B','research/r45/runtime.py','export','--out',"$base/endpoint-best",'--checkpoint',$best)}
  Run-Stage 'evaluate-final' 'C:/Users/96451/.conda/envs/fusion/python.exe' @('-B','research/r45/evaluate.py','--candidates',"$base/endpoint-final/candidates.json.gz",'--output',"$base/evaluation-final",'--asset-root',$root)
  if(Test-Path $best){Run-Stage 'evaluate-best' 'C:/Users/96451/.conda/envs/fusion/python.exe' @('-B','research/r45/evaluate.py','--candidates',"$base/endpoint-best/candidates.json.gz",'--output',"$base/evaluation-best",'--asset-root',$root)}
 }
 $code=0
}catch{$_|Out-File "$logs/$StageId.launcher-error.log";$code=if($script:workCode -eq 75){75}else{1}}finally{
 if($awake){[void][MmdR45.Power]::SetThreadExecutionState([uint32]2147483648)}
 Set-Content "$logs/$StageId.exit_code.txt" $code
}
exit $code
