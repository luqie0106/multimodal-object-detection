#Requires -Version 7.0
param([ValidateSet('Setup','Check','Tests','Score','Schedule','Review')][string]$Mode='Check',[Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_.-]+$')][string]$Attempt,[string]$CandidateDir='runs/ops/r18-preparation/cpu-01/check/export')
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$out="runs/ops/r18-preparation/$Attempt"
if(Test-Path $out){throw 'Use a fresh CPU attempt'}
New-Item -ItemType Directory "$out/logs" -Force | Out-Null
. "$PSScriptRoot/r5a_windows_process.ps1"
$env:CUDA_VISIBLE_DEVICES='-1';$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1';$env:PYTHONDONTWRITEBYTECODE='1'
$code=1
try{
 if((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB -lt 4){throw 'Insufficient free RAM for CPU preparation'}
 $py="$PSScriptRoot/.r18-envs/cascade/Scripts/python.exe"
 $args=@('r18_cascade.py','cpu','--output',"$out/check")
 if($Mode -eq 'Setup'){$py='C:/Users/96451/.conda/envs/fusion/python.exe';$args=@('r18_setup.py')}
  if($Mode -eq 'Tests'){$args=@('r18_tests.py','--output',"$out/tests.json")}
  if($Mode -eq 'Schedule'){$args=@('r18_schedule_check.py','--output',"$out/schedule.json")}
  if($Mode -eq 'Review'){$args=@('r18_review_check.py','--output',"$out/review.json")}
 if($Mode -eq 'Score'){$args=@('r18_score.py','--candidate-dir',$CandidateDir,'--output',"$out/score",'--cpu-probe')}
 $r=Invoke-R5AChildProcess -PythonPath $py -PythonArgs $args -WorkingDirectory $PSScriptRoot -StdoutPath "$out/logs/stdout.log" -StderrPath "$out/logs/stderr.log" -PollSeconds 10 -OnPoll {
  param($child)
  try{$child.PriorityClass='BelowNormal'}catch{}
  foreach($p in Get-CimInstance Win32_Process -Filter "ParentProcessId=$($child.Id)") {try{(Get-Process -Id $p.ProcessId).PriorityClass='BelowNormal'}catch{}}
  $free=(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB
  @{utc=[DateTime]::UtcNow.ToString('o');free_gib=$free;pid=$child.Id} | ConvertTo-Json -Compress | Add-Content "$out/logs/resources.jsonl"
  if($free -lt 3){Add-Content "$out/logs/resource-stop.txt" 'CPU preparation stopped: free RAM below3GiB';$child.Kill()}
 }
 $r | ConvertTo-Json -Depth 6 | Set-Content "$out/logs/process.json"
 $code=$r.Code
 if(!$r.CleanupOk){$code=1}
}catch{($_ | Out-String)+$_.ScriptStackTrace | Set-Content "$out/logs/failure.txt"}finally{Set-Content "$out/exit_code.txt" $code}
"R18 CPU $Mode finished; logs: $out/logs; final exit code: $code"
exit $code
