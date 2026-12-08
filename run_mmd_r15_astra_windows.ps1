#Requires -Version 7.0
param([Parameter(Mandatory)][ValidateSet('baseline','diagnose','features','learn','statistics','verify')][string]$Phase,
      [ValidatePattern('^[a-z0-9-]+$')][string]$Attempt='first')
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$root='runs/val/mmd-r15-astra'
$log="$root/logs/$Phase-$Attempt"
if(Test-Path $log){throw 'Preserve existing phase logs; do not repeat completed experiments'}
New-Item -ItemType Directory $log -Force|Out-Null
Copy-Item r15_astra_research.py "$log/source.py"
$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1';$env:PYTHONUTF8='1'
"Launch Astra $Phase; stdout=$log/stdout.log; stderr=$log/stderr.log"
try{
 $p=Start-Process -FilePath 'C:/Users/96451/.conda/envs/fusion/python.exe' -ArgumentList @('-u',"$log/source.py",$Phase) -WorkingDirectory $PSScriptRoot -RedirectStandardOutput "$log/stdout.log" -RedirectStandardError "$log/stderr.log" -PassThru
 $p.PriorityClass='BelowNormal'
 $p.WaitForExit()
 $p.Refresh()
 $code=$p.ExitCode
 @{pid=$p.Id;exit_code=$code;cpu_seconds=$p.TotalProcessorTime.TotalSeconds;peak_working_set_bytes=$p.PeakWorkingSet64;start=$p.StartTime.ToString('o');end=$p.ExitTime.ToString('o')}|ConvertTo-Json|Set-Content "$log/process.json"
 Set-Content "$log/exit_code.txt" $code -Encoding ascii
 "Workload exit code: $code"
 exit $code
}catch{
 $_|Out-String|Set-Content "$log/launcher_failure.txt"
 Set-Content "$log/exit_code.txt" 80 -Encoding ascii
 "Workload exit code: 80"
 exit 80
}
