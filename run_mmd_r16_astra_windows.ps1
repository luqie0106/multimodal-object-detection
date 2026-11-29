#Requires -Version 7.0
param([Parameter(Mandatory)][ValidateSet('baseline','experiment','diagnose','statistics','verify','package')][string]$Phase,
      [ValidatePattern('^[a-z0-9-]+$')][string]$Attempt='first')
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
Set-Location $PSScriptRoot
$root='runs/val/mmd-r16-astra'
$log="$root/logs/$Phase-$Attempt"
if(Test-Path $log){throw 'Preserve existing phase logs'}
New-Item -ItemType Directory $log -Force|Out-Null
$source=if($Phase -eq 'package'){'r16_astra_package.py'}else{'r16_astra_research.py'}
Copy-Item $source "$log/source.py"
Copy-Item mmd_r16_astra_frozen.json "$log/config.json"
$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1'
$env:BLIS_NUM_THREADS='1';$env:CUDA_VISIBLE_DEVICES='-1';$env:PYTHONUTF8='1'
function HostSnapshot($path){
 $o=Get-CimInstance Win32_OperatingSystem
 @{time=(Get-Date -Format o);free_bytes=$o.FreePhysicalMemory*1024;cpu=(Get-CimInstance Win32_Processor).LoadPercentage;
   queue=(Get-ScheduledTask -TaskName MMD-R15-Queue).State}|ConvertTo-Json|Set-Content $path
}
HostSnapshot "$log/host-before.json"
if((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory -lt 3MB){
 Set-Content "$log/exit_code.txt" 81
 "Launch deferred: free memory below 3 GiB; logs=$log; exit code=81"
 exit 81
}
"Launch Astra $Phase; stdout=$log/stdout.log; stderr=$log/stderr.log"
try{
 $p=Start-Process -FilePath 'C:/Users/96451/.conda/envs/fusion/python.exe' -ArgumentList @('-u',"$log/source.py",$Phase) -WorkingDirectory $PSScriptRoot -RedirectStandardOutput "$log/stdout.log" -RedirectStandardError "$log/stderr.log" -PassThru
 $p.PriorityClass='BelowNormal'
 $p.WaitForExit()
 $p.Refresh()
 $code=$p.ExitCode
 @{pid=$p.Id;exit_code=$code;start=$p.StartTime.ToString('o');end=$p.ExitTime.ToString('o')}|ConvertTo-Json|Set-Content "$log/process.json"
 Set-Content "$log/exit_code.txt" $code -Encoding ascii
 HostSnapshot "$log/host-after.json"
 "Workload exit code: $code"
 exit $code
}catch{
 $_|Out-String|Set-Content "$log/launcher_failure.txt"
 Set-Content "$log/exit_code.txt" 80 -Encoding ascii
 "Workload exit code: 80; logs=$log"
 exit 80
}
