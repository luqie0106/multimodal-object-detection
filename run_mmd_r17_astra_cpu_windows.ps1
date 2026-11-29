#Requires -Version 7.0
param(
 [ValidateSet(1024,1280)][int]$Resolution=1024,
 [ValidateSet('DEIM','RF','Contracts')][string]$Candidate='DEIM',
 [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_.-]+$')][string]$Attempt
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$out="runs/val/mmd-r17-astra/windows-$Attempt"
if(Test-Path $out){throw 'CPU attempt directory already exists'}
New-Item -ItemType Directory "$out/logs" -Force | Out-Null
New-Item -ItemType Directory "$out/source" -Force | Out-Null
foreach($file in @('r17_astra_deim.py','r17_astra_cpu.py','r17_astra_rf_cpu.py','run_mmd_r17_astra_cpu_windows.ps1','mmd_r17_astra_deim_tail.json','mmd_r17_astra_rf_conservative.json')){Copy-Item $file "$out/source/"}
. "$PSScriptRoot/r5a_windows_process.ps1"
$code=1
try {
 $os=Get-CimInstance Win32_OperatingSystem
 if($os.FreePhysicalMemory/1MB -lt 4){throw 'Less than4GiB RAM free; CPU admission deferred'}
 $env:CUDA_VISIBLE_DEVICES='-1';$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1'
 $env:PYTHONDONTWRITEBYTECODE='1'
 $python=if($Candidate -eq 'RF'){"$PSScriptRoot/.r12-envs/rfdetr/Scripts/python.exe"}else{"$PSScriptRoot/.r11-envs/deim/Scripts/python.exe"}
 $arguments=if($Candidate -eq 'RF'){@('r17_astra_rf_cpu.py','--output',"$out/check")}elseif($Candidate -eq 'Contracts'){@('tests/test_r17_astra_parent.py')}else{@('r17_astra_deim.py','cpu_check','--resolution',"$Resolution",'--output',"$out/check")}
 $r=Invoke-R5AChildProcess -PythonPath $python `
   -PythonArgs $arguments `
   -WorkingDirectory $PSScriptRoot -StdoutPath "$out/logs/stdout.log" -StderrPath "$out/logs/stderr.log" -PollSeconds 5 -OnPoll {
    param($child)
    $mem=Get-CimInstance Win32_OperatingSystem
    $child.Refresh()
    $descendants=@(Get-CimInstance Win32_Process -Filter "ParentProcessId=$($child.Id)" | Select-Object ProcessId,ParentProcessId,Name,CommandLine)
    @{utc=[DateTime]::UtcNow.ToString('o');free_gib=$mem.FreePhysicalMemory/1MB;root_pid=$child.Id;working_set=$child.WorkingSet64;peak_working_set=$child.PeakWorkingSet64;children=$descendants} | ConvertTo-Json -Depth 6 -Compress | Add-Content "$out/logs/resources.jsonl"
    if($mem.FreePhysicalMemory/1MB -lt 3){
     Add-Content "$out/logs/resource-stop.txt" 'Research-only child terminated because host RAM fell below3GiB'
     $child.Kill()
    }
   }
 $r | ConvertTo-Json -Depth 8 | Set-Content "$out/logs/process.json"
 $code=$r.Code
 if(!$r.CleanupOk){$code=1;throw 'Research process cleanup failed'}
} catch {
 ($_ | Out-String)+$_.ScriptStackTrace | Set-Content "$out/logs/failure.txt"
 $code=1
} finally {
 Set-Content "$out/exit_code.txt" $code -Encoding ascii
}
"R17 CPU finished; logs: $out/logs; final exit code: $code"
exit $code
