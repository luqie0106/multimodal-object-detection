# R29-B CPU-only, low priority, separate direct workload logs; no GPU task changes.
param(
    [ValidateSet('supplement','prepare','architectures','learn','finalize','audit')][string]$Phase='supplement',
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Attempt
)
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
Set-Location $PSScriptRoot
$dir=Join-Path $PSScriptRoot "runs/research/mmd-r29b-astra/logs/$Phase-$Attempt"
New-Item -ItemType Directory $dir | Out-Null
$env:CUDA_VISIBLE_DEVICES='-1'; $env:PYTORCH_ENABLE_MPS_FALLBACK='0'
$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'; $env:NUMEXPR_NUM_THREADS='2'
$env:PYTHONPATH=$PSScriptRoot; $env:PYTHONUNBUFFERED='1'; $env:PYTHONUTF8='1'
$code=1
try {
    $argsList=if($Phase -eq 'supplement'){@('r29_astra_supplement.py')}elseif($Phase -eq 'audit'){@('r29_astra_b_audit.py')}else{@('r29_astra_b.py',$Phase)}
    $p=Start-Process -FilePath 'C:/Users/96451/.conda/envs/fusion/python.exe' -ArgumentList $argsList -WorkingDirectory $PSScriptRoot -NoNewWindow -PassThru -RedirectStandardOutput "$dir/stdout.log" -RedirectStandardError "$dir/stderr.log"
    $null=$p.Handle
    $p.PriorityClass=[Diagnostics.ProcessPriorityClass]::BelowNormal
    $start=[DateTime]::UtcNow
    $p.WaitForExit()
    $p.Refresh()
    $code=$p.ExitCode
    if ($null -eq $code) { throw 'Process exit code unavailable; preserve logs and inspect completed outputs' }
    @{pid=$p.Id;priority='BelowNormal';threads=2;workers=0;seconds=([DateTime]::UtcNow-$start).TotalSeconds;exit_code=$code} | ConvertTo-Json | Set-Content "$dir/process.json"
} catch { $_ | Out-String | Set-Content "$dir/launcher_failure.txt" }
finally { Set-Content "$dir/exit_code.txt" $code }
Write-Output "Workload exit code: $code; logs: $dir/stdout.log, $dir/stderr.log"
exit $code
