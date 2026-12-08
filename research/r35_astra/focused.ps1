$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$logs='runs/research/mmd-r35-astra/focused-01-logs'
New-Item -ItemType Directory -Path $logs -ErrorAction Stop | Out-Null
$code=1
try {
    (Get-Process -Id $PID).PriorityClass='BelowNormal'
    $env:CUDA_VISIBLE_DEVICES='-1'; $env:PYTHONUNBUFFERED='1'; $env:PYTHONUTF8='1'; $env:PYTHONDONTWRITEBYTECODE='1'
    foreach($n in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')) {[Environment]::SetEnvironmentVariable($n,'2','Process')}
    $p=Start-Process C:/Users/96451/.conda/envs/fusion/python.exe -ArgumentList @('-B','research/r35_astra/focused.py') -NoNewWindow -PassThru -RedirectStandardOutput "$logs/stdout.log" -RedirectStandardError "$logs/stderr.log"
    $null=$p.Handle; $p.PriorityClass='BelowNormal'; $p.WaitForExit(); $p.Refresh(); $code=$p.ExitCode
    if($null -eq $code){throw 'Missing exit code'}
} catch { $_ | Out-File "$logs/launcher-error.log"; $code=1 }
finally { Set-Content "$logs/exit_code.txt" $code }
Write-Output "logs=$logs; exit_code=$code"
exit $code
