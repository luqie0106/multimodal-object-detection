# From the Windows project root. One process, non-overwriting attempt logs.
param([Parameter(Mandatory)][ValidateSet('build','study')][string]$Phase,
      [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9-]+$')][string]$Attempt)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$dir="runs/research/mmd-r31-astra/logs/$Phase-$Attempt"
$null=New-Item -ItemType Directory -Path $dir
$env:CUDA_VISIBLE_DEVICES='-1'; $env:PYTHONUNBUFFERED='1'; $env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:NUMEXPR_NUM_THREADS='2'
$code=1
try {
  $p=Start-Process C:/Users/96451/.conda/envs/fusion/python.exe -ArgumentList @('r31_astra.py',$Phase) -NoNewWindow -PassThru -RedirectStandardOutput "$dir/stdout.log" -RedirectStandardError "$dir/stderr.log"
  $null=$p.Handle; $p.PriorityClass='BelowNormal'; $p.WaitForExit(); $p.Refresh(); $code=$p.ExitCode
  if ($null -eq $code) {throw 'Missing process exit code'}
} finally {Set-Content "$dir/exit_code.txt" $code}
Write-Output "$Phase exit=$code logs=$dir"; exit $code
