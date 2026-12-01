param([string]$Phase = 'prepare', [string]$Attempt = '')
$ErrorActionPreference = 'Stop'
Set-Location C:/Users/96451/projects/mmd
if (-not $Attempt) { $Attempt = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ') }
$dir = "runs/research/mmd-r27-astra/logs/$Phase-$Attempt"
New-Item -ItemType Directory -Path $dir -Force | Out-Null
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:NUMEXPR_NUM_THREADS = '2'
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONUNBUFFERED = '1'
$py = 'C:/Users/96451/.conda/envs/fusion/python.exe'
if ($Phase -eq 'contracts') {
    & $py r27_astra_contracts.py 1> "$dir/stdout.log" 2> "$dir/stderr.log"
} elseif ($Phase -eq 'audit') {
    & $py r27_astra_audit.py 1> "$dir/stdout.log" 2> "$dir/stderr.log"
} elseif ($Phase -eq 'delivery') {
    & $py r27_astra_delivery.py 1> "$dir/stdout.log" 2> "$dir/stderr.log"
} elseif ($Phase -eq 'decision-audit') {
    & $py r27_astra_decision_audit.py 1> "$dir/stdout.log" 2> "$dir/stderr.log"
} else {
    & $py r27_astra_research.py $Phase 1> "$dir/stdout.log" 2> "$dir/stderr.log"
}
$code = $LASTEXITCODE
Set-Content "$dir/exit_code.txt" $code
Write-Output "Workload exit code: $code; logs: $dir/stdout.log, $dir/stderr.log"
exit $code
