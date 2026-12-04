param([Parameter(Mandatory)][ValidateSet('inventory','small','checkpoint','score','analysis','sources','receipt')][string]$Stage,
      [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9-]+$')][string]$Attempt, [switch]$Worker)
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$base=Join-Path $root "runs/research/mmd-r43/$Attempt"
$logs=Join-Path $base 'logs'
$task="MMD-R43-$Attempt"
if (!$Worker) {
    if (Test-Path $base) { throw "Existing attempt: $base" }
    New-Item -ItemType Directory -Path $logs | Out-Null
    @{utc=[datetime]::UtcNow.ToString('o');attempt=$Attempt;stage=$Stage;priority='BelowNormal';
      sources=@(Get-ChildItem $PSScriptRoot -File | ForEach-Object {@{name=$_.Name;sha256=(Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower()}})} | ConvertTo-Json -Depth 6 | Set-Content "$base/launch.json"
    $action=New-ScheduledTaskAction -Execute (Get-Command pwsh).Source -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Attempt $Attempt -Stage $Stage -Worker" -WorkingDirectory $root
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 8) -MultipleInstances IgnoreNew
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings | Out-Null
    Start-ScheduledTask -TaskName $task
    "Launch status: started $task; stdout/stderr=$logs; exit=$logs/exit_code.txt"
    exit 0
}
$code=1
function Run-Stage($Name, $Arguments) {
    $p=Start-Process C:/Users/96451/.conda/envs/fusion/python.exe -ArgumentList $Arguments -NoNewWindow -PassThru -RedirectStandardOutput "$logs/$Name.stdout.log" -RedirectStandardError "$logs/$Name.stderr.log"
    $null=$p.Handle; $p.PriorityClass='BelowNormal'; $p.WaitForExit(); $p.Refresh()
    if($null -eq $p.ExitCode){throw 'Missing workload exit code'}
    Set-Content "$logs/$Name.exit_code.txt" $p.ExitCode
    if($p.ExitCode -ne 0){throw "$Name exit=$($p.ExitCode)"}
}
try {
    (Get-Process -Id $PID).PriorityClass='BelowNormal'
    $env:CUDA_VISIBLE_DEVICES='-1'; $env:PYTHONUNBUFFERED='1'; $env:PYTHONUTF8='1'; $env:PYTHONDONTWRITEBYTECODE='1'
    foreach($n in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')) { [Environment]::SetEnvironmentVariable($n,'1','Process') }
    if($Stage -in @('inventory','small','checkpoint')) {Run-Stage $Stage @('-B','research/r43/receive.py',$Stage)}
    if($Stage -eq 'checkpoint') {Run-Stage 'checkpoint-audit' @('-B','research/r43/receive.py','checkpoint-audit')}
    if($Stage -in @('small','score')) {
        Run-Stage 'admit' @('-B','research/r43/receive.py','admit')
        Run-Stage 'score' @('-B','r38_r39_evaluate.py','--candidates','runs/incoming/r43-c4/endpoint','--output',"$base/evaluation",'--asset-root','.')
    }
    if($Stage -eq 'analysis') {Run-Stage 'analysis' @('-B','research/r43/analyze.py','--output',"$base/evidence")}
    if($Stage -eq 'sources') {Run-Stage 'sources' @('-B','research/r43/source_audit.py')}
    if($Stage -eq 'receipt') {Run-Stage 'receipt' @('-B','research/r43/receipt.py','--output',"$base/evidence")}
    $code=0
} catch { $_ | Out-File "$logs/launcher-error.log"; $code=1 }
finally { Set-Content "$logs/exit_code.txt" $code }
exit $code
