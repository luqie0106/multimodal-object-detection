param([Parameter(Mandatory)][ValidateSet('summarize','budget')][string]$Stage,
      [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9-]+$')][string]$Attempt, [switch]$Worker)
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$base=Join-Path $root "runs/research/mmd-r42/$Attempt"
$logs=Join-Path $base 'logs'
$task="MMD-R42-$Attempt"
if (!$Worker) {
    if (Test-Path $base) { throw "Existing attempt: $base" }
    New-Item -ItemType Directory -Path $logs | Out-Null
    @{utc=[datetime]::UtcNow.ToString('o');attempt=$Attempt;stage=$Stage;priority='BelowNormal';workers=4;numeric_threads=1;
      memory=Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory;
      existing_python=@(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" | Select-Object ProcessId,CommandLine);
      protocol_sha256=(Get-FileHash research/r42/budget_protocol.json -Algorithm SHA256).Hash.ToLower()} | ConvertTo-Json -Depth 6 | Set-Content "$base/launch.json"
    $action=New-ScheduledTaskAction -Execute (Get-Command pwsh).Source -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Attempt $Attempt -Stage $Stage -Worker" -WorkingDirectory $root
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 1) -MultipleInstances IgnoreNew
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings | Out-Null
    Start-ScheduledTask -TaskName $task
    "Launch status: started $task; stdout=$logs/stdout.log; stderr=$logs/stderr.log; exit=$logs/exit_code.txt"
    exit 0
}
$code=1
try {
    (Get-Process -Id $PID).PriorityClass='BelowNormal'
    $env:CUDA_VISIBLE_DEVICES='-1'; $env:PYTHONUNBUFFERED='1'; $env:PYTHONUTF8='1'; $env:PYTHONDONTWRITEBYTECODE='1'
    foreach($n in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')) { [Environment]::SetEnvironmentVariable($n,'1','Process') }
    $argsList=@('-B',"research/r42/$Stage.py",'--output',"$base/evidence")
    if($Stage -eq 'summarize'){$argsList+=@('--source','runs/research/mmd-r42/audit-01/evidence')}
    $p=Start-Process C:/Users/96451/.conda/envs/fusion/python.exe -ArgumentList $argsList -NoNewWindow -PassThru -RedirectStandardOutput "$logs/stdout.log" -RedirectStandardError "$logs/stderr.log"
    $null=$p.Handle; $p.PriorityClass='BelowNormal'; $p.WaitForExit(); $p.Refresh(); $code=$p.ExitCode
    if($null -eq $code){throw 'Missing workload exit code'}
} catch { $_ | Out-File "$logs/launcher-error.log"; $code=1 }
finally { Set-Content "$logs/exit_code.txt" $code }
exit $code
