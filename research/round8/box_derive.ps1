param([ValidatePattern('^[a-zA-Z0-9-]+$')][string]$Attempt='fixed-01',[switch]$Worker)
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$base="runs/research/mmd-round8-box-derive/$Attempt"
$logs="$base/logs"
if (-not $Worker) {
    if (Test-Path $base) { throw "Existing attempt $base" }
    $name="MMD-Round8-Box-Derive-$Attempt"
    $cmd="-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Attempt $Attempt -Worker"
    $action=New-ScheduledTaskAction -Execute (Get-Command pwsh).Source -Argument $cmd -WorkingDirectory $root
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 90) -MultipleInstances IgnoreNew
    Register-ScheduledTask -TaskName $name -Action $action -Principal $principal -Settings $settings | Out-Null
    Start-ScheduledTask -TaskName $name
    Write-Output "Started $name; stdout=$logs/stdout.log; stderr=$logs/stderr.log; exit=$logs/exit_code.txt"
    exit 0
}
New-Item -ItemType Directory -Path $logs | Out-Null
$code=1
try {
    (Get-Process -Id $PID).PriorityClass='BelowNormal'
    $env:CUDA_VISIBLE_DEVICES='-1';$env:PYTHONUNBUFFERED='1';$env:PYTHONUTF8='1';$env:PYTHONDONTWRITEBYTECODE='1'
    foreach($n in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')) {[Environment]::SetEnvironmentVariable($n,'1','Process')}
    $p=Start-Process C:/Users/96451/.conda/envs/fusion/python.exe -ArgumentList @('-B','research/round8/box_derive.py','--source','runs/research/mmd-round8-box/lineage-02/evidence') -NoNewWindow -PassThru -RedirectStandardOutput "$logs/stdout.log" -RedirectStandardError "$logs/stderr.log"
    $null=$p.Handle;$p.PriorityClass='BelowNormal';$p.WaitForExit();$p.Refresh();$code=$p.ExitCode
    if($null -eq $code){throw 'Missing exit code'}
} catch { $_ | Out-File "$logs/launcher-error.log"; $code=1 }
finally { Set-Content "$logs/exit_code.txt" $code }
exit $code
