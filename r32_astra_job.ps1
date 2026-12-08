param([Parameter(Mandatory)][ValidateSet('c','x','deploy')][string]$Phase,
      [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9]+$')][string]$Attempt,
      [ValidatePattern('^[a-zA-Z0-9-]+$')][string]$Selection,
      [switch]$Worker)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$tag="$Phase-$Attempt"; $path="runs/research/mmd-r32-astra/study/$tag/logs"
if (-not $Worker) {
    if (Test-Path "runs/research/mmd-r32-astra/study/$tag") {throw "Existing attempt: $tag"}
    $name="MMD-R32-Astra-Study-$tag"
    $cmd="-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Phase $Phase -Attempt $Attempt -Worker"
    if($Selection){$cmd+=" -Selection $Selection"}
    $act=New-ScheduledTaskAction -Execute (Get-Command pwsh).Source -Argument $cmd -WorkingDirectory $PSScriptRoot
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $opt=New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 3) -MultipleInstances IgnoreNew
    Register-ScheduledTask -TaskName $name -Action $act -Principal $principal -Settings $opt | Out-Null
    Start-ScheduledTask -TaskName $name
    Write-Output "Started $name; logs=$path/{stdout.log,stderr.log,exit_code.txt}"; exit 0
}
New-Item -ItemType Directory -Path $path | Out-Null
$code=1
try {
    $env:CUDA_VISIBLE_DEVICES='-1'; $env:PYTHONUNBUFFERED='1'; $env:PYTHONUTF8='1'; $env:PYTHONDONTWRITEBYTECODE='1'
    foreach($n in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')) {[Environment]::SetEnvironmentVariable($n,'2','Process')}
    (Get-Process -Id $PID).PriorityClass='BelowNormal'
    if($Phase -eq 'x') {
        $root='runs/ops/r28-jobs/mmd-r28-x-1024-cpu3/managed'
        $deadline=(Get-Date).AddHours(2)
        do {
            $ready=(Test-Path "$root/complete.json") -and (Test-Path "$root/best-score-output/report.json") -and (Test-Path "$root/final-score-output/report.json")
            if(-not $ready){if((Get-Date) -ge $deadline){throw 'R28 dependency timeout; no research scoring started'}; Start-Sleep -Seconds 300}
        } until($ready)
    }
    $argsList=@('-B','r32_astra.py',$Phase,$Attempt); if($Selection){$argsList+=$Selection}
    $p=Start-Process C:/Users/96451/.conda/envs/fusion/python.exe -ArgumentList $argsList -NoNewWindow -PassThru -RedirectStandardOutput "$path/stdout.log" -RedirectStandardError "$path/stderr.log"
    $null=$p.Handle; $p.PriorityClass='BelowNormal'; $p.WaitForExit(); $p.Refresh(); $code=$p.ExitCode; if($null -eq $code){throw 'Missing process exit code'}
} catch {$_ | Out-File "$path/launcher-error.log"; $code=1} finally {Set-Content "$path/exit_code.txt" $code}
exit $code
