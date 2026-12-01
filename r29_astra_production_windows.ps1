# Frozen V12/V13 shared production. Check is CPU metadata-only; Start requires new GPU authorization.
#Requires -Version 7.0
param(
    [Parameter(Mandatory)][ValidateSet('Check','Start','Run','Wait','Status')][string]$Mode,
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$JobId='v12-v13-01',
    [switch]$AuthorizeGPU,
    [switch]$Resume,
    [string]$Attempt
)
$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
Set-Location $PSScriptRoot
$root=Join-Path $PSScriptRoot 'runs/val/mmd-r29-production'
$job=Join-Path $root $JobId
$taskName="MMD-R29-V12-V13-$JobId"
$eventName="Global\MMD-R29-Production-$JobId"
$fusion='C:/Users/96451/.conda/envs/fusion/python.exe'
$deim=Join-Path $PSScriptRoot '.r11-envs/deim/Scripts/python.exe'
$env:PYTHONPATH=$PSScriptRoot;$env:PYTHONUTF8='1';$env:PYTHONUNBUFFERED='1'
$env:OMP_NUM_THREADS='2';$env:MKL_NUM_THREADS='2';$env:OPENBLAS_NUM_THREADS='2';$env:NUMEXPR_NUM_THREADS='2'
function Invoke-Stage([string]$Python,[string[]]$Arguments,[string]$Directory) {
    New-Item -ItemType Directory -Path $Directory -Force | Out-Null
    $p=Start-Process -FilePath $Python -ArgumentList $Arguments -WorkingDirectory $PSScriptRoot -NoNewWindow -PassThru -RedirectStandardOutput "$Directory/stdout.log" -RedirectStandardError "$Directory/stderr.log"
    $null=$p.Handle;$p.PriorityClass=[Diagnostics.ProcessPriorityClass]::BelowNormal
    $p.WaitForExit();$p.Refresh();$result=$p.ExitCode
    if($null -eq $result){throw 'Unable to retrieve child exit code'}
    Set-Content "$Directory/exit_code.txt" $result
    return [int]$result
}
function Assert-Window {
    $r28=@(Get-ScheduledTask | Where-Object {$_.TaskName -match 'MMD.*R28' -and $_.State -in @('Running','Queued')})
    if($r28.Count){throw 'R28 task is active; no takeover or automatic waiting'}
    $py=@(Get-CimInstance Win32_Process | Where-Object {$_.Name -match '^python(w)?\.exe$'})
    if($py.Count){throw 'Existing Python workload active; no takeover'}
    . "$PSScriptRoot/r18_windows_gpu.ps1"
    if(@(Get-R18BlockingGpuProcesses).Count){throw 'GPU workload active; no takeover'}
}
if($Mode -eq 'Check') {
    $env:CUDA_VISIBLE_DEVICES='-1'
    $log=Join-Path $PSScriptRoot ('runs/research/mmd-r29-astra/production-preparation/logs/check-'+[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'))
    $code=Invoke-Stage $fusion @('r29_astra_production.py','check') $log
    Write-Output "Workload exit code: $code; logs: $log/stdout.log, $log/stderr.log"
    exit $code
}
if($Mode -eq 'Status') {
    $t=Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    $state=if($t){[string]$t.State}else{'NotRegistered'}
    Write-Output "Launch status: $state; logs: $job/attempt-*/collect|finish/stdout.log, stderr.log"
    if(Test-Path "$job/exit_code.txt"){Write-Output "Workload exit code: $((Get-Content "$job/exit_code.txt" -Raw).Trim())"}
    exit 0
}
if($Mode -eq 'Wait') {
    if(!(Test-Path $job)){throw 'Unknown job'}
    $event=[Threading.EventWaitHandle]::new($false,[Threading.EventResetMode]::ManualReset,$eventName)
    try{
        if(!(Test-Path "$job/exit_code.txt")){[void]$event.WaitOne()}
        $code=[int](Get-Content "$job/exit_code.txt" -Raw).Trim()
        Write-Output "Workload exit code: $code; logs: $job/attempt-*/collect|finish/stdout.log, stderr.log"
    }finally{$event.Dispose()}
    exit $code
}
if($Mode -eq 'Start') {
    if(!$AuthorizeGPU){throw 'Requires explicit user GPU production authorization'}
    Assert-Window
    $t=Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if($t -and $t.State -in @('Running','Queued')){throw 'Production already active'}
    if((Test-Path $job) -and !$Resume){throw 'Existing job: use Resume to preserve/validate cached views'}
    New-Item -ItemType Directory $job -Force | Out-Null
    $Attempt='attempt-'+[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
    $logs=Join-Path $job $Attempt;New-Item -ItemType Directory $logs | Out-Null
    if(Test-Path "$job/exit_code.txt"){Move-Item "$job/exit_code.txt" "$logs/previous_exit_code.txt"}
    $event=[Threading.EventWaitHandle]::new($false,[Threading.EventResetMode]::ManualReset,$eventName)
    [void]$event.Reset();$event.Dispose()
    @{user_gpu_authorized=$true;versions=@('V12','V13');experimental=$true;scientific_admission=$false;created_utc=[DateTime]::UtcNow.ToString('o')}|ConvertTo-Json|Set-Content "$logs/authorization.json"
    $line='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -JobId "{1}" -Attempt "{2}" -AuthorizeGPU' -f $PSCommandPath,$JobId,$Attempt
    $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument $line -WorkingDirectory $PSScriptRoot
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $taskName
    Write-Output "Launch status: Launched $taskName; logs: $logs/collect/stdout.log, $logs/collect/stderr.log, $logs/finish/stdout.log, $logs/finish/stderr.log; exit: $job/exit_code.txt"
    exit 0
}
if(!$AuthorizeGPU -or !$Attempt -or !(Test-Path "$job/$Attempt/authorization.json")){throw 'Run requires authorized Start-created attempt'}
$logs=Join-Path $job $Attempt;$code=80;$mutex=$null;$owned=$false;$awake=$false
$event=[Threading.EventWaitHandle]::new($false,[Threading.EventResetMode]::ManualReset,$eventName)
try{
    New-Item -ItemType Directory "$logs/source" | Out-Null
    Copy-Item r29_astra_production.py,r29_astra_production_windows.ps1,mmd_r29_v12.json,mmd_r29_v13.json,mmd_r29_production_assets.json "$logs/source/"
    Add-Type -Name Power -Namespace MmdR29Production -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if([MmdR29Production.Power]::SetThreadExecutionState([uint32]2147483649) -eq 0){throw 'Unable to prevent idle sleep'}
    $awake=$true
    @{system_required=$true;display_required=$false;permanent_settings_changed=$false;started_utc=[DateTime]::UtcNow.ToString('o')}|ConvertTo-Json|Set-Content "$logs/power.json"
    if(!(Test-Path "$job/shared/index.json")){
        $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
        try{$owned=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
        if(!$owned){throw 'GPU mutex busy; no waiting or takeover'}
        Assert-Window
    }
    $env:CUDA_VISIBLE_DEVICES=if($owned){'0'}else{'-1'}
    $code=Invoke-Stage $deim @('r29_astra_production.py','collect','--job',$job,'--authorize-production') "$logs/collect"
    if($code -ne 0){throw "Shared export failed: $code"}
    if($owned){$mutex.ReleaseMutex();$owned=$false}
    @{released_utc=[DateTime]::UtcNow.ToString('o');cuda_process_exited=$true}|ConvertTo-Json|Set-Content "$logs/gpu_released.json"
    $env:CUDA_VISIBLE_DEVICES='-1'
    $code=Invoke-Stage $fusion @('r29_astra_production.py','finish','--job',$job,'--authorize-production') "$logs/finish"
    if($code -ne 0){throw "CPU fusion/package failed: $code"}
}catch{
    $_|Out-String|Set-Content "$logs/failure.txt"
    if($code -eq 0){$code=80}
}finally{
    if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()}
    if($awake){[void][MmdR29Production.Power]::SetThreadExecutionState([uint32]2147483648)}
    @{exit_code=$code;finished_utc=[DateTime]::UtcNow.ToString('o');power_request_released=$awake}|ConvertTo-Json|Set-Content "$logs/final.json"
    Set-Content "$job/exit_code.txt" $code
    [void]$event.Set();$event.Dispose()
}
exit $code
