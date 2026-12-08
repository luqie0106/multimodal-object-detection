#Requires -Version 7.0
param(
    [Parameter(Mandatory)][ValidateSet('Start','Run','Wait','Status')][string]$Mode,
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_-]{1,48}$')][string]$JobId,
    [ValidateSet('Production','Admit')][string]$Phase='Production',
    [string]$InputFile, [ValidatePattern('^[a-f0-9]{64}$')][string]$Sha256,
    [ValidateSet('XBest','XFinal')][string]$Source,
    [ValidateRange(1,360)][int]$Minutes=60,
    [switch]$AuthorizeProduction
)
$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; Set-Location $PSScriptRoot
$job=Join-Path $PSScriptRoot "runs/ops/r32-production/$JobId"; $task="MMD-R32-Production-$JobId"
$eventName="Global\MMD-R32-Production-$JobId"; $inputPath="$job/input.json"; $authPath="$job/authorization.json"
function Digest([string]$Path){ (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Write-Record($record,[string]$path){$record | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath "$path.tmp" -Encoding utf8; Move-Item -LiteralPath "$path.tmp" -Destination $path -Force}
if($Mode -eq 'Wait' -or $Mode -eq 'Status'){
    if(!(Test-Path $authPath)){throw 'Unknown R32 job'}
    if($Mode -eq 'Wait'){
        $clock=Get-Content $authPath -Raw | ConvertFrom-Json
        $remain=[Math]::Max(1,([datetimeoffset]::Parse($clock.wait_until)-[datetimeoffset]::UtcNow).TotalSeconds)
        $event=[Threading.EventWaitHandle]::new($false,[Threading.EventResetMode]::ManualReset,$eventName)
        try{if(!(Test-Path "$job/exit_code.txt") -and !$event.WaitOne([timespan]::FromSeconds($remain))){throw 'Wait deadline elapsed; inspect task state/logs'}}finally{$event.Dispose()}
    }
    if(Test-Path "$job/exit_code.txt"){$c=[int](Get-Content "$job/exit_code.txt" -Raw); Write-Output "Workload exit code: $c; logs: $job/*/stdout.log, stderr.log"; exit $c}
    Write-Output "Launch status: $((Get-ScheduledTask -TaskName $task).State); logs: $job/*/stdout.log, stderr.log"; exit 0
}
if($Mode -eq 'Start'){
    if(($Phase -eq 'Production' -and !$AuthorizeProduction) -or ($Phase -eq 'Admit' -and !$Source)){throw 'Production requires authorization; CPU admission requires --Source'}
    if(!$InputFile -or !$Sha256 -or (Digest $InputFile) -ne $Sha256){throw 'Input must match approved independent SHA256'}
    if((Test-Path $job) -or (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue)){throw 'Job already exists; use a fresh ID'}
    New-Item -ItemType Directory $job | Out-Null; Copy-Item -LiteralPath $InputFile -Destination $inputPath
    if((Digest $inputPath) -ne $Sha256){throw 'Snapshot changed'}
    $now=[datetimeoffset]::UtcNow
    Write-Record @{phase=$Phase;sha256=$Sha256;source=$Source;minutes=$Minutes;deadline=$now.AddMinutes($Minutes).ToUnixTimeSeconds();wait_until=$now.AddMinutes($Minutes+3).ToString('o');production=[bool]$AuthorizeProduction;launcher=(Digest $PSCommandPath)} $authPath
    $line='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -JobId "{1}"' -f $PSCommandPath,$JobId
    $act=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument $line -WorkingDirectory $PSScriptRoot
    $pr=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $set=New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::FromMinutes($Minutes+2)) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $task -Action $act -Principal $pr -Settings $set | Out-Null; Start-ScheduledTask -TaskName $task
    Write-Output "Launch status: started $task; logs: $job/*/stdout.log, stderr.log; exit: $job/exit_code.txt"; exit 0
}
$auth=Get-Content $authPath -Raw | ConvertFrom-Json
if((Digest $inputPath) -ne $auth.sha256 -or (Digest $PSCommandPath) -ne $auth.launcher -or
   !(($auth.phase -eq 'Production' -and $auth.production) -or $auth.phase -eq 'Admit')){throw 'Attempt identity/authorization differs'}
$code=80; $mutex=$null; $owned=$false; $awake=$false; $event=[Threading.EventWaitHandle]::new($false,[Threading.EventResetMode]::ManualReset,$eventName)
$fusion='C:/Users/96451/.conda/envs/fusion/python.exe'; $deim="$PSScriptRoot/.r11-envs/deim/Scripts/python.exe"
$env:PYTHONPATH=$PSScriptRoot; $env:PYTHONUTF8='1'; $env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'; $env:NUMEXPR_NUM_THREADS='2'; $env:NUMBA_NUM_THREADS='2'
function Stage([string]$id,[string]$py,[string[]]$argv){
    if([datetimeoffset]::UtcNow.ToUnixTimeSeconds() -ge $auth.deadline){return 124}
    $dir="$job/$id"; New-Item -ItemType Directory $dir | Out-Null
    $r=Invoke-R5AChildProcess -PythonPath $py -PythonArgs $argv -WorkingDirectory $PSScriptRoot -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -DeadlineUtc $auth.deadline -PollSeconds 2
    Write-Record $r "$dir/process.json"
    $c=if(!$r.CleanupOk){81}elseif($r.TimedOut){124}else{[int]$r.Code}; Set-Content "$dir/exit_code.txt" $c; return $c
}
function Assert-Idle {
    $other=@(Get-ScheduledTask | Where-Object {$_.TaskName -match '^MMD-' -and $_.TaskName -ne $task -and $_.State -in @('Running','Queued')})
    if($other.Count -or @(Get-CimInstance Win32_Process | Where-Object {$_.Name -match '^python(w)?\.exe$'}).Count -or @(Get-R18BlockingGpuProcesses).Count){throw 'Competing workload: no takeover'}
}
try{
    . "$PSScriptRoot/r5a_windows_process.ps1"; . "$PSScriptRoot/r18_windows_gpu.ps1"
    if(Test-Path "$job/run.started"){throw 'This attempt already ran'}; New-Item -ItemType File "$job/run.started" | Out-Null
    Add-Type -Name Power -Namespace MmdR32 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if(![MmdR32.Power]::SetThreadExecutionState([uint32]2147483649)){throw 'Power hold failed'}; $awake=$true
    $cache="$job/cache"; $receipts=@{}; $recipe=Get-Content $inputPath -Raw | ConvertFrom-Json
    if($auth.phase -eq 'Production'){
        $env:CUDA_VISIBLE_DEVICES='-1'; $code=Stage ready $fusion @('r32_production.py','ready','--freeze',$inputPath,'--sha256',$auth.sha256)
        if($code -ne 0){throw "Invalid recipe: $code"}; $keys=@($recipe.sources.psobject.Properties.Name)
        $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU'); try{$owned=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
        if(!$owned){throw 'GPU mutex busy'}; Assert-Idle; $env:CUDA_VISIBLE_DEVICES='0'
    }else{$keys=@($auth.source); $env:CUDA_VISIBLE_DEVICES='-1'}
    foreach($k in $keys){
        if($k -notin @('XBest','XFinal')){throw 'Source unavailable'}
        $argv=if($auth.phase -eq 'Admit'){@('r32_production_export.py','admit','--source',$k,'--profile',$inputPath,'--sha256',$auth.sha256,'--out',"$job/admission.json")}else{@('r32_production_export.py','collect','--source',$k,'--cache',$cache,'--freeze',$inputPath,'--sha256',$auth.sha256,'--authorize-production')}
        $code=Stage "$k-1" $deim $argv
        # Only a typed PyTorch CUDA OOM with verified child-tree cleanup gets one same-recipe retry.
        if($auth.phase -eq 'Production' -and $code -eq 86){Assert-Idle; $code=Stage "$k-2" $deim $argv}
        if($code -ne 0){throw "$k failed: $code"}
        if($auth.phase -eq 'Production'){$receipts[$k]=Digest "$cache/$k/report.json"}
    }
    if($auth.phase -eq 'Production'){
        $mutex.ReleaseMutex(); $owned=$false; $env:CUDA_VISIBLE_DEVICES='-1'
        Write-Record $receipts "$job/receipts.json"
        $code=Stage finish $fusion @('r32_production.py','finish','--freeze',$inputPath,'--sha256',$auth.sha256,'--cache',$cache,'--receipts',"$job/receipts.json",'--out',"$job/delivery",'--authorize-production')
        if($code -ne 0){throw "CPU replay/packing failed: $code"}
    }
    $code=0
}catch{if($code -eq 0){$code=80}; $_ | Out-String | Set-Content "$job/failure.txt"}finally{
    if($owned){$mutex.ReleaseMutex()}; if($mutex){$mutex.Dispose()}; if($awake){[void][MmdR32.Power]::SetThreadExecutionState([uint32]2147483648)}
    Write-Record @{exit_code=$code;finished_utc=[datetime]::UtcNow.ToString('o')} "$job/final.json"; Set-Content "$job/exit_code.txt" $code; [void]$event.Set(); $event.Dispose()
}
exit $code
