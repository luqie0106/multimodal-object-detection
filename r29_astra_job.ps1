# R29 authorized detached H600 -> CPU evaluation, following the existing R26 task pattern.
#Requires -Version 7.0
param(
    [Parameter(Mandatory)][ValidateSet('Start','Run','Wait')][string]$Mode,
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Attempt,
    [switch]$AuthorizeGpu,
    [switch]$ScoreOnly
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-Location -LiteralPath $PSScriptRoot
$root = Join-Path $PSScriptRoot 'runs/research/mmd-r29-astra'
$job = Join-Path $root "jobs/$Attempt"
$taskName = "MMD-R29-AsTra-$Attempt"
$eventName = "Global\MMD-R29-AsTra-Complete-$Attempt"
if ($Mode -eq 'Wait') {
    $event = [Threading.EventWaitHandle]::new($false,[Threading.EventResetMode]::ManualReset,$eventName)
    try {
        if (-not (Test-Path "$job/exit_code.txt")) { [void]$event.WaitOne() }
        $code = [int](Get-Content "$job/exit_code.txt" -Raw).Trim()
        Write-Output "Workload exit code: $code; logs: $job/infer.stdout.log, $job/infer.stderr.log, $job/evaluate.stdout.log, $job/evaluate.stderr.log"
    } finally { $event.Dispose() }
    exit $code
}
if ($Mode -eq 'Start') {
    if (-not $ScoreOnly -and -not $AuthorizeGpu) { throw 'User GPU authorization required' }
    if (Test-Path $job) { throw 'Preserve earlier job; choose a new attempt' }
    New-Item -ItemType Directory -Path $job | Out-Null
    $argsList = @('-NoProfile','-NonInteractive','-WindowStyle','Hidden','-ExecutionPolicy','Bypass','-File',$PSCommandPath,'-Mode','Run','-Attempt',$Attempt)
    if ($AuthorizeGpu) { $argsList += '-AuthorizeGpu' }
    if ($ScoreOnly) { $argsList += '-ScoreOnly' }
    $line = ($argsList | ForEach-Object { '"' + $_ + '"' }) -join ' '
    $action = New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument $line -WorkingDirectory $PSScriptRoot
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings | Out-Null
    Start-ScheduledTask -TaskName $taskName
    Write-Output "Launch status: Launched $taskName; logs: $job/infer.stdout.log, $job/infer.stderr.log, $job/evaluate.stdout.log, $job/evaluate.stderr.log; exit: $job/exit_code.txt"
    exit 0
}
if (-not (Test-Path $job)) { throw 'Run requires Start-created job directory' }
$event = [Threading.EventWaitHandle]::new($false,[Threading.EventResetMode]::ManualReset,$eventName)
$mutex = $null; $owned = $false; $awake = $false; $code = 80
try {
    Add-Type -Name Power -Namespace MmdR29 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if ([MmdR29.Power]::SetThreadExecutionState([uint32]2147483649) -eq 0) { throw 'Unable to prevent system idle sleep' }
    $awake = $true
    @{system_required=$true;display_required=$false;permanent_power_settings_changed=$false;pid=$PID;started_utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json | Set-Content "$job/power.json"
    $env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'; $env:NUMEXPR_NUM_THREADS='2'
    $env:PYTHONPATH=$PSScriptRoot; $env:PYTHONUNBUFFERED='1'; $env:PYTHONUTF8='1'
    $files = @(Get-ChildItem r29_astra_* -File)
    $source = @{}
    New-Item -ItemType Directory "$job/source" | Out-Null
    foreach ($f in $files) { $source[$f.Name]=(Get-FileHash $f.FullName -Algorithm SHA256).Hash.ToLower(); Copy-Item $f.FullName "$job/source/" }
    $source | ConvertTo-Json | Set-Content "$job/source.json"
    if (-not $ScoreOnly) {
        if (-not $AuthorizeGpu) { throw 'User GPU authorization required' }
        $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
        try { $owned=$mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $owned=$true }
        if (-not $owned) { throw 'Another MMD workload holds the GPU mutex' }
        $python=@(Get-CimInstance Win32_Process | Where-Object {$_.Name -match '^python(w)?\.exe$'})
        $r28=@(Get-ScheduledTask | Where-Object {$_.TaskName -match 'MMD.*R28' -and $_.State -in @('Running','Queued')})
        $compute=@(& nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader)
        if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi process check failed' }
        $allowed=@('SearchHost.exe','StartMenuExperienceHost.exe','NVIDIA Overlay.exe','ApplicationFrameHost.exe','RtkUWP.exe','explorer.exe','dwm.exe','TextInputHost.exe','Taskmgr.exe','WindowsTerminal.exe','ShellHost.exe')
        $unknown=@($compute | Where-Object { $part=$_ -split ', '; $part.Count -ge 2 -and [IO.Path]::GetFileName($part[1]) -notin $allowed })
        @{python=$python;r28=$r28;compute=$compute;unknown_compute=$unknown;utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json -Depth 5 | Set-Content "$job/admission.json"
        if ($python.Count -or $r28.Count -or $unknown.Count) { throw 'GPU workload already active; no preemption' }
        $smoke=Get-Content "$root/smoke/index.json" -Raw | ConvertFrom-Json
        $budget=Get-Content "$root/gpu_budget.json" -Raw | ConvertFrom-Json
        $used=($budget.attempts | Measure-Object seconds -Sum).Sum
        $projected=($smoke.seconds / $smoke.images) * 600 * 1.25
        @{used_seconds=$used;remaining_seconds=(3600-$used);projected_formal_seconds=$projected;smoke_images=$smoke.images;peak_reserved_bytes=$smoke.peak_reserved_bytes} | ConvertTo-Json | Set-Content "$job/smoke_admission.json"
        if (-not $smoke.passed -or $smoke.images -ne 8 -or $smoke.peak_reserved_bytes -gt 4GB -or $projected -gt (3600-$used)) { throw 'Smoke/resource/remaining-budget admission failed' }
        $env:CUDA_VISIBLE_DEVICES='0'
        $p=Start-Process -FilePath '.r11-envs/deim/Scripts/python.exe' -ArgumentList @('r29_astra_infer.py','infer','--authorize-gpu') -WorkingDirectory $PSScriptRoot -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$job/infer.stdout.log" -RedirectStandardError "$job/infer.stderr.log"
        Set-Content "$job/infer.exit_code.txt" $p.ExitCode
        if ($p.ExitCode -ne 0) { $code=$p.ExitCode; throw 'Inference failed; see separate workload logs' }
        $mutex.ReleaseMutex(); $owned=$false
        @{released_utc=[DateTime]::UtcNow.ToString('o');cuda_process_exited=$true} | ConvertTo-Json | Set-Content "$job/gpu_released.json"
    }
    $env:CUDA_VISIBLE_DEVICES='-1'
    $p=Start-Process -FilePath 'C:/Users/96451/.conda/envs/fusion/python.exe' -ArgumentList @('r29_astra_cpu.py','evaluate') -WorkingDirectory $PSScriptRoot -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$job/evaluate.stdout.log" -RedirectStandardError "$job/evaluate.stderr.log"
    $code=$p.ExitCode
    Set-Content "$job/evaluate.exit_code.txt" $code
} catch {
    $_ | Out-String | Set-Content "$job/launcher_failure.txt"
} finally {
    if ($owned) { $mutex.ReleaseMutex() }
    if ($mutex) { $mutex.Dispose() }
    if ($awake) { [void][MmdR29.Power]::SetThreadExecutionState([uint32]2147483648) }
    @{finished_utc=[DateTime]::UtcNow.ToString('o');power_request_released=$awake;exit_code=$code} | ConvertTo-Json | Set-Content "$job/final.json"
    Set-Content "$job/exit_code.txt" $code
    [void]$event.Set(); $event.Dispose()
}
exit $code
