param(
    [ValidateSet('prepare','contracts','preflight','smoke','infer','evaluate','verify_scoring','fixture_check','audit','delivery')][string]$Phase = 'prepare',
    [string]$Attempt = '',
    [switch]$AuthorizeGpu
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not $Attempt) { $Attempt = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ') }
if ($Attempt -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid attempt name' }
$dir = Join-Path $PSScriptRoot "runs/research/mmd-r29-astra/logs/$Phase-$Attempt"
New-Item -ItemType Directory -Path $dir -ErrorAction Stop | Out-Null
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:NUMEXPR_NUM_THREADS = '2'
$env:PYTHONPATH = $PSScriptRoot
$env:PYTHONUNBUFFERED = '1'
$code = 1
$mutex = $null
$owned = $false
try {
    if ($Phase -in @('smoke','infer')) {
        if (-not $AuthorizeGpu) { throw 'Explicit user GPU authorization required; serialize after R28' }
        $mutex = [Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
        try { $owned = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $owned = $true }
        if (-not $owned) { throw 'Another MMD workload holds the shared GPU mutex' }
        # Read-only scheduler/process check; never wait, kill, or change another job.
        $other = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python(w)?\.exe$' })
        if ($other.Count -gt 0) { throw 'Python workload already active; serialize after R28 completion' }
        $active = @(Get-ScheduledTask | Where-Object { $_.State -eq 'Running' -and $_.TaskName -match 'MMD.*R28' })
        if ($active.Count -gt 0) { throw 'R28 task running' }
        $env:CUDA_VISIBLE_DEVICES = '0'
        $py = Join-Path $PSScriptRoot '.r11-envs/deim/Scripts/python.exe'
        $argsList = @('r29_astra_infer.py',$Phase,'--authorize-gpu')
    } elseif ($Phase -eq 'preflight') {
        $env:CUDA_VISIBLE_DEVICES = '-1'
        $py = Join-Path $PSScriptRoot '.r11-envs/deim/Scripts/python.exe'
        $argsList = @('r29_astra_infer.py','preflight')
    } elseif ($Phase -eq 'contracts') {
        $env:CUDA_VISIBLE_DEVICES = '-1'
        $py = 'C:/Users/96451/.conda/envs/fusion/python.exe'
        $argsList = @('r29_astra_contracts.py')
    } elseif ($Phase -eq 'audit') {
        $env:CUDA_VISIBLE_DEVICES = '-1'
        $py = 'C:/Users/96451/.conda/envs/fusion/python.exe'
        $argsList = @('r29_astra_audit.py')
    } elseif ($Phase -eq 'delivery') {
        $env:CUDA_VISIBLE_DEVICES = '-1'
        $py = 'C:/Users/96451/.conda/envs/fusion/python.exe'
        $argsList = @('r29_astra_delivery.py')
    } else {
        $env:CUDA_VISIBLE_DEVICES = '-1'
        $py = 'C:/Users/96451/.conda/envs/fusion/python.exe'
        $argsList = @('r29_astra_cpu.py',$Phase)
    }
    $proc = Start-Process -FilePath $py -ArgumentList $argsList -WorkingDirectory $PSScriptRoot -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$dir/stdout.log" -RedirectStandardError "$dir/stderr.log"
    $code = $proc.ExitCode
} catch {
    $_ | Out-File "$dir/launcher-error.log"
    $code = 1
} finally {
    if ($owned) { $mutex.ReleaseMutex() }
    if ($mutex) { $mutex.Dispose() }
    Set-Content "$dir/exit_code.txt" $code
}
Write-Output "Workload exit code: $code; logs: $dir/stdout.log, $dir/stderr.log"
exit $code
