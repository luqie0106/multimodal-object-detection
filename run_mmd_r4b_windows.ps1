param(
    [Parameter(Mandatory)]
    [ValidateSet('Preflight', 'Launch', 'Run', 'Status', 'Score', 'ScoreRun', 'ScoreStatus')]
    [string] $Mode,
    [ValidateSet('holdout', 'test')] [string] $Scope = 'holdout',
    [ValidatePattern('^scored(?:-[a-zA-Z0-9][a-zA-Z0-9-]*)?$')] [string] $ScoreId = 'scored',
    [switch] $FusionFollowup,
    [switch] $FinalFollowup,
    [ValidateSet('baseline', 'best', 'lowcost')] [string] $TestRecipe
)

$ErrorActionPreference = 'Stop'
$repo = $PSScriptRoot
$entrypoint = $PSCommandPath
Set-Location -LiteralPath $repo
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$scopeName = $Scope.ToLowerInvariant()
$isScore = $Mode -like 'Score*'
if (($FusionFollowup -or $FinalFollowup) -and !$isScore) { throw 'Follow-up switches require a Score mode' }
if ($FusionFollowup -and $FinalFollowup) { throw 'Select one follow-up scoring mode' }
if ($TestRecipe -and $scopeName -ne 'test') { throw 'TestRecipe requires the test scope' }
$holdoutTask = 'MMD-R4B-P0'
$scoreTask = 'MMD-R4B-P0-CPU'
if ($isScore) {
    if ($scopeName -ne 'holdout') { throw 'CPU evaluation is only available for the holdout' }
    $task = $scoreTask
    $logs = "runs/val/mmd-r4b-p0-cpu-logs/$ScoreId"
    $scoreOutput = "runs/val/mmd-r4b-p0/$ScoreId"
} elseif ($scopeName -eq 'holdout') {
    $task = $holdoutTask
    $logs = 'runs/val/mmd-r4b-p0-logs'
    $channels = @('r0_1280', 'r1_1024', 'r1_1280_flip', 'r1_1408', 'r1_1536',
                  'r1_tiles_2x2', 'r1_tiles_3x3')
} elseif ($TestRecipe) {
    $config = Get-Content -LiteralPath 'mmd_r4b_frozen.json' -Raw | ConvertFrom-Json -AsHashtable
    $recipe = $config['versions'][$TestRecipe]
    $version = $recipe['version']
    if ($version -notmatch '^mmd-[a-z0-9-]+$') { throw 'Invalid version in frozen configuration' }
    $task = "MMD-Test1000-$version"
    $logs = "runs/val/mmd-test1000-$version-logs"
    $channels = @($recipe['members'] | ForEach-Object { $_['channel'] })
} else {
    $task = 'MMD-Test1000-Baseline'
    $logs = 'runs/val/mmd-test1000-baseline-logs'
    $channels = @('a1024', 'b2long_1024', 'a1152', 'b1152', 'b1024_flip', 'a1024_flip',
                  'r0_1024', 'r1_1280')
}
$stopFile = "$logs/stop.request"
$jobLog = "$logs/job.log"
$exitFile = "$logs/exit_code.txt"

function Assert-TaskInactive([string] $TaskName) {
    if ((Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue).State -eq 'Running') {
        throw "Scheduled task is already running: $TaskName"
    }
}

function Assert-GpuIdle {
    $activeTasks = @(Get-ScheduledTask | Where-Object {
        $_.State -eq 'Running' -and $_.TaskName -ne $task -and
        ($_.TaskName -ne $scoreTask -or $scopeName -eq 'holdout') -and
        (($_.TaskName -like 'MMD-*' -and $_.TaskName -notlike '*-Diagnose') -or $_.TaskName -like 'R3-*')
    })
    $compute = @(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0) { throw 'Unable to query GPU compute processes' }
    # WDDM may list desktop processes in the query. The project GPU workloads run in Python.
    $gpuPids = @($compute | Where-Object { $_ -match '^\s*\d+\s*$' } | ForEach-Object { [int]$_ })
    $busy = @(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object { $_.Id -in $gpuPids })
    if ($activeTasks.Count -or $busy.Count) {
        throw "GPU occupied. MMD tasks: $($activeTasks.TaskName -join ', '). GPU Python PIDs: $($busy.Id -join ', ')"
    }
}

function Invoke-FusionStage([string] $Stage, [string[]] $PythonArgs) {
    $stageLogs = "$logs/$Stage"
    New-Item -Path $stageLogs -ItemType Directory -Force | Out-Null
    $cli = $PythonArgs -join ' '
    $command = '/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u {1}"' -f $conda, $cli
    $code = 1
    Add-Content -LiteralPath $jobLog -Value "[$([DateTime]::UtcNow.ToString('o'))] start $Stage"
    try {
        $process = Start-Process -FilePath $env:ComSpec -ArgumentList $command -WorkingDirectory $repo `
            -NoNewWindow -RedirectStandardOutput "$stageLogs/stdout.log" `
            -RedirectStandardError "$stageLogs/stderr.log" -Wait -PassThru
        $process.Refresh()
        $code = $process.ExitCode
    } finally {
        Set-Content -LiteralPath "$stageLogs/exit_code.txt" -Value $code -Encoding Ascii
        Add-Content -LiteralPath $jobLog -Value "[$([DateTime]::UtcNow.ToString('o'))] exit $code $Stage"
    }
    return $code
}

function Start-MmdTask([string] $JobMode) {
    $engine = (Get-Process -Id $PID).Path
    $arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode {1} -Scope {2} -ScoreId {3}' -f $entrypoint, $JobMode, $scopeName, $ScoreId
    if ($FusionFollowup) { $arguments += ' -FusionFollowup' }
    if ($FinalFollowup) { $arguments += ' -FinalFollowup' }
    if ($TestRecipe) { $arguments += " -TestRecipe $TestRecipe" }
    $action = New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    if (Test-Path -LiteralPath $exitFile) { Remove-Item -LiteralPath $exitFile }
    Start-ScheduledTask -TaskName $task
    Write-Output "Scheduled task started: $task"
    Write-Output "Run and stage logs: $logs"
    Write-Output "Final exit code file: $exitFile"
}

function Suspend-IdleSleep {
    Add-Type -Name Power -Namespace MmdR4B -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint flags);
'@
    if ([MmdR4B.Power]::SetThreadExecutionState([uint32]2147483649) -eq 0) { throw 'Failed to prevent idle sleep' }
}

if ($Mode -in @('Status', 'ScoreStatus')) {
    $scheduled = Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
    if ($null -eq $scheduled) { Write-Output "Task not registered: $task" }
    else { $scheduled | Select-Object TaskName, State }
    if ($scheduled.State -ne 'Running' -and (Test-Path -LiteralPath $exitFile)) {
        Write-Output "Final exit code: $((Get-Content -LiteralPath $exitFile -Raw).Trim())"
    }
    Write-Output "Logs: $logs"
    exit 0
}

$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$env:PYTHONIOENCODING = 'utf-8'
if ($isScore) {
    Get-Item -LiteralPath @($conda, 'r4b_evaluate.py') | Out-Null
    if ($Mode -eq 'Score') {
        Assert-TaskInactive -TaskName $scoreTask
        Assert-TaskInactive -TaskName $holdoutTask
        if (Test-Path -LiteralPath $scoreOutput) { throw "Score output already exists. Pick a fresh ScoreId: $scoreOutput" }
        Start-MmdTask -JobMode 'ScoreRun'
        exit 0
    }

    New-Item -Path $logs -ItemType Directory -Force | Out-Null
    $code = 1
    $sleepPrevented = $false
    try {
        Assert-TaskInactive -TaskName $holdoutTask
        if (Test-Path -LiteralPath $scoreOutput) { throw "Score output already exists. Pick a fresh ScoreId: $scoreOutput" }
        Suspend-IdleSleep
        $sleepPrevented = $true
        $selection = if ($FinalFollowup) { '--final-followup' } elseif ($FusionFollowup) { '--fusion-followup' } else { '--available' }
        $code = Invoke-FusionStage -Stage 'score' -PythonArgs @(
            'r4b_evaluate.py', '--dataset', 'datasets/Train2000', $selection, '--output', $scoreOutput
        )
    } catch {
        Add-Content -LiteralPath $jobLog -Value "[$([DateTime]::UtcNow.ToString('o'))] failure $($_.Exception.Message)"
    } finally {
        if ($sleepPrevented) { [void][MmdR4B.Power]::SetThreadExecutionState([uint32]2147483648) }
        Set-Content -LiteralPath $exitFile -Value $code -Encoding Ascii
    }
    exit $code
}

$collector = 'r4b_collect_candidates.py'
Get-Item -LiteralPath @($conda, $collector) | Out-Null
$preflightArgs = @($collector, 'preflight', '--scope', $scopeName, '--device', '0')
$recipeArgs = @()
if ($TestRecipe) { $recipeArgs = @('--recipe', $TestRecipe) }
$preflightArgs += $recipeArgs

if ($Mode -eq 'Preflight') {
    Assert-GpuIdle
    $code = Invoke-FusionStage -Stage 'preflight' -PythonArgs $preflightArgs
    Write-Output "Preflight exit code: $code"
    Write-Output "Preflight logs: $logs/preflight"
    exit $code
}

if ($Mode -eq 'Launch') {
    Assert-TaskInactive -TaskName $task
    if (Test-Path -LiteralPath $stopFile) { throw "Remove the stop request before relaunching: $stopFile" }
    Assert-GpuIdle
    Start-MmdTask -JobMode 'Run'
    exit 0
}

New-Item -Path $logs -ItemType Directory -Force | Out-Null
$finalCode = 1
$sleepPrevented = $false
$gpuLock = [Threading.Mutex]::new($false, 'Local\MMD-R3-GPU')
$ownsGpuLock = $false
try {
    try { $ownsGpuLock = $gpuLock.WaitOne(0) }
    catch [Threading.AbandonedMutexException] { $ownsGpuLock = $true }
    if (!$ownsGpuLock) { throw 'Another R3/R4 workload holds the common GPU lock' }
    Assert-GpuIdle

    $finalCode = Invoke-FusionStage -Stage 'preflight' -PythonArgs $preflightArgs
    if ($finalCode -ne 0) { throw "Preflight failed ($finalCode). See $logs/preflight" }
    Suspend-IdleSleep
    $sleepPrevented = $true

    $phases = @(@{ channels = $channels })
    if ($scopeName -eq 'holdout') {
        $phases += @(
            @{ soup = 'soup_r0_r1'; channels = @('soup_r0_r1_1024', 'soup_r0_r1_1280') },
            @{ soup = 'soup_r0_b2long'; channels = @('b2long_1280', 'soup_r0_b2long_1024', 'soup_r0_b2long_1280') }
        )
    }
    foreach ($phase in $phases) {
        if (Test-Path -LiteralPath $stopFile) { $finalCode = 75; break }
        if ($phase.soup) {
            $stageCode = Invoke-FusionStage -Stage "prepare_$($phase.soup)" -PythonArgs @(
                'r4b_soup.py', '--soup', $phase.soup
            )
            if ($stageCode -ne 0) {
                if ($finalCode -eq 0) { $finalCode = $stageCode }
                continue
            }
        }
        foreach ($channel in $phase.channels) {
            if (Test-Path -LiteralPath $stopFile) { $finalCode = 75; break }
            $stageCode = Invoke-FusionStage -Stage $channel -PythonArgs (@(
                $collector, 'collect', '--scope', $scopeName, '--channel', $channel, '--device', '0', '--stop-file', $stopFile
            ) + $recipeArgs)
            if ($stageCode -eq 75) { $finalCode = 75; break }
            if ($finalCode -eq 0 -and $stageCode -ne 0) { $finalCode = $stageCode }
        }
        if ($finalCode -eq 75) { break }
    }
    if (Test-Path -LiteralPath $stopFile) { $finalCode = 75 }
    if ($scopeName -eq 'test' -and $finalCode -eq 0) {
        $finalCode = Invoke-FusionStage -Stage 'package' -PythonArgs (@($collector, 'package', '--scope', 'test') + $recipeArgs)
    }
} catch {
    Add-Content -LiteralPath $jobLog -Value "[$([DateTime]::UtcNow.ToString('o'))] failure $($_.Exception.Message)"
    if ($finalCode -eq 0) { $finalCode = 1 }
} finally {
    if ($sleepPrevented) { [void][MmdR4B.Power]::SetThreadExecutionState([uint32]2147483648) }
    Set-Content -LiteralPath $exitFile -Value $finalCode -Encoding Ascii
    if ($ownsGpuLock) { $gpuLock.ReleaseMutex() }
    $gpuLock.Dispose()
}
exit $finalCode
