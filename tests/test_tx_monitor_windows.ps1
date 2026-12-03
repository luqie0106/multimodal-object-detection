#Requires -Version 7.0
# CPU-only synthetic contracts; uses a unique temp directory, no production writes/tasks.
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/../tools/tx_monitor/collector.ps1"
. "$PSScriptRoot/../tools/tx_monitor/mmd.ps1"
$root = Join-Path ([IO.Path]::GetTempPath()) ('tx-monitor-test-' + [guid]::NewGuid().ToString('N'))
$attempt = 'attempt-20261202T115828786Z-297c0a27'
$relative = "runs/ops/r34-x-full/attempts/$attempt"
function Save($Path, $Value) {
    $null = New-Item -ItemType Directory -Path (Split-Path "$root/$Path") -Force
    [IO.File]::WriteAllText("$root/$Path", $Value)
}
function Assert($Condition, $Label) { if (!$Condition) { throw "FAIL: $Label" } }
try {
    Save "$relative/request.json" ('{"attempt":"' + $attempt + '"}')
    Save 'runs/ops/r34-x-full/current_attempt.txt' $attempt
    Save 'runs/ops/r34-x-full/train/provenance.json' '{"identity":{"recipe":{"epochs":100}}}'
    $launcher = @{ Name = 'pwsh.exe'; ProcessId = 100; ParentProcessId = 1;
        CommandLine = '"pwsh.exe" "-NoProfile" "-NonInteractive" "-File" "' + $root + '/run_mmd_r34_windows.ps1" "-Mode" "Run" "-Attempt" "' + $attempt + '"' }
    $child = @{ Name = 'python.exe'; ProcessId = 101; ParentProcessId = 100; CommandLine = 'opaque base64 bootstrap' }
    $viewer = @{ Name = 'pwsh.exe'; ProcessId = 102; ParentProcessId = 1;
        CommandLine = 'pwsh.exe -Command "Get-Content C:/repo/run_mmd_r34_windows.ps1 -Mode Run"' }
    Assert ($null -eq (Get-TxLauncher $viewer)) 'log viewer is not launcher'
    Assert ((Get-TxLauncher $launcher) -eq 'run_mmd_r34_windows.ps1') 'quoted launcher parsing'
    Save "$relative/fit/stdout.log" "Epoch: [62]  [ 500/1000]  eta: 0:04:00  lr: 0.00001  loss: 25.0 (29.0)`n"
    Save "$relative/fit/stderr.log" ''
    foreach ($e in 60..62) { Save "runs/ops/r34-x-full/train/epoch-$('{0:000}' -f $e).json" ('{"epoch":' + $e + ',"seconds":600,"train":{"loss":30}}') }
    # An unrelated historical error must not influence the active task.
    Save 'runs/ops/old/exit_code.txt' '80'
    $result = Get-TxTask $root @($launcher, $child, $viewer) $null
    Assert ($result.fields.status -eq 'training') 'real child plus launcher means training'
    Assert ($result.fields.epoch -eq 63 -and $result.fields.iteration -eq 501) 'one-based display indexes'
    Assert ($result.fields.progress_percent -eq 62.501 -and $result.fields.loss -eq 29) 'progress/loss from exact DEIM log format'
    Assert ($result.fields.eta_minutes -eq 375) 'ETA from measured complete epochs, not epoch-local ETA'
    Assert (!(Get-TxTask $root @($launcher) $null).fields.ContainsKey('progress_percent')) 'no child means no training progress'
    Assert ((Get-TxTask $root @() $null).fields.status -eq 'unknown') 'missing exit and dead process unknown'
    Save "$relative/exit_code.txt" '0'
    Assert ((Get-TxTask $root @() $null).fields.status -eq 'completed') 'durable zero exit'
    Assert ((Get-TxTask $root @($launcher, $child) $null).fields.status -eq 'unknown') 'exit/live-child conflict'
    Save "$relative/exit_code.txt" '80'
    Assert ((Get-TxTask $root @() $null).fields.status -eq 'failed') 'durable failure'
    [IO.File]::SetLastWriteTimeUtc("$root/$relative/exit_code.txt", [datetime]::UtcNow.AddDays(-2))
    Assert ((Get-TxTask $root @() $null).fields.status -eq 'idle') 'old result not presented as current failure'
    Assert ((Get-TxTask $root @($child) $null).fields.status -eq 'unknown') 'unattributed Python is unknown'
    $stageLauncher = $launcher.Clone()
    $stageLauncher.CommandLine = $stageLauncher.CommandLine.Replace('run_mmd_r34_windows.ps1', 'run_mmd_r34_stage_windows.ps1')
    # Independent historical stage attempts have no current pointer. Avoid deliberately
    # colliding an attempt ID in both containers (that is ambiguous and must be unknown).
    Remove-Item "$root/$relative" -Recurse -Force
    foreach ($stage in @('collect', 'score', 'prepare')) {
        Save "runs/ops/r34-x-full/stages/$attempt/request.json" ('{"attempt":"' + $attempt + '","stage":"' + $stage + '"}')
        Save "runs/ops/r34-x-full/stages/$attempt/$stage/stdout.log" ''
        Save "runs/ops/r34-x-full/stages/$attempt/$stage/stderr.log" ''
        $expected = @{collect='inference';score='evaluating';prepare='running'}[$stage]
        Assert ((Get-TxTask $root @($stageLauncher, $child) $null).fields.status -eq $expected) "stage $stage"
        Save "runs/ops/r34-x-full/stages/$attempt/$stage/exit_code.txt" '0'
    }
    $gpu = ConvertFrom-TxGpuCsv '91, 52.25, 7117, 8151, 42.88'
    Assert ($gpu.gpu_temp -eq 52.25 -and $gpu.vram_used_mb -eq 7117 -and $gpu.gpu_power_w -eq 42.88) 'nvidia-smi units and decimals'
    Assert (!(ConvertFrom-TxGpuCsv 'N/A, N/A, N/A, N/A, N/A').Count) 'no fake GPU zeroes'
    $fields = $result.fields.Clone(); $fields.token = 'DO_NOT_UPLOAD'; $fields.path = 'C:/private'
    $private = ConvertTo-TxPayload $fields
    $public = ConvertTo-TxPayload $fields -PublicOnly
    Assert ($private -notmatch 'DO_NOT_UPLOAD|C:/private') 'egress allowlist'
    Assert ($public -notmatch 'DO_NOT_UPLOAD|C:/private|CommandLine|request.json') 'public telemetry allowlist'
    Assert (($public | ConvertFrom-Json).last_epoch_loss -eq 30) 'completed epoch loss separate from current mean'
    Assert ([Text.Encoding]::UTF8.GetByteCount($public) -le 8192) 'payload size'
    Save 'tail.log' ((('x' * 200) + "`n") * 1000 + "last line`n")
    $tail = Read-TxText "$root/tail.log" 1024 -Tail
    Assert ($tail.Length -le 1024 -and $tail.EndsWith("last line`n")) 'bounded tail'
    # GPU-only behavior without touching real project paths or requiring a GPU on test hosts.
    function Get-TxGpu { return @{gpu_util=42;vram_used_mb=123;vram_total_mb=8192} }
    $empty = Get-TxSample @{} $null
    Assert ($empty.fields.status -eq 'unknown' -and $empty.fields.reason -eq 'project_not_configured' -and $empty.fields.gpu_util -eq 42) 'unconfigured project still samples GPU'
    $missing = Get-TxSample @{project_dir="$root/nonexistent";adapter='mmd'} $null
    Assert ($missing.fields.reason -eq 'project_missing' -and $missing.fields.gpu_util -eq 42) 'missing project still samples GPU'
    # Exercise the real runner in isolated ProgramData, with synthetic credentials and a
    # closed loopback port. Never use the installed token, task, config or Cloudflare writes.
    $savedProgramData = $env:ProgramData
    try {
        $env:ProgramData = $root
        $sandbox = "$root/TX-Monitor"
        $null = New-Item -ItemType Directory $sandbox
        foreach ($name in @('collector.ps1', 'mmd.ps1', 'monitor.ps1')) {
            Copy-Item "$PSScriptRoot/../tools/tx_monitor/$name" "$sandbox/$name"
        }
        $runner = [IO.File]::ReadAllText("$sandbox/monitor.ps1").Replace(
            'https://tx-monitor.luchenrui007.workers.dev', 'http://127.0.0.1:1').Replace(
            '[timespan]::FromSeconds(20)', '[timespan]::FromSeconds(1)')
        [IO.File]::WriteAllText("$sandbox/monitor.ps1", $runner)
        [IO.File]::WriteAllText("$sandbox/config.json", '{}')
        $dummy = [Text.Encoding]::UTF8.GetBytes('synthetic-test-only')
        [IO.File]::WriteAllBytes("$sandbox/write-token.dpapi", [Security.Cryptography.ProtectedData]::Protect(
            $dummy, $null, [Security.Cryptography.DataProtectionScope]::LocalMachine))
        [IO.File]::WriteAllText("$sandbox/monitor.log", ('x' * 131072))
        & "$sandbox/monitor.ps1" -Mode Run
        Assert ($LASTEXITCODE -eq 3 -and (Read-TxJson "$sandbox/cycle.json").result -eq 'upload_failed') 'network failure exits cleanly'
        Assert ([IO.File]::Exists("$sandbox/monitor.log.1") -and (Get-Item "$sandbox/monitor.log").Length -lt 1024) 'bounded log rotation'
        & "$sandbox/monitor.ps1" -Mode Run
        Assert ($LASTEXITCODE -eq 0 -and (Read-TxJson "$sandbox/cycle.json").result -eq 'rate_limited') 'restart does not retry failed upload'
        $before = [IO.File]::ReadAllText("$sandbox/cycle.json")
        $held = [IO.File]::Open("$sandbox/instance.lock", 'OpenOrCreate', 'ReadWrite', 'None')
        try { & "$sandbox/monitor.ps1" -Mode Run } finally { $held.Dispose() }
        Assert ($LASTEXITCODE -eq 0 -and [IO.File]::ReadAllText("$sandbox/cycle.json") -eq $before) 'duplicate instance cannot collect or upload'
    } finally { $env:ProgramData = $savedProgramData }
    'PASS: TX monitor state, progress, stale history, GPU parsing, privacy and bounded reads'
    'PASS: isolated runner network failure, persistent rate limit, duplicate lock and log rotation'
} finally { Remove-Item -LiteralPath $root -Recurse -Force }
