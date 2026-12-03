#Requires -Version 7.0
# Standalone host sampling and bounded file helpers. No project required.
function Read-TxText([string]$Path, [int]$Limit = 65536, [switch]$Tail) {
    if (![IO.File]::Exists($Path)) { return $null }
    $f = [IO.File]::Open($Path, 'Open', 'Read', 'ReadWrite,Delete')
    try {
        if (!$Tail -and $f.Length -gt $Limit) { return $null }
        $offset = if ($Tail) { [Math]::Max(0, $f.Length - $Limit) } else { 0 }
        [void]$f.Seek($offset, 'Begin')
        $buffer = [byte[]]::new([Math]::Min($Limit, $f.Length))
        $count = $f.Read($buffer, 0, $buffer.Length)
        $text = [Text.Encoding]::UTF8.GetString($buffer, 0, $count).TrimStart([char]0xfeff)
        if ($offset -gt 0) { $text = $text -replace '^[^\r\n]*[\r\n]+', '' }
        return $text
    } finally { $f.Dispose() }
}

function Read-TxJson([string]$Path) {
    $text = Read-TxText $Path
    if ($text) { try { return ConvertFrom-Json -InputObject $text -AsHashtable } catch { return $null } }
}

function Get-TxGpu {
    $p = [Diagnostics.Process]::new()
    $p.StartInfo = [Diagnostics.ProcessStartInfo]::new('nvidia-smi.exe')
    $p.StartInfo.UseShellExecute = $false
    $p.StartInfo.CreateNoWindow = $true
    $p.StartInfo.RedirectStandardOutput = $true
    $p.StartInfo.RedirectStandardError = $true
    $p.StartInfo.ArgumentList.Add('--id=0')
    $p.StartInfo.ArgumentList.Add('--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total,power.draw')
    $p.StartInfo.ArgumentList.Add('--format=csv,noheader,nounits')
    try {
        [void]$p.Start()
        $output = $p.StandardOutput.ReadToEndAsync()
        $errorOutput = $p.StandardError.ReadToEndAsync()
        if (!$p.WaitForExit(10000)) { $p.Kill(); return @{} }
        if ($p.ExitCode -ne 0) { return @{} }
        return ConvertFrom-TxGpuCsv ($output.GetAwaiter().GetResult())
    } catch { return @{} } finally { $p.Dispose() }
}

function ConvertFrom-TxGpuCsv([string]$Text) {
    $values = $Text.Trim() -split ','
    $keys = @('gpu_util', 'gpu_temp', 'vram_used_mb', 'vram_total_mb', 'gpu_power_w')
    $out = @{}
    if ($values.Count -ne $keys.Count) { return $out }
    for ($i = 0; $i -lt $keys.Count; $i++) {
        $number = 0.0
        if ([double]::TryParse($values[$i].Trim(), [Globalization.NumberStyles]::Float,
                [Globalization.CultureInfo]::InvariantCulture, [ref]$number) -and
            [double]::IsFinite($number) -and $number -ge 0) { $out[$keys[$i]] = $number }
    }
    return $out
}

function Get-TxSample($Config, $Remembered) {
    $fields = @{ status = 'unknown'; reason = 'project_not_configured' }
    $source = $null
    if ($Config.project_dir) {
        if (![IO.Directory]::Exists($Config.project_dir)) { $fields.reason = 'project_missing' }
        elseif ($Config.adapter -ne 'mmd') { $fields.reason = 'adapter_not_configured' }
        else {
            try {
                . "$PSScriptRoot/mmd.ps1"
                $processes = @(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe' OR Name='pwsh.exe' OR Name='powershell.exe'" -OperationTimeoutSec 10)
                $tasks = @(Get-ScheduledTask -TaskName 'MMD*' -ErrorAction SilentlyContinue)
                $task = Get-TxTask $Config.project_dir $processes $Remembered $tasks
                $fields = $task.fields; $source = $task.source
            } catch { $fields = @{ status = 'unknown'; reason = 'project_query_failed' } }
        }
    }
    # Project/adapter failure must never suppress GPU collection.
    $gpu = Get-TxGpu
    foreach ($key in $gpu.Keys) { $fields[$key] = $gpu[$key] }
    $fields.gpu_scope = 'host_device_0'
    $fields.gpu_task_attribution = 'unknown'
    $fields.sampled_at = [datetime]::UtcNow.ToString('o')
    return @{ fields = $fields; source = $source }
}

function ConvertTo-TxPayload($Fields, [switch]$PublicOnly) {
    # Raw requests, command lines, logs, paths and credentials are never serialized.
    $allowed = @('status', 'gpu_util', 'gpu_temp', 'vram_used_mb', 'vram_total_mb', 'progress_percent',
        'eta_minutes', 'exit_code', 'sampled_at', 'gpu_power_w', 'experiment', 'attempt', 'stage', 'reason',
        'epoch', 'iteration', 'iterations_per_epoch', 'completed_epochs', 'total_epochs', 'start_epoch',
        'loss', 'loss_basis', 'eta_basis', 'native_ap', 'progress_age_seconds', 'scores_map50_95',
        'task_name', 'task_scope', 'gpu_scope', 'gpu_task_attribution', 'progress_at', 'progress_freshness',
        'progress_basis', 'last_epoch_loss', 'last_epoch_loss_basis', 'last_epoch_at', 'last_epoch_age_seconds',
        'last_epoch_seconds', 'optimizer_steps', 'amp_skips', 'ema_updates', 'boundary_attempts',
        'amp_skip_ratio', 'counters_basis', 'counters_epoch', 'eta_samples', 'eta_epoch_seconds',
        'eta_stability', 'estimated_finish_at', 'scores_basis')
    $payload = [ordered]@{}
    foreach ($key in $allowed) {
        $payload[$key] = if ($Fields.ContainsKey($key)) { $Fields[$key] } else { $null }
    }
    $json = ConvertTo-Json -InputObject $payload -Depth 5 -Compress
    if ([Text.Encoding]::UTF8.GetByteCount($json) -gt 8192) { throw 'payload_too_large' }
    return $json
}
