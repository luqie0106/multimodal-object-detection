#Requires -Version 7.0
# Optional read-only MMD R33/R34 adapter. Loaded only for a configured MMD project.

function Get-TxExit([string]$Directory) {
    $text = Read-TxText "$Directory/exit_code.txt" 64
    if ($null -ne $text -and $text.Trim() -match '^-?\d+$') { return [int]$text.Trim() }
    return $null
}

function Get-TxLauncher($Process) {
    if ($Process.Name -notmatch '^(pwsh|powershell)\.exe$') { return $null }
    $line = $Process.CommandLine
    # Exclude terminal wrappers, log viewers, SSH probes and -Mode Wait helpers.
    if ($line -match '\s"?-(c|Command|EncodedCommand)"?\s' -or
        $line -notmatch '\s"?-Mode"?\s+"?Run"?(?:\s|$)') { return $null }
    $m = [regex]::Match($line, '\s"?-File"?\s+"?([^"\r\n]+?\.ps1)"?(?:\s|$)', 'IgnoreCase')
    if (!$m.Success) { return $null }
    return [IO.Path]::GetFileName($m.Groups[1].Value.Replace('\', '/'))
}

function Get-TxAttempt([string]$Text) {
    $m = [regex]::Match($Text, '(?<![\w-])attempt-\d{8}T\d{9}Z-[0-9a-f]{8}(?![\w-])')
    if ($m.Success) { return $m.Value }
    return $null
}

function Test-TxChild($Launcher, $Processes) {
    $ids = [Collections.Generic.HashSet[int]]::new()
    [void]$ids.Add([int]$Launcher.ProcessId)
    do {
        $count = $ids.Count
        foreach ($p in $Processes) {
            if ($ids.Contains([int]$p.ParentProcessId)) { [void]$ids.Add([int]$p.ProcessId) }
        }
    } while ($count -ne $ids.Count)
    return @($Processes | Where-Object { $ids.Contains([int]$_.ProcessId) -and $_.Name -match '^python(w)?\.exe$' }).Count -gt 0
}

function New-TxSource([string]$Repo, [string]$Script, [string]$Attempt) {
    switch ($Script) {
        'run_mmd_r34_windows.ps1' { $relative = "runs/ops/r34-x-full/attempts/$Attempt"; $experiment = 'r34-x-full' }
        'run_mmd_r34_stage_windows.ps1' { $relative = "runs/ops/r34-x-full/stages/$Attempt"; $experiment = 'r34-x-full' }
        'run_mmd_r33_windows.ps1' { $relative = "runs/ops/r33-best93/attempts/$Attempt"; $experiment = 'r33-best93' }
        'run_mmd_serial_windows.ps1' { $relative = 'runs/ops/r33-c1x-serial'; $experiment = 'r33-c1x-serial' }
        default { return $null }
    }
    if ($Script -ne 'run_mmd_serial_windows.ps1' -and !$Attempt) { return $null }
    $request = Read-TxJson "$Repo/$relative/request.json"
    if (!$request -or ($Attempt -and $request.attempt -cne $Attempt)) { return $null }
    return @{ script = $Script; attempt = $Attempt; relative = $relative; experiment = $experiment }
}

function Get-TxProgress([string]$Repo, $Source, [string]$Stage) {
    $out = @{}
    if ($Stage -ne 'fit' -or $Source.experiment -notin @('r34-x-full', 'r33-best93')) { return $out }
    $root = "$Repo/runs/ops/$($Source.experiment)"
    $start = if ($Source.experiment -eq 'r33-best93') { 93 } else { 0 }
    $end = 100
    # Only three small epoch records from this selected run, never checkpoint contents.
    $epochs = @(Get-ChildItem -LiteralPath "$root/train" -Filter 'epoch-*.json' -File -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 3 | ForEach-Object { Read-TxJson $_.FullName } | Where-Object { $_ })
    $fraction = $null
    if ($epochs.Count -gt 0 -and $epochs[0].epoch -ge $start -and $epochs[0].epoch -le $end) {
        $out.completed_epochs = [int]$epochs[0].epoch
        $fraction = [double]$epochs[0].epoch
        if ($epochs[0].train.loss -is [ValueType]) { $out.loss = [double]$epochs[0].train.loss; $out.loss_basis = 'last_completed_epoch_mean' }
        if ($epochs[0].native.coco_eval_bbox.Count -gt 0) { $out.native_ap = [double]$epochs[0].native.coco_eval_bbox[0] }
    }
    $log = "$Repo/$($Source.relative)/$Stage/stdout.log"
    if ([IO.File]::Exists($log)) {
        $age = ([datetime]::UtcNow - [IO.File]::GetLastWriteTimeUtc($log)).TotalSeconds
        $out.progress_age_seconds = [Math]::Round([Math]::Max(0, $age))
        if ($age -le 900) {
            $text = Read-TxText $log 32768 -Tail
            $matches = [regex]::Matches($text, '(?m)^Epoch:\s*\[(\d+)\]\s*\[\s*(\d+)/(\d+)\][^\r\n]*')
            if ($matches.Count) {
                $m = $matches[-1]; $e = [int]$m.Groups[1].Value; $i = [int]$m.Groups[2].Value; $n = [int]$m.Groups[3].Value
                if ($e -ge $start -and $e -lt $end -and $n -gt 0 -and $i -lt $n -and
                    ($null -eq $fraction -or $e + ($i + 1.0) / $n -ge $fraction)) {
                    $out.epoch = $e + 1; $out.iteration = $i + 1; $out.iterations_per_epoch = $n
                    $fraction = $e + ($i + 1.0) / $n
                    $loss = [regex]::Match($m.Value, '\bloss:\s*([\d.eE+-]+)\s+\(([\d.eE+-]+)\)')
                    if ($loss.Success) {
                        $out.loss = [double]::Parse($loss.Groups[2].Value, [Globalization.CultureInfo]::InvariantCulture)
                        $out.loss_basis = 'current_epoch_running_mean'
                    }
                }
            }
        }
    }
    if ($null -ne $fraction) {
        $out.total_epochs = $end; $out.start_epoch = $start + 1
        $out.progress_percent = [Math]::Round(100 * ($fraction - $start) / ($end - $start), 3)
        $durations = @($epochs | ForEach-Object { if ($_.seconds -gt 0) { $_.seconds } elseif ($_.epoch_seconds -gt 0) { $_.epoch_seconds } })
        if ($durations.Count -eq 3 -and $out.progress_age_seconds -le 900 -and $out.ContainsKey('progress_age_seconds')) {
            $mean = ($durations | Measure-Object -Average).Average
            $out.eta_minutes = [Math]::Round(($end - $fraction) * $mean / 60, 1)
            $out.eta_basis = 'last_3_epoch_mean_training_only'
        }
    }
    return $out
}

function Get-TxTask([string]$Repo, $Processes, $Remembered) {
    $known = @(); $other = @(); $serial = $null
    foreach ($p in $Processes) {
        $script = Get-TxLauncher $p
        if (!$script) { continue }
        $attempt = Get-TxAttempt $p.CommandLine
        $source = New-TxSource $Repo $script $attempt
        if ($source) {
            $item = @{ source = $source; process = $p }
            if ($script -eq 'run_mmd_serial_windows.ps1') { $serial = $item } else { $known += $item }
        } elseif ($script -match '^(run_mmd_|r\d+_.*(job|windows))') { $other += $p }
    }
    if ($known.Count -gt 1 -or ($known.Count -and $other.Count)) {
        return @{ fields = @{ status = 'unknown'; reason = 'multiple_workloads' } }
    }
    if ($other.Count) { return @{ fields = @{ status = 'running'; reason = 'unadapted_launcher' } } }
    $active = $null
    if ($known.Count) { $active = $known[0] } elseif ($serial) { $active = $serial }
    $source = $null
    if ($active) { $source = $active.source }
    else {
        if (@($Processes | Where-Object { $_.Name -match '^python(w)?\.exe$' }).Count) {
            return @{ fields = @{ status = 'unknown'; reason = 'unattributed_python' } }
        }
        # Explicit current pointers, plus the last observed stage; no recursive run/log discovery.
        $sources = @()
        foreach ($entry in @(@('r34-x-full', 'run_mmd_r34_windows.ps1'), @('r33-best93', 'run_mmd_r33_windows.ps1'))) {
            $a = Get-TxAttempt (Read-TxText "$Repo/runs/ops/$($entry[0])/current_attempt.txt" 128)
            if ($a) { $candidate = New-TxSource $Repo $entry[1] $a; if ($candidate) { $sources += $candidate } }
        }
        if ($Remembered) {
            $a = Get-TxAttempt $Remembered.attempt
            $candidate = New-TxSource $Repo $Remembered.script $a
            if ($candidate) { $sources += $candidate }
        }
        $candidate = New-TxSource $Repo 'run_mmd_serial_windows.ps1' $null
        if ($candidate) { $sources += $candidate }
        $source = $sources | Sort-Object {
            $times = @([IO.File]::GetLastWriteTimeUtc("$Repo/$($_.relative)/request.json"))
            if ($_.script -eq 'run_mmd_serial_windows.ps1') {
                $times += [IO.File]::GetLastWriteTimeUtc("$Repo/$($_.relative)/state.json")
            }
            $times | Sort-Object -Descending | Select-Object -First 1
        } -Descending | Select-Object -First 1
        if (!$source) { return @{ fields = @{ status = 'idle' } } }
    }
    $dir = "$Repo/$($source.relative)"
    $fields = @{ status = 'unknown'; experiment = $source.experiment }
    if ($source.attempt) { $fields.attempt = $source.attempt }
    $exitCode = Get-TxExit $dir
    $child = $active -and (Test-TxChild $active.process $Processes)
    if ($null -ne $exitCode -and !$child) {
        if (!$active -and ([datetime]::UtcNow - [IO.File]::GetLastWriteTimeUtc("$dir/exit_code.txt")).TotalHours -gt 24) {
            return @{ fields = @{ status = 'idle' } }
        }
        $fields.status = if ($exitCode -eq 0) { 'completed' } else { 'failed' }
        $fields.exit_code = $exitCode
    } elseif (!$active -or $null -ne $exitCode) { $fields.reason = 'missing_or_conflicting_execution_evidence' }
    else {
        $fields.status = 'running'
        $stage = $null
        switch ($source.script) {
            'run_mmd_r34_windows.ps1' {
                foreach ($s in @('fit', 'smoke')) {
                    if ([IO.Directory]::Exists("$dir/$s") -and $null -eq (Get-TxExit "$dir/$s")) { $stage = $s; break }
                }
            }
            'run_mmd_r34_stage_windows.ps1' { $stage = (Read-TxJson "$dir/request.json").stage }
            'run_mmd_r33_windows.ps1' { $stage = ([string](Read-TxText "$dir/current_stage.txt" 64)).Trim() }
            'run_mmd_serial_windows.ps1' { $stage = (Read-TxJson "$dir/state.json").stage }
        }
        if ($stage -match '^(fit|smoke|collect|score|prepare|live|evaluation-check|c1-gpu-smoke-and-fit|c1-export|c1-score|waiting-r33|switch-c1|retained-stop|r33-\d+-(fit|collect|score|prepare))$') {
            $fields.stage = $stage
            if ($child) {
                $fields.status = switch -Regex ($stage) {
                    '^(fit|smoke)$|^r33-\d+-fit$' { 'training'; break }
                    '^collect$|^r33-\d+-collect$' { 'inference'; break }
                    '^(score|live|evaluation-check)$|^r33-\d+-score$' { 'evaluating'; break }
                    default { 'running' }
                }
            }
            if ($fields.status -eq 'training') {
                $progress = Get-TxProgress $Repo $source $stage
                foreach ($key in $progress.Keys) { $fields[$key] = $progress[$key] }
            }
        }
    }
    # Only the selected scoring attempt's small report; never a historical best score.
    $reportPath = $null
    if ($source.script -eq 'run_mmd_r34_stage_windows.ps1' -and (Read-TxJson "$dir/request.json").stage -eq 'score') {
        $reportPath = "$Repo/runs/ops/r34-x-full/evaluations/$($source.attempt)/report.json"
    } elseif ($source.experiment -eq 'r33-best93' -and $fields.status -eq 'completed') {
        $reportPath = "$Repo/runs/ops/r33-best93/evaluation/report.json"
    } elseif ($source.experiment -eq 'r33-c1x-serial' -and $fields.status -eq 'completed') {
        $scoreAttempt = Get-TxAttempt (Read-TxJson "$dir/c1-complete.json").score_attempt
        if ($scoreAttempt) { $reportPath = "$Repo/runs/ops/r34-x-full/evaluations/$scoreAttempt/report.json" }
    }
    if ($reportPath) {
        $report = Read-TxJson $reportPath
        if ($null -ne $report -and $report.exit_code -eq 0 -and $report.results) {
            $scores = @{}
            foreach ($name in @('single_raw', 'single_nms70', 'R33', 'R34')) {
                $value = $report.results[$name].metrics.'mAP50-95'
                if ($value -is [ValueType]) { $scores[$name] = [double]$value }
            }
            if ($scores.Count) { $fields.scores_map50_95 = $scores }
        }
    }
    return @{ fields = $fields; source = $source }
}
