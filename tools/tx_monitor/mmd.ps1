#Requires -Version 7.0
# Read-only MMD run-directory contract. No trainer import, checkpoint reads or log recursion.

function Get-TxExit([string]$Directory) {
    $text = Read-TxText "$Directory/exit_code.txt" 64
    if ($null -ne $text -and $text.Trim() -match '^-?\d+$') { return [int]$text.Trim() }
    return $null
}
function Test-TxLabel($Value) { return $Value -is [string] -and $Value -cmatch '^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$' }
function Test-TxNumber($Value) {
    return $Value -is [ValueType] -and $Value -isnot [bool] -and [double]::IsFinite([double]$Value)
}
function Get-TxLauncherPath($Process) {
    if ($Process.Name -notmatch '^(pwsh|powershell)\.exe$') { return $null }
    $line = $Process.CommandLine
    if ($line -match '\s"?-(c|Command|EncodedCommand)"?\s' -or
        $line -notmatch '\s"?-Mode"?\s+"?Run"?(?:\s|$)') { return $null }
    $m = [regex]::Match($line, '\s"?-File"?\s+(?:"([^"\r\n]+\.ps1)"|([^\s"]+\.ps1))(?:\s|$)', 'IgnoreCase')
    if ($m.Success) { return ($m.Groups[1].Value + $m.Groups[2].Value).Replace('\', '/') }
    return $null
}
function Get-TxLauncher($Process) {
    $path = Get-TxLauncherPath $Process
    if ($path) { return [IO.Path]::GetFileName($path) }
    return $null
}
function Get-TxAttempt([string]$Text) {
    $m = [regex]::Match($Text, '(?<![\w-])attempt-\d{8}T\d{9}Z-[0-9a-f]{8}(?![\w-])')
    if ($m.Success) { return $m.Value }
    return $null
}
function Get-TxDescendants($Launcher, $Processes) {
    $ids = [Collections.Generic.HashSet[int]]::new()
    [void]$ids.Add([int]$Launcher.ProcessId)
    do {
        $count = $ids.Count
        foreach ($p in $Processes) {
            if ($ids.Contains([int]$p.ParentProcessId)) { [void]$ids.Add([int]$p.ProcessId) }
        }
    } while ($count -ne $ids.Count)
    return @($Processes | Where-Object { $ids.Contains([int]$_.ProcessId) -and $_.Name -match '^python(w)?\.exe$' })
}
function Get-TxRoots([string]$Repo) {
    $roots = @(Get-ChildItem -LiteralPath "$Repo/runs/ops" -Directory -ErrorAction SilentlyContinue | Select-Object -First 257)
    if ($roots.Count -gt 256) { throw 'discovery_budget_exceeded' }
    return @($roots | Where-Object { (Test-TxLabel $_.Name) -and !($_.Attributes -band [IO.FileAttributes]::ReparsePoint) })
}
function New-TxSource([string]$Repo, $Root, [string]$Container, [string]$Attempt) {
    if (!$Attempt -or $Attempt -cne (Get-TxAttempt $Attempt) -or $Container -notin @('attempts', 'stages')) { return $null }
    $relative = "runs/ops/$($Root.Name)/$Container/$Attempt"
    $request = Read-TxJson "$Repo/$relative/request.json"
    if (!$request -or $request.attempt -cne $Attempt) { return $null }
    $pointer = ([string](Read-TxText "$($Root.FullName)/current_attempt.txt" 128)).Trim()
    if ($Container -eq 'attempts' -and $pointer -and $pointer -cne $Attempt) { return $null }
    return @{ attempt=$Attempt; relative=$relative; root="runs/ops/$($Root.Name)"; experiment=$Root.Name }
}
function Get-TxStage([string]$Directory, $Request) {
    $dirs = @(Get-ChildItem -LiteralPath $Directory -Directory -ErrorAction SilentlyContinue | Select-Object -First 65)
    if ($dirs.Count -gt 64) { return @{ reason='stage_budget_exceeded' } }
    # Probe/output directories do not qualify: a stage must own stdout/stderr.
    $stages = @($dirs | Where-Object { (Test-TxLabel $_.Name) -and
        [IO.File]::Exists("$($_.FullName)/stdout.log") -and [IO.File]::Exists("$($_.FullName)/stderr.log") })
    $open = @($stages | Where-Object { $null -eq (Get-TxExit $_.FullName) -and ![IO.File]::Exists("$($_.FullName)/skipped.json") })
    $pointer = ([string](Read-TxText "$Directory/current_stage.txt" 128)).Trim()
    if ($open.Count -gt 1) { return @{ reason='ambiguous_stage' } }
    if ($open.Count -eq 1) {
        if ($pointer -and $pointer -cne $open[0].Name) { return @{ reason='conflicting_stage_pointer' } }
        return @{ name=$open[0].Name; active=$true }
    }
    if (Test-TxLabel $pointer) { return @{ name=$pointer; active=$false } }
    $last = $stages | Sort-Object CreationTimeUtc -Descending | Select-Object -First 1
    if ($last) { return @{ name=$last.Name; active=$false } }
    if (Test-TxLabel $Request.stage) { return @{ name=$Request.stage; active=$false } }
    return @{}
}
function Get-TxStageStatus([string]$Stage) {
    switch -Regex ($Stage) {
        '^(fit|train|smoke|epoch\d+)$|^r33-\d+-fit$' { return 'training' }
        '^(export|collect|predict|inference)$|^r33-\d+-collect$' { return 'inference' }
        '^(score|evaluate|live|evaluation-check|scoring-check)$|^r33-\d+-score$' { return 'evaluating' }
        default { return 'running' }
    }
}
function Get-TxProgress([string]$Repo, $Source, [string]$Stage, [bool]$Live = $true) {
    $out = @{}
    $root = "$Repo/$($Source.root)"; $dir = "$Repo/$($Source.relative)"
    $requested = [IO.File]::GetLastWriteTimeUtc("$dir/request.json")
    $request = Read-TxJson "$dir/request.json"
    # Optional minimal contract for producers whose existing provenance lacks these bounds.
    $meta = $request.monitor
    $identity = (Read-TxJson "$root/train/provenance.json").identity
    $restore = Read-TxJson "$dir/restore.json"
    if ([IO.File]::GetLastWriteTimeUtc("$dir/restore.json") -lt $requested) { $restore = $null }
    $start = $null; $end = $null
    if ($meta -and $meta.schema -eq 'tx-monitor-v1') { $start=$meta.start_epoch; $end=$meta.total_epochs }
    elseif ($identity.recipe.epochs -gt 0) { $start=0; $end=$identity.recipe.epochs }
    # Older tail runs declare endpoint in their restored identity, not provenance.json.
    if ($null -eq $end) {
        $r = Get-ChildItem -LiteralPath "$root/train" -Filter 'restore-*.json' -File -ErrorAction SilentlyContinue |
            Sort-Object Name | Select-Object -First 1
        if ($r) {
            $tail = Read-TxJson $r.FullName
            if ($tail.identity.recipe.endpoint_epoch -gt $tail.epoch) { $start=$tail.epoch; $end=$tail.identity.recipe.endpoint_epoch }
        }
    }
    if (!(Test-TxNumber $start) -or !(Test-TxNumber $end) -or $start -ne [Math]::Floor($start) -or
        $end -ne [Math]::Floor($end) -or $start -lt 0 -or $end -le $start -or $end -gt 100000) { return $out }
    $out.start_epoch = [int]$start + 1; $out.total_epochs = [int]$end
    $files = @(Get-ChildItem -LiteralPath "$root/train" -Filter 'epoch-*.json' -File -ErrorAction SilentlyContinue |
        Where-Object Name -Match '^epoch-\d+\.json$' | Sort-Object { [int]($_.BaseName -replace '^epoch-','') } -Descending | Select-Object -First 3)
    $epochs = @(); $fraction = $null
    foreach ($file in $files) {
        $record = Read-TxJson $file.FullName
        if (!$record -or !(Test-TxNumber $record.epoch) -or $record.epoch -le $start -or $record.epoch -gt $end -or
            $record.epoch -ne [int]($file.BaseName -replace '^epoch-','')) { continue }
        if ($record.attempt -and $record.attempt -cne $Source.attempt) { continue }
        if ($file.LastWriteTimeUtc -lt $requested -and (!$restore -or $record.epoch -gt $restore.epoch)) { continue }
        $epochs += @{ record=$record; at=$file.LastWriteTimeUtc }
    }
    if ($epochs.Count) {
        $last = $epochs[0].record; $at=$epochs[0].at
        $out.completed_epochs=[int]$last.epoch; $fraction=[double]$last.epoch
        $out.last_epoch_at=$at.ToString('o')
        $out.last_epoch_age_seconds=[Math]::Round([Math]::Max(0, ([datetime]::UtcNow-$at).TotalSeconds))
        $out.last_epoch_loss_basis='completed_epoch_mean'
        if (Test-TxNumber $last.train.loss) { $out.last_epoch_loss=[double]$last.train.loss }
        $seconds=if ($last.seconds -gt 0) { $last.seconds } else { $last.epoch_seconds }
        if (Test-TxNumber $seconds) { $out.last_epoch_seconds=[double]$seconds }
        if ($last.native.coco_eval_bbox.Count -gt 0 -and (Test-TxNumber $last.native.coco_eval_bbox[0])) { $out.native_ap=[double]$last.native.coco_eval_bbox[0] }
        $c=$last.counters
        if ($c -and (Test-TxNumber $c.boundary_attempts) -and (Test-TxNumber $c.optimizer_updates) -and
            (Test-TxNumber $c.amp_skips) -and (Test-TxNumber $c.ema_updates) -and
            $c.boundary_attempts -gt 0 -and $c.optimizer_updates -ge 0 -and $c.amp_skips -ge 0 -and $c.ema_updates -ge 0 -and
            $c.boundary_attempts -eq $c.optimizer_updates + $c.amp_skips -and
            $c.optimizer_updates -eq $last.optimizer_steps -and $c.ema_updates -eq $last.ema_updates) {
            $out.optimizer_steps=$c.optimizer_updates; $out.amp_skips=$c.amp_skips; $out.ema_updates=$c.ema_updates
            $out.boundary_attempts=$c.boundary_attempts
            $out.amp_skip_ratio=[Math]::Round($c.amp_skips / [double]$c.boundary_attempts, 6)
        } elseif (!$c) {
            # Historical EMA was updated at boundaries, not successful steps. Never infer skips.
            if (Test-TxNumber $last.optimizer_steps) { $out.optimizer_steps=$last.optimizer_steps }
            if (Test-TxNumber $last.ema_updates) { $out.ema_updates=$last.ema_updates }
        }
        if ($out.ContainsKey('optimizer_steps')) { $out.counters_basis='cumulative_through_completed_epoch'; $out.counters_epoch=$last.epoch }
    }
    $log="$dir/$Stage/stdout.log"
    $fresh=$false
    if ($Live -and $Stage -match '^(fit|train|epoch\d+)$' -and [IO.File]::Exists($log)) {
        $mtime=[IO.File]::GetLastWriteTimeUtc($log)
        $age=([datetime]::UtcNow-$mtime).TotalSeconds
        $out.progress_age_seconds=[Math]::Round([Math]::Max(0,$age)); $out.progress_at=$mtime.ToString('o')
        $out.progress_freshness=if ($age -le 900 -and $mtime -ge $requested) { 'fresh' } else { 'stale' }
        if ($out.progress_freshness -eq 'fresh') {
            $text=Read-TxText $log 32768 -Tail
            $matches=[regex]::Matches([string]$text,'(?m)^Epoch:\s*\[(\d+)\]\s*\[\s*(\d+)/(\d+)\][^\r\n]*')
            if ($matches.Count) {
                $m=$matches[-1]; $e=[int]$m.Groups[1].Value; $i=[int]$m.Groups[2].Value; $n=[int]$m.Groups[3].Value
                if ($e -ge $start -and $e -lt $end -and $n -gt 0 -and $i -lt $n -and
                    ($null -eq $fraction -or $e -ge $fraction)) {
                    if (!$epochs.Count -and $e -eq $start) { $out.completed_epochs=[int]$start }
                    $out.epoch=$e+1; $out.iteration=$i+1; $out.iterations_per_epoch=$n
                    $fraction=$e+($i+1.0)/$n; $fresh=$true
                    $loss=[regex]::Match($m.Value,'\bloss:\s*([\d.eE+-]+)\s+\(([\d.eE+-]+)\)')
                    if ($loss.Success) {
                        $value=0.0
                        if ([double]::TryParse($loss.Groups[2].Value,[Globalization.NumberStyles]::Float,[Globalization.CultureInfo]::InvariantCulture,[ref]$value) -and [double]::IsFinite($value)) {
                            $out.loss=$value; $out.loss_basis='current_epoch_running_mean'
                        }
                    }
                }
            }
            if (!$fresh -and $epochs.Count -and $out.last_epoch_age_seconds -le 900) { $fresh=$true }
        }
    }
    if ($null -ne $fraction) {
        $out.progress_percent=[Math]::Round(100*($fraction-$start)/($end-$start),3)
        $out.progress_basis=if ($out.epoch) { 'completed_epochs_plus_logged_iterations' } else { 'completed_epochs_only' }
        $durations=@($epochs | ForEach-Object { $r=$_.record; if ($r.seconds -gt 0) { $r.seconds } elseif ($r.epoch_seconds -gt 0) { $r.epoch_seconds } } | Where-Object { Test-TxNumber $_ })
        if ($fresh -and $durations.Count) {
            $mean=($durations | Measure-Object -Average).Average
            $remaining=($end-$fraction)*$mean
            $out.eta_minutes=[Math]::Round($remaining/60,1)
            $out.estimated_finish_at=[datetime]::UtcNow.AddSeconds($remaining).ToString('o')
            $out.eta_basis='recent_completed_epoch_mean_training_only'
            $out.eta_samples=$durations.Count; $out.eta_epoch_seconds=[Math]::Round($mean,3)
            $out.eta_stability=if ($durations.Count -lt 3) { 'unstable_small_sample' } else { 'estimate' }
        }
    }
    return $out
}
function Get-TxScores([string]$Repo, $Source, $Fields) {
    $dir="$Repo/$($Source.relative)"; $root="$Repo/$($Source.root)"
    if ($Fields.status -notin @('completed','evaluating') -or (Get-TxExit "$dir/score") -ne 0) { return @{} }
    $path="$root/evaluations/$($Source.attempt)/report.json"
    if (![IO.File]::Exists($path)) { $path="$root/evaluation/report.json" }
    if ([IO.File]::GetLastWriteTimeUtc($path) -lt [IO.File]::GetLastWriteTimeUtc("$dir/request.json")) { return @{} }
    # Scoring reports embed bounded metric tables/export metadata and may exceed 64 KiB.
    $report=$null; $text=Read-TxText $path 1048576
    if ($text) { try { $report=ConvertFrom-Json -InputObject $text -AsHashtable } catch { return @{} } }
    if (!$report -or ($report.ContainsKey('exit_code') -and $report.exit_code -ne 0) -or !$report.results) { return @{} }
    $scores=@{}
    foreach ($name in @($report.results.Keys | Sort-Object | Select-Object -First 16)) {
        $v=$report.results[$name].metrics.'mAP50-95'
        if ((Test-TxLabel $name) -and (Test-TxNumber $v) -and $v -ge 0 -and $v -le 1) { $scores[$name]=[double]$v }
    }
    if ($scores.Count) { return @{ scores_map50_95=$scores; scores_basis='selected_attempt_report_fraction' } }
    return @{}
}
function Get-TxTask([string]$Repo, $Processes, $Remembered, $Tasks = @()) {
    $roots=@(Get-TxRoots $Repo); $active=@(); $unknown=@()
    $prefix=[IO.Path]::GetFullPath($Repo).Replace('\','/').TrimEnd('/')+'/'
    foreach ($p in $Processes) {
        $path=Get-TxLauncherPath $p
        if (!$path -or !$path.StartsWith($prefix,[StringComparison]::OrdinalIgnoreCase)) { continue }
        $a=Get-TxAttempt $p.CommandLine; $sources=@()
        foreach ($root in $roots) {
            foreach ($container in @('attempts','stages')) {
                $s=New-TxSource $Repo $root $container $a
                if ($s) { $sources += $s }
            }
        }
        if ($sources.Count -ne 1) { $unknown += $p; continue }
        $source=$sources[0]; $source.script=[IO.Path]::GetFileName($path)
        $names=@($(foreach ($task in $Tasks) {
            foreach ($action in $task.Actions) {
                $fake=@{Name='pwsh.exe';CommandLine='pwsh.exe '+$action.Arguments}
                if ((Get-TxLauncherPath $fake) -ieq $path -and (Get-TxAttempt $action.Arguments) -ceq $a -and (Test-TxLabel $task.TaskName)) { $task.TaskName }
            }
        }) | Select-Object -Unique)
        if ($names.Count -eq 1) { $source.task_name=$names[0] }
        $active += @{source=$source;process=$p}
    }
    if (!$active.Count -and $unknown.Count -eq 1 -and (Get-TxLauncher $unknown[0]) -eq 'run_mmd_serial_windows.ps1') {
        return Get-TxSerialTask $Repo $unknown[0] $Processes
    }
    # The legacy serial controller may own the actual attempt launcher as its child.
    if ($active.Count -eq 1 -and $unknown.Count -eq 1 -and (Get-TxLauncher $unknown[0]) -eq 'run_mmd_serial_windows.ps1') {
        $state=Read-TxJson "$Repo/runs/ops/r33-c1x-serial/state.json"
        $waiting=$state.stage -eq 'waiting-r33' -and $state.detail.attempt -ceq $active[0].source.attempt
        $c1=$state.stage -in @('c1-gpu-smoke-and-fit','c1-export','c1-score') -and $active[0].source.experiment -eq 'r34-x-full'
        if ($waiting -or $c1 -or $active[0].process.ParentProcessId -eq $unknown[0].ProcessId) { $unknown=@() }
    }
    if ($active.Count -gt 1 -or ($active.Count -and $unknown.Count)) { return @{fields=@{status='unknown';reason='multiple_workloads'}} }
    if ($unknown.Count) { return @{fields=@{status='unknown';reason='unattributed_launcher'}} }
    $selected=$null; $children=@(); $source=$null
    if ($active.Count) {
        $selected=$active[0]; $source=$selected.source
        $children=@(Get-TxDescendants $selected.process $Processes)
        $other=@($Processes | Where-Object {$_.Name -match '^python(w)?\.exe$' -and $_.ProcessId -notin $children.ProcessId})
        if ($other.Count) { return @{fields=@{status='unknown';reason='unattributed_python'}} }
    } else {
        if (@($Processes | Where-Object Name -Match '^python(w)?\.exe$').Count) { return @{fields=@{status='unknown';reason='unattributed_python'}} }
        if (@($Tasks | Where-Object { [string]$_.State -in @('Running','Queued','4','2') }).Count) {
            return @{fields=@{status='unknown';reason='scheduled_workload_without_launcher'}}
        }
        $candidates=@()
        foreach ($root in $roots) {
            $a=([string](Read-TxText "$($root.FullName)/current_attempt.txt" 128)).Trim()
            $s=New-TxSource $Repo $root 'attempts' $a
            if ($s) { $candidates += $s }
        }
        if ($Remembered -and $Remembered.relative -match '^runs/ops/([A-Za-z0-9_.-]+)/stages/(attempt-\d{8}T\d{9}Z-[0-9a-f]{8})$') {
            $root=$roots | Where-Object Name -EQ $Matches[1]
            if ($root) { $s=New-TxSource $Repo $root 'stages' $Matches[2]; if ($s) { $candidates += $s } }
        }
        $source=$candidates | Sort-Object {[IO.File]::GetLastWriteTimeUtc("$Repo/$($_.relative)/request.json")} -Descending | Select-Object -First 1
        if (!$source) { return Get-TxSerialTask $Repo $null $Processes }
        if ($Remembered.relative -ceq $source.relative -and (Test-TxLabel $Remembered.task_name)) { $source.task_name=$Remembered.task_name }
    }
    $dir="$Repo/$($source.relative)"; $exitCode=Get-TxExit $dir
    if (!$selected -and $null -ne $exitCode -and ([datetime]::UtcNow-[IO.File]::GetLastWriteTimeUtc("$dir/exit_code.txt")).TotalHours -gt 24) { return @{fields=@{status='idle'}} }
    $fields=@{status='unknown';experiment=$source.experiment;attempt=$source.attempt;task_name=$source.task_name;task_scope='selected_attempt'}
    $stage=Get-TxStage $dir (Read-TxJson "$dir/request.json")
    if ($stage.name) { $fields.stage=$stage.name }
    if ($null -ne $exitCode -and !$selected) { $fields.status=if ($exitCode -eq 0) {'completed'} else {'failed'}; $fields.exit_code=$exitCode }
    elseif (!$selected -or $null -ne $exitCode) { $fields.reason='missing_or_conflicting_execution_evidence' }
    elseif ($stage.reason) { $fields.reason=$stage.reason }
    else {
        $fields.status='running'
        if ($children.Count -and $stage.active) { $fields.status=Get-TxStageStatus $stage.name }
    }
    if ($fields.status -in @('training','inference','evaluating','completed','failed')) {
        if ($stage.name -ne 'smoke') {
            $progress=Get-TxProgress $Repo $source $stage.name ($fields.status -eq 'training')
            foreach ($key in $progress.Keys) { $fields[$key]=$progress[$key] }
        }
        $scores=Get-TxScores $Repo $source $fields
        foreach ($key in $scores.Keys) { $fields[$key]=$scores[$key] }
    }
    return @{fields=$fields;source=$source}
}
function Get-TxSerialTask([string]$Repo, $Launcher, $Processes) {
    $dir="$Repo/runs/ops/r33-c1x-serial"
    $request=Read-TxJson "$dir/request.json"; $state=Read-TxJson "$dir/state.json"
    if (!$request) { return @{fields=@{status='idle'}} }
    $exitCode=Get-TxExit $dir
    if (!$Launcher -and ($null -eq $exitCode -or ([datetime]::UtcNow-[IO.File]::GetLastWriteTimeUtc("$dir/exit_code.txt")).TotalHours -gt 24)) { return @{fields=@{status='idle'}} }
    $fields=@{status='unknown';experiment='r33-c1x-serial'}
    if (!$Launcher -and $null -ne $exitCode) { $fields.status=if ($exitCode -eq 0) {'completed'} else {'failed'}; $fields.exit_code=$exitCode }
    elseif ($Launcher -and $null -eq $exitCode) { $fields.status='running' }
    if (Test-TxLabel $state.stage) {
        $fields.stage=$state.stage
        if ($Launcher -and $null -eq $exitCode -and @(Get-TxDescendants $Launcher $Processes).Count) { $fields.status=Get-TxStageStatus $state.stage }
    }
    if ($fields.status -eq 'completed') {
        $a=Get-TxAttempt (Read-TxJson "$dir/c1-complete.json").score_attempt
        if ($a) {
            $s=@{root='runs/ops/r34-x-full';relative="runs/ops/r34-x-full/stages/$a";attempt=$a}
            $scores=Get-TxScores $Repo $s $fields
            foreach ($key in $scores.Keys) { $fields[$key]=$scores[$key] }
        }
    }
    return @{fields=$fields}
}
