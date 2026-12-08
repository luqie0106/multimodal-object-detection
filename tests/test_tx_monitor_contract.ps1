#Requires -Version 7.0
# Synthetic contract replay only; no GPU, process launches or scheduled-task changes.
$ErrorActionPreference='Stop'
. "$PSScriptRoot/../tools/tx_monitor/collector.ps1"
. "$PSScriptRoot/../tools/tx_monitor/mmd.ps1"
$root=Join-Path ([IO.Path]::GetTempPath()) ('tx-contract-'+[guid]::NewGuid().ToString('N'))
$attempt='attempt-20261203T130404552Z-332c15d5'
$run='runs/ops/future-crop-experiment'; $dir="$run/attempts/$attempt"
function Save($path,$value) {
    $null=New-Item -ItemType Directory -Path (Split-Path "$root/$path") -Force
    [IO.File]::WriteAllText("$root/$path",$value)
}
function Json($path,$value) { Save $path (ConvertTo-Json -InputObject $value -Depth 10) }
function Assert($condition,$label) { if (!$condition) { throw "FAIL: $label" } }
function Stage($name) { Save "$dir/$name/stdout.log" ''; Save "$dir/$name/stderr.log" '' }
$launcher=@{Name='pwsh.exe';ProcessId=100;ParentProcessId=1;CommandLine="pwsh.exe -File `"$root/future_launcher.ps1`" -Mode Run -Attempt $attempt"}
$child=@{Name='python.exe';ProcessId=101;ParentProcessId=100;CommandLine='opaque bootstrap'}
$tasks=@(@{TaskName='MMD-Future-Crop';Actions=@(@{Arguments="-File `"$root/future_launcher.ps1`" -Mode Run -Attempt $attempt"})})
function Sample { return (Get-TxTask $root @($launcher,$child) $null $tasks).fields }
try {
    Json "$dir/request.json" @{attempt=$attempt;resume=$false}
    Save "$run/current_attempt.txt" $attempt
    Json "$run/train/provenance.json" @{identity=@{recipe=@{epochs=100}}}
    Stage 'smoke'
    $f=Sample
    Assert ($f.status -eq 'training' -and !$f.ContainsKey('progress_percent')) 'smoke not formal progress'
    Save "$dir/smoke/exit_code.txt" '0'
    Stage 'epoch1'
    Save "$dir/epoch1/stdout.log" "Epoch: [0] [100/700] eta: 0:09:09 loss: 73.3784 (73.2298)`n"
    $f=Sample
    Assert ($f.task_name -eq 'MMD-Future-Crop' -and $f.attempt -eq $attempt -and $f.stage -eq 'epoch1') 'generic launcher task identity'
    Assert ($f.epoch -eq 1 -and $f.iteration -eq 101 -and !$f.ContainsKey('eta_minutes')) 'epoch1 log without completed record'
    $e1=@{epoch=1;seconds=567.7190200999612;train=@{loss=72.9164070892334};optimizer_steps=82;ema_updates=82;counters=@{boundary_attempts=88;optimizer_updates=82;amp_skips=6;ema_updates=82}}
    Json "$run/train/epoch-001.json" $e1
    Save "$dir/epoch1/exit_code.txt" '0'
    Stage 'epoch2'
    Save "$dir/epoch2/stdout.log" "Epoch: [1] [0/700] loss: 65.6169 (65.6169)`n"
    $f=Sample
    Assert ($f.stage -eq 'epoch2' -and $f.completed_epochs -eq 1 -and $f.epoch -eq 2) 'epoch1 to epoch2'
    Assert ($f.eta_samples -eq 1 -and $f.eta_stability -eq 'unstable_small_sample' -and $f.eta_minutes -gt 900) 'one completed epoch sufficient for qualified ETA'
    Assert ($f.loss -eq 65.6169 -and $f.last_epoch_loss -eq $e1.train.loss) 'loss bases distinct'
    Assert ($f.optimizer_steps -eq 82 -and $f.amp_skips -eq 6 -and $f.ema_updates -eq 82 -and $f.amp_skip_ratio -eq 0.068182 -and $f.counters_epoch -eq 1) 'completed-epoch cumulative AMP counters'
    $e2=@{epoch=2;seconds=568.5911943999818;train=@{loss=66.07861781086241};optimizer_steps=170;ema_updates=170;counters=@{boundary_attempts=176;optimizer_updates=170;amp_skips=6;ema_updates=170}}
    Json "$run/train/epoch-002.json" $e2
    Save "$dir/epoch2/exit_code.txt" '0'
    Stage 'fit'
    Save "$dir/fit/stdout.log" "Epoch: [2] [100/700] loss: 58.5365 (60.4114)`n"
    $f=Sample
    Assert ($f.stage -eq 'fit' -and $f.epoch -eq 3 -and $f.completed_epochs -eq 2 -and $f.eta_samples -eq 2) 'epoch2 to fit'
    Assert ($f.optimizer_steps -eq 170 -and $f.amp_skip_ratio -eq 0.034091) 'counter remains completed epoch, no iteration inference'
    $e2.counters.amp_skips=999; Json "$run/train/epoch-002.json" $e2
    Assert (!(Sample).ContainsKey('amp_skips')) 'inconsistent counters rejected'
    $e2.counters.amp_skips=6; Json "$run/train/epoch-002.json" $e2
    [IO.File]::SetLastWriteTimeUtc("$root/$dir/fit/stdout.log",[datetime]::UtcNow.AddHours(-1))
    $f=Sample
    Assert ($f.progress_freshness -eq 'stale' -and !$f.ContainsKey('epoch') -and !$f.ContainsKey('loss') -and !$f.ContainsKey('eta_minutes') -and $f.completed_epochs -eq 2) 'stale log cannot supply live values'
    # New attempt / shared train directory must not reuse old records.
    [IO.File]::SetLastWriteTimeUtc("$root/$run/train/epoch-001.json",[datetime]::UtcNow.AddDays(-1))
    [IO.File]::SetLastWriteTimeUtc("$root/$run/train/epoch-002.json",[datetime]::UtcNow.AddDays(-1))
    Assert (!(Sample).ContainsKey('completed_epochs')) 'old records not borrowed by new attempt'
    Json "$run/train/epoch-002.json" $e2
    Save "$dir/fit/exit_code.txt" '0'
    foreach ($s in @('export','score')) {
        Stage $s
        $f=Sample
        Assert ($f.stage -eq $s -and $f.status -eq @{export='inference';score='evaluating'}[$s] -and !$f.ContainsKey('eta_minutes')) "post-training $s"
        Save "$dir/$s/exit_code.txt" '0'
    }
    Json "$run/evaluations/$attempt/report.json" @{results=@{single_raw=@{metrics=@{'mAP50-95'=0.54}};add4=@{metrics=@{'mAP50-95'=0.60}}}}
    Save "$dir/exit_code.txt" '0'
    $f=(Get-TxTask $root @() $null $tasks).fields
    Assert ($f.status -eq 'completed' -and $f.scores_map50_95.add4 -eq 0.60) 'successful report without optional exit_code property'
    Assert ((Sample).status -eq 'unknown') 'exit plus live process conflict'
    Save "$dir/exit_code.txt" '80'
    $f=(Get-TxTask $root @() $null).fields
    Assert ($f.status -eq 'failed' -and !$f.ContainsKey('scores_map50_95')) 'failure cannot publish success scores'
    [IO.File]::SetLastWriteTimeUtc("$root/$dir/exit_code.txt",[datetime]::UtcNow.AddDays(-2))
    Assert ((Get-TxTask $root @() $null).fields.status -eq 'idle') 'expired terminal task'
    Assert ((Get-TxTask $root @() $null @(@{State='Running'})).fields.reason -eq 'scheduled_workload_without_launcher') 'live scheduled task must not fall back to terminal history'
    Save "$run/current_attempt.txt" 'attempt-20261203T150000000Z-12345678'
    Assert ((Sample).status -eq 'unknown' -and !(Sample).ContainsKey('experiment')) 'pointer conflict masks identity'
    Save "$run/current_attempt.txt" $attempt
    $foreign=$child.Clone();$foreign.ProcessId=500;$foreign.ParentProcessId=999
    Assert ((Get-TxTask $root @($launcher,$child,$foreign) $null).fields.reason -eq 'unattributed_python') 'unattributed workload prevents attribution'
    Remove-Item "$root/$dir/exit_code.txt"
    Stage 'fit';Stage 'export'
    Remove-Item "$root/$dir/fit/exit_code.txt","$root/$dir/export/exit_code.txt"
    Assert ((Sample).reason -eq 'ambiguous_stage') 'multiple unfinished stages are unknown'
    # Tail compatibility discovers start from the restore receipt, no R-number dispatch.
    Remove-Item "$root/$run/train/provenance.json"
    Json "$run/train/restore-093.json" @{epoch=93;identity=@{recipe=@{endpoint_epoch=100}}}
    $source=@{root=$run;relative=$dir;attempt=$attempt}
    Json "$run/train/epoch-094.json" @{epoch=94;epoch_seconds=600;train=@{loss=30};optimizer_steps=8200;ema_updates=8272}
    Save "$dir/fit/stdout.log" "Epoch: [94] [0/700] loss: 29.0 (29.0)`n"
    $f=Get-TxProgress $root $source 'fit'
    Assert ($f.start_epoch -eq 94 -and $f.total_epochs -eq 100 -and $f.progress_percent -lt 15 -and !$f.ContainsKey('amp_skips')) 'R33 tail and historical EMA semantics'
    $serial=@{Name='pwsh.exe';ProcessId=80;ParentProcessId=1;CommandLine="pwsh.exe -File `"$root/run_mmd_serial_windows.ps1`" -Mode Run"}
    Json 'runs/ops/r33-c1x-serial/request.json' @{authorized=$true}
    Json 'runs/ops/r33-c1x-serial/state.json' @{stage='r33-110-fit'}
    $serialChild=$child.Clone();$serialChild.ParentProcessId=80
    Assert ((Get-TxTask $root @($serial,$serialChild) $null).fields.status -eq 'training') 'legacy serial extension status'
    # Controller waits on an independently scheduled attempt, not its process descendant.
    Json 'runs/ops/r33-c1x-serial/state.json' @{stage='waiting-r33';detail=@{attempt=$attempt}}
    Save "$dir/export/exit_code.txt" '0'
    Assert ((Get-TxTask $root @($serial,$launcher,$child) $null).fields.status -eq 'training') 'serial waiting controller does not create false multiple-workload conflict'
    Save "$dir/fit/exit_code.txt" '0'
    Stage 'future-phase'
    Assert ((Sample).status -eq 'running' -and (Sample).stage -eq 'future-phase') 'unknown phase is not guessed to be training'
    Save "$dir/future-phase/exit_code.txt" '0'
    Remove-Item "$root/$dir/fit/exit_code.txt"
    Json "$dir/request.json" @{attempt=$attempt;monitor=@{schema='tx-monitor-v1';start_epoch=93;total_epochs=100}}
    Json "$run/train/epoch-094.json" @{epoch=94;epoch_seconds=600;train=@{loss=30}}
    $f=Sample
    Assert ($f.start_epoch -eq 94 -and $f.completed_epochs -eq 94) 'minimal optional schedule contract'
    $remembered=@{relative=$dir;attempt=$attempt;root=$run;task_name='MMD-Old'}
    $new='attempt-20261203T170000000Z-87654321'
    Save "$run/current_attempt.txt" $new
    Json "$run/attempts/$new/request.json" @{attempt=$new}
    $f=(Get-TxTask $root @() $remembered).fields
    Assert ($f.attempt -eq $new -and $f.status -eq 'unknown' -and !$f.ContainsKey('completed_epochs')) 'new incomplete request supersedes remembered old task'
    'PASS: generic identity, epoch1/epoch2/fit, post-training stages, counters, ETA and stale/conflicting evidence'
} finally { Remove-Item $root -Recurse -Force }
