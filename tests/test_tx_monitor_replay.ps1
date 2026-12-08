#Requires -Version 7.0
# Read-only real-asset replay. Writes only an isolated temp fixture, never the run tree.
param([Parameter(Mandatory)][string]$Repo,
      [Parameter(Mandatory)][string]$Experiment,
      [Parameter(Mandatory)][string]$Attempt)
$ErrorActionPreference='Stop'
. "$PSScriptRoot/../tools/tx_monitor/collector.ps1"
. "$PSScriptRoot/../tools/tx_monitor/mmd.ps1"
if (!(Test-TxLabel $Experiment) -or $Attempt -cne (Get-TxAttempt $Attempt)) { throw 'Invalid replay identity' }
$source="$Repo/runs/ops/$Experiment"; $actual="$source/attempts/$Attempt"
$root=Join-Path ([IO.Path]::GetTempPath()) ('tx-replay-'+[guid]::NewGuid().ToString('N'))
$run="$root/runs/ops/$Experiment"; $dir="$run/attempts/$Attempt"
function CopySmall($from,$to,[int]$limit=65536,[switch]$Tail) {
    $text=Read-TxText $from $limit -Tail:$Tail
    if ($null -eq $text) { throw "Missing/bounded-out replay asset: $from" }
    $null=New-Item -ItemType Directory -Path (Split-Path $to) -Force
    [IO.File]::WriteAllText($to,$text)
}
try {
    CopySmall "$actual/request.json" "$dir/request.json"
    [IO.File]::WriteAllText("$run/current_attempt.txt",$Attempt)
    CopySmall "$source/train/provenance.json" "$run/train/provenance.json"
    $launcher=@{Name='pwsh.exe';ProcessId=100;ParentProcessId=1;CommandLine="pwsh.exe -File `"$root/replay.ps1`" -Mode Run -Attempt $Attempt"}
    $child=@{Name='python.exe';ProcessId=101;ParentProcessId=100}
    $result=@()
    foreach ($stage in @('epoch1','epoch2','fit')) {
        CopySmall "$actual/$stage/stdout.log" "$dir/$stage/stdout.log" 32768 -Tail
        CopySmall "$actual/$stage/stderr.log" "$dir/$stage/stderr.log" 1024 -Tail
        # Fixture mtime is replay-time. It is not an assertion of historical live freshness.
        $f=(Get-TxTask $root @($launcher,$child) $null).fields
        if ($f.stage -cne $stage -or $f.status -ne 'training' -or $f.attempt -cne $Attempt) { throw "Failed real-stage replay: $stage" }
        $result+=@{stage=$stage;status=$f.status;epoch=$f.epoch;iteration=$f.iteration;completed_epochs=$f.completed_epochs;eta_samples=$f.eta_samples}
        if ($stage -ne 'fit') {
            CopySmall "$actual/$stage/exit_code.txt" "$dir/$stage/exit_code.txt" 64
            $p=Read-TxJson "$actual/$stage/process.json"
            if ((Get-TxExit "$dir/$stage") -ne 0 -or $p.Code -ne 0 -or !$p.CleanupOk) { throw 'Real stage did not complete cleanly' }
            $n=if ($stage -eq 'epoch1') {1} else {2}
            CopySmall ("$source/train/epoch-{0:000}.json" -f $n) ("$run/train/epoch-{0:000}.json" -f $n)
        }
    }
    @{verification='real_asset_stage_replay';attempt=$Attempt;stages=$result} | ConvertTo-Json -Depth 5 -Compress
} finally { if (Test-Path $root) { Remove-Item $root -Recurse -Force } }
