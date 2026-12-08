# GPU-free acceptance tests for r5a_windows_queue.ps1.
# Run on Windows PowerShell 7: pwsh -NoProfile -File tests/test_r5a_windows_queue.ps1
$ErrorActionPreference = 'Stop'
. (Join-Path (Split-Path $PSScriptRoot -Parent) 'r5a_windows_queue.ps1')

function Assert([bool] $Condition, [string] $Message) {
    if (!$Condition) { throw "ASSERTION FAILED: $Message" }
}

function Invoke-Scenario {
    param(
        [string[]] $Ids = @('A1'),
        [double] $Hours = 1.0,
        [scriptblock] $Run,
        [scriptblock] $Health = { param($id,$failure) @{ Ok = $true; Reason = 'healthy' } },
        [scriptblock] $Inspect = { param($id,$attempt) @{ Valid = $false; CompletedEpochs = 0; Path = ''; Reason = 'no checkpoint' } },
        [scriptblock] $ShouldStop = { $false },
        [scriptblock] $Clock = { 1000L },
        [scriptblock] $Publish = { param($snapshot) },
        [int] $ExpectedEpochs = 60
    )
    $estimates = @{}
    foreach ($id in $Ids) { $estimates[$id] = $Hours }
    Invoke-R5AQueue -Experiments $Ids -Estimates $estimates `
        -Run $Run -Health $Health -Inspect $Inspect `
        -ShouldStop $ShouldStop -Clock $Clock -Publish $Publish -ExpectedEpochs $ExpectedEpochs
}

# Classification depends on actual exit status and captured evidence. Unknown
# NTSTATUS crashes remain native crashes; they are not inferred to be CUDA OOM.
$f = Get-R5AFailure -Code 0 -EvidenceText 'training complete'
Assert ($f.Classification -eq 'SUCCESS') 'zero exit should be successful'
$f = Get-R5AFailure -Code 2 -EvidenceText 'ValueError: invalid model configuration'
Assert ($f.Classification -eq 'PYTHON_ERROR') 'ordinary nonzero Python exit classification'
$f = Get-R5AFailure -Code 1 -EvidenceText 'torch.cuda.OutOfMemoryError: CUDA out of memory'
Assert ($f.Classification -eq 'CUDA_OOM') 'CUDA OOM evidence classification'
$f = Get-R5AFailure -Code -1073741819 -EvidenceText ''
Assert ($f.Classification -eq 'NATIVE_CRASH' -and $f.NtStatus -eq '0xC0000005') 'native NTSTATUS capture'
$f = Get-R5AFailure -Code 1 -EvidenceText 'OSError: [WinError 1455] The paging file is too small'
Assert ($f.Classification -eq 'COMMIT_EXHAUSTED') 'WinError 1455 classification'

# A child process can disappear at the native layer; retain its NTSTATUS and
# continue the queue if cleanup and health checks pass.
$script:calls = [System.Collections.Generic.List[object]]::new()
$r = Invoke-Scenario -Ids @('A1','A5') -Run {
    param($id,$attempt,$checkpoint) $script:calls.Add($id)
    if ($id -eq 'A1') { @{ Code=-1073741819; EvidenceText=''; Complete=$false; CleanupOk=$true; LogDir='native-crash' } }
    else { @{ Code=0; EvidenceText='epochs=60'; Complete=$true; CleanupOk=$true; LogDir='A5' } }
} -Inspect { param($id,$attempt) @{ Valid=$false; CompletedEpochs=0; Path=''; Reason='crash before checkpoint' } }
Assert ($r.Code -eq 1 -and $r.Experiments.A1.Attempts[0].NtStatus -eq '0xC0000005') 'native failure evidence persisted'
Assert ($r.Experiments.A5.State -eq 'SUCCESS' -and $script:calls.Count -eq 2) 'native child crash should not terminate queue'

# Commit exhaustion (including WinError 1455) is handled as a local failure.
$r = Invoke-Scenario -Ids @('A1','A5') -Run {
    param($id,$attempt,$checkpoint)
    if ($id -eq 'A1') { @{ Code=1; EvidenceText='WinError 1455: paging file is too small'; Complete=$false; CleanupOk=$true } }
    else { @{ Code=0; EvidenceText='epochs=60'; Complete=$true; CleanupOk=$true } }
} -Inspect { param($id,$attempt) @{ Valid=$false; CompletedEpochs=0; Path=''; Reason='none' } }
Assert ($r.Experiments.A1.Attempts[0].Classification -eq 'COMMIT_EXHAUSTED' -and $r.Experiments.A5.State -eq 'SUCCESS') 'commit failure remains local and classified'

# Normal complete success.
$script:calls = [System.Collections.Generic.List[object]]::new()
$r = Invoke-Scenario -Run { param($id,$attempt,$checkpoint) $script:calls.Add(@($id,$attempt,$checkpoint)); @{ Code=0; EvidenceText='epochs=60'; Complete=$true; CleanupOk=$true; LogDir='fixture' } }
Assert ($r.Code -eq 0 -and $r.Experiments.A1.State -eq 'SUCCESS') 'normal success state/code'

# An unrecoverable local failure retains classification and allows next model.
$script:calls = [System.Collections.Generic.List[object]]::new()
$r = Invoke-Scenario -Ids @('A1','A5') -Run {
    param($id,$attempt,$checkpoint) $script:calls.Add(@($id,$attempt,$checkpoint))
    if ($id -eq 'A1') { @{ Code=2; EvidenceText='ValueError: model-specific error'; Complete=$false; CleanupOk=$true; LogDir='A1' } }
    else { @{ Code=0; EvidenceText='epochs=60'; Complete=$true; CleanupOk=$true; LogDir='A5' } }
}
Assert ($r.Code -eq 1 -and $r.Experiments.A1.State -eq 'FAILED' -and $r.Experiments.A5.State -eq 'SUCCESS') 'local failure should not cancel next experiment'
Assert ($script:calls.Count -eq 2) 'next experiment should launch exactly once'

# Recover once from OOM using valid checkpoint, then mark successful.
$script:calls = [System.Collections.Generic.List[object]]::new()
$r = Invoke-Scenario -Run {
    param($id,$attempt,$checkpoint) $script:calls.Add(@($id,$attempt,$checkpoint))
    if ($attempt -eq 0) { @{ Code=1; EvidenceText='CUDA out of memory'; Complete=$false; CleanupOk=$true; LogDir='attempt0' } }
    else { @{ Code=0; EvidenceText='epochs=60'; Complete=$true; CleanupOk=$true; LogDir='attempt1' } }
} -Inspect { param($id,$attempt) @{ Valid=$true; CompletedEpochs=10; Path='last.pt'; Reason='valid full-state checkpoint' } }
Assert ($r.Code -eq 0 -and $r.Experiments.A1.State -eq 'SUCCESS') 'valid checkpoint recovery success'
Assert ($script:calls.Count -eq 2 -and $script:calls[1][1] -eq 1 -and $script:calls[1][2] -eq 'last.pt') 'recovery uses checkpoint exactly once'
Assert ($r.Experiments.A1.RecoveryCount -eq 1) 'recovery count should be one'

# R7-style longer schedules keep the same recovery rule, with a parameterized
# completion bound rather than the historical 60-epoch default.
$r = Invoke-Scenario -ExpectedEpochs 150 -Run {
    param($id,$attempt,$checkpoint) @{ Code=0; EvidenceText='training complete'; Complete=$false; CleanupOk=$true }
}
Assert ($r.Code -eq 1 -and $r.Experiments.A1.Attempts[0].Evidence -like '*150-epoch*') 'completion evidence uses configured schedule length'
$r = Invoke-Scenario -ExpectedEpochs 150 -Run {
    param($id,$attempt,$checkpoint)
    if ($attempt -eq 0) { return @{ Code=76; EvidenceText='CUDA out of memory'; Complete=$false; CleanupOk=$true } }
    if ($checkpoint -ne 'last.pt') { throw 'expected the saved checkpoint' }
    @{ Code=0; EvidenceText='training complete'; Complete=$true; CleanupOk=$true }
} -Inspect { param($id,$attempt) @{ Valid=$true; CompletedEpochs=61; Path='last.pt'; Reason='checkpoint valid' } }
Assert ($r.Code -eq 0 -and $r.Experiments.A1.RecoveryCount -eq 1) '150-epoch schedule resumes a valid epoch 61 checkpoint'

# Invalid checkpoint means fail-and-skip; no implicit fresh restart.
$script:calls = [System.Collections.Generic.List[object]]::new()
$r = Invoke-Scenario -Ids @('A1','A5') -Run {
    param($id,$attempt,$checkpoint) $script:calls.Add(@($id,$attempt,$checkpoint))
    if ($id -eq 'A1') { @{ Code=1; EvidenceText='CUDA out of memory'; Complete=$false; CleanupOk=$true; LogDir='A1' } }
    else { @{ Code=0; EvidenceText='epochs=60'; Complete=$true; CleanupOk=$true; LogDir='A5' } }
} -Inspect { param($id,$attempt) @{ Valid=$false; CompletedEpochs=0; Path=''; Reason='corrupt or mismatched' } }
Assert ($r.Code -eq 1 -and $r.Experiments.A1.State -eq 'FAILED' -and $r.Experiments.A5.State -eq 'SUCCESS') 'invalid checkpoint skips to next experiment'
Assert ($script:calls.Count -eq 2 -and $script:calls[1][0] -eq 'A5') 'invalid checkpoint must not restart A1'

# A second failure after one recovery must not trigger a third run.
$script:calls = [System.Collections.Generic.List[object]]::new()
$r = Invoke-Scenario -Ids @('A1','A5') -Run {
    param($id,$attempt,$checkpoint) $script:calls.Add(@($id,$attempt,$checkpoint))
    if ($id -eq 'A5') { @{ Code=0; EvidenceText='epochs=60'; Complete=$true; CleanupOk=$true; LogDir='A5' } }
    elseif ($attempt -eq 1) { @{ Code=-1073741819; EvidenceText='CUDA out of memory'; Complete=$false; CleanupOk=$true; LogDir="A1-$attempt" } }
    else { @{ Code=1; EvidenceText='CUDA out of memory'; Complete=$false; CleanupOk=$true; LogDir="A1-$attempt" } }
} -Inspect { param($id,$attempt) @{ Valid=$true; CompletedEpochs=10; Path='last.pt'; Reason='valid' } }
Assert ($r.Code -eq 1 -and $r.Experiments.A1.State -eq 'FAILED' -and $r.Experiments.A5.State -eq 'SUCCESS') 'failed recovery remains local'
Assert ($script:calls.Count -eq 3 -and $r.Experiments.A1.Attempts.Count -eq 2) 'at most one recovery'
Assert ($r.Experiments.A1.Attempts[1].Classification -eq 'NATIVE_CRASH') 'native exit takes precedence over prior OOM log'
Assert ($r.Experiments.A1.Attempts[0].Classification -eq 'CUDA_OOM') 'initial failure is classified as CUDA OOM'
$recoveryAttempt = $r.Experiments.A1.Attempts[1]
Assert ($recoveryAttempt.Code -eq -1073741819 -and $recoveryAttempt.NtStatus -eq '0xC0000005') 'recovery preserves raw native exit and NTSTATUS'
Assert ($recoveryAttempt.Evidence -ceq 'CUDA out of memory') 'recovery preserves the OOM evidence'

# GPU health failure is global and prevents later experiment launch.
$script:calls = [System.Collections.Generic.List[object]]::new()
$r = Invoke-Scenario -Ids @('A1','A5') -Run {
    param($id,$attempt,$checkpoint) $script:calls.Add($id); @{ Code=1; EvidenceText='CUDA out of memory'; Complete=$false; CleanupOk=$true }
} -Health { param($id,$failure) @{ Ok=$false; Reason='GPU query failed' } }
Assert ($r.Code -eq 80 -and $r.Experiments.A5.State -eq 'SKIPPED' -and $script:calls.Count -eq 1) 'unhealthy GPU stops queue'

# Estimated duration is reported for planning only; it must not skip work.
$script:calls = [System.Collections.Generic.List[object]]::new()
$r = Invoke-Scenario -Ids @('A1','A5') -Hours 20 -Run {
    param($id,$attempt,$checkpoint) $script:calls.Add($id); @{ Code=0; EvidenceText='epochs=60'; Complete=$true; CleanupOk=$true }
}
Assert ($r.Code -eq 0 -and $r.Experiments.A1.State -eq 'SUCCESS' -and $r.Experiments.A5.State -eq 'SUCCESS' -and $script:calls.Count -eq 2) 'long estimates must not skip experiments'

# User stop prevents the next child process from starting.
$script:calls = [System.Collections.Generic.List[object]]::new()
$r = Invoke-Scenario -Ids @('A1','A5') -Run {
    param($id,$attempt,$checkpoint) $script:calls.Add($id); @{ Code=0; EvidenceText='epochs=60'; Complete=$true; CleanupOk=$true }
} -ShouldStop { $true }
Assert ($r.Code -eq 75 -and $r.Experiments.A5.State -eq 'SKIPPED' -and $script:calls.Count -eq 0) 'user stop prevents launch'

$r = Invoke-Scenario -Ids @('A1','A5') -Run {
    param($id,$attempt,$checkpoint)
    @{ Code=75; EvidenceText='user stop marker'; Complete=$false; CleanupOk=$true }
} -Health { throw 'A stopped experiment must not start recovery.' }
Assert ($r.Code -eq 75 -and $r.Experiments.A1.State -eq 'INTERRUPTED' -and
        $r.Experiments.A5.State -eq 'SKIPPED') 'running user stop prevents recovery and next launch'

$r = Invoke-Scenario -Ids @('A1','A5') -Run {
    param($id,$attempt,$checkpoint)
    @{ Code=1; EvidenceText='R5A_SHARED_INPUT: missing dataset'; Complete=$false; CleanupOk=$true }
} -Health { throw 'A shared input error is already a global stop.' }
Assert ($r.Code -eq 80 -and $r.Experiments.A5.State -eq 'SKIPPED') 'shared input issue stops the queue'
Assert ($r.Reason -ceq 'R5A_SHARED_INPUT: missing dataset') 'shared input stop preserves its cause without running the health callback'

Write-Output 'R5-A Windows queue GPU-free acceptance tests passed.'
