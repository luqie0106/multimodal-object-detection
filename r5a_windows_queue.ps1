# R5-A scheduling policy. Process, clock and health operations are supplied by the Windows launcher.

function Get-R5AFailure([long] $Code, [string] $EvidenceText) {
    $bits = $Code -band 4294967295L
    $hex = if ($bits -ge 2147483648L) { '0x{0:X8}' -f $bits } else { $null }
    $line = @($EvidenceText -split "\r?\n" | Where-Object {
        $_ -match 'R5A_SHARED_INPUT|WinError 1455|CUDA.*out of memory|OutOfMemoryError|CUDA.*driver|CUDA.*initialization|device-side assert|device.*lost|Fatal Python error|access violation|DLL load failed|[A-Za-z]+Error:'
    } | Select-Object -Last 8) -join "`n"
    $classification = if ($Code -eq 0) { 'SUCCESS' }
    elseif ($Code -eq 75) { 'INTERRUPTED' }
    elseif ($Code -eq 79) { 'CHECKPOINT_INVALID' }
    elseif ($EvidenceText -match 'R5A_SHARED_INPUT:|ModuleNotFoundError:|No module named |ImportError:.*DLL load failed') { 'SHARED_INPUT' }
    elseif ($Code -eq 1455 -or $hex -eq '0xC000012D' -or $EvidenceText -match 'WinError\s+1455|paging file is too small') { 'COMMIT_EXHAUSTED' }
    elseif ($hex -eq '0xC0000135' -or $hex -eq '0xC000007B') { 'SHARED_INPUT' }
    elseif ($hex -or $EvidenceText -match 'Fatal Python error|Windows fatal exception|access violation|0xC0000005') { 'NATIVE_CRASH' }
    elseif ($Code -eq 76 -or $EvidenceText -match 'CUDA.{0,60}out of memory|torch(?:\.cuda)?\.OutOfMemoryError') { 'CUDA_OOM' }
    elseif ($EvidenceText -match 'CUDA is unavailable|CUDA driver|CUDA initialization|device-side assert|CUDA-capable device|CUDA.*device.*lost') { 'GPU_UNAVAILABLE' }
    else { 'PYTHON_ERROR' }
    if (!$line) { $line = "Child process exit $Code" }
    return @{ Classification = $classification; Evidence = $line; NtStatus = $hex }
}

function Publish-R5AQueue($Rows, $Order, $Publish, $Reason) {
    & $Publish @{
        Experiments = $Rows
        RemainingQueue = @($Order | Where-Object { $Rows[$_].State -eq 'PENDING' })
        Reason = $Reason
    }
}

function Invoke-R5AQueue {
    param(
        [string[]] $Experiments, [System.Collections.IDictionary] $Estimates,
        [scriptblock] $Run, [scriptblock] $Health, [scriptblock] $Inspect,
        [scriptblock] $ShouldStop, [scriptblock] $Clock, [scriptblock] $Publish,
        [ValidateRange(1, 10000)][int] $ExpectedEpochs = 60
    )
    $rows = [ordered]@{}
    foreach ($id in $Experiments) {
        $rows[$id] = @{
            Id = $id; State = 'PENDING'; StartedUtc = $null; EndedUtc = $null
            RecoveryCount = 0; Attempts = @(); Reason = ''; Checkpoint = $null
        }
    }
    $code = 0
    $reason = ''
    Publish-R5AQueue $rows $Experiments $Publish $reason
    foreach ($id in $Experiments) {
        $row = $rows[$id]
        if (& $ShouldStop) { $code = 75; $reason = 'User stop before next experiment'; break }
        $row.StartedUtc = (& $Clock)
        $checkpoint = $null
        for ($attempt = 0; $attempt -le 1; $attempt++) {
            $row.State = if ($attempt) { 'RECOVERING' } else { 'RUNNING' }
            $row.RecoveryCount = $attempt
            Publish-R5AQueue $rows $Experiments $Publish ''
            $started = (& $Clock)
            try { $result = & $Run $id $attempt $checkpoint }
            catch { $row.State = 'FAILED'; $code = 80; $reason = $_.Exception.Message; break }
            $failure = Get-R5AFailure $result.Code $result.EvidenceText
            if ($result.Code -eq 0 -and !$result.Complete) {
                $failure.Classification = 'INCOMPLETE'
                $failure.Evidence = "Zero exit without a matching ${ExpectedEpochs}-epoch completion marker"
            }
            $record = @{
                Number = $attempt + 1; StartedUtc = $started; EndedUtc = (& $Clock)
                Code = $result.Code; NtStatus = $failure.NtStatus; Classification = $failure.Classification
                Evidence = $failure.Evidence; LogDir = $result.LogDir; CleanupOk = $result.CleanupOk
                FailedEpoch = $result.FailedEpoch; Health = $null
                RollingEpochSeconds = $result.RollingEpochSeconds
            }
            $row.Attempts += $record
            if (!$result.CleanupOk) {
                $row.State = 'FAILED'; $code = 80; $reason = 'Owned process tree did not exit'; break
            }
            if ($failure.Classification -eq 'SUCCESS') {
                $row.State = 'SUCCESS'
                if ($id -eq 'A0' -and $Estimates.Contains('A5') -and $result.RollingEpochSeconds -gt 0) {
                    $Estimates['A5'] = $result.RollingEpochSeconds / 60
                }
                break
            }
            if ((& $ShouldStop) -or $failure.Classification -eq 'INTERRUPTED') {
                $row.State = 'INTERRUPTED'
                $code = 75
                $reason = 'User stop'
                break
            }
            $row.State = 'FAILED'
            $row.Reason = $failure.Classification
            if ($failure.Classification -eq 'SHARED_INPUT') { $code = 80; $reason = $failure.Evidence; break }

            try { $record.Health = & $Health $id $failure }
            catch { $code = 80; $reason = $_.Exception.Message; break }
            if (& $ShouldStop) { $code = 75; $reason = 'User stop during health check'; break }
            if (!$record.Health.Ok) { $code = 80; $reason = $record.Health.Reason; break }
            if ($attempt -or $failure.Classification -notin @('CUDA_OOM', 'COMMIT_EXHAUSTED', 'NATIVE_CRASH', 'GPU_UNAVAILABLE')) { break }

            try { $inspection = & $Inspect $id $attempt }
            catch { $code = 80; $reason = $_.Exception.Message; break }
            $row.Checkpoint = $inspection
            if (!$inspection.Valid -or $inspection.CompletedEpochs -lt 1 -or $inspection.CompletedEpochs -ge $ExpectedEpochs) {
                $row.Reason = 'No resumable checkpoint: ' + $inspection.Reason
                break
            }
            if (& $ShouldStop) { $code = 75; $reason = 'User stop before recovery'; break }
            $checkpoint = $inspection.Path
        }
        $row.EndedUtc = (& $Clock)
        if ($reason) {
            $row.Reason = $reason
            if ($code -eq 75 -and $row.State -ne 'SUCCESS') { $row.State = 'INTERRUPTED' }
        }
        elseif ($row.State -eq 'SUCCESS') { $row.Reason = '' }
        Publish-R5AQueue $rows $Experiments $Publish $row.Reason
        if ($code -ne 0) { break }
    }
    if ($code -eq 0) {
        if (@($rows.Values | Where-Object State -eq 'FAILED').Count) { $code = 1 }
    }
    if (!$reason) {
        $reason = switch ($code) { 0 { 'All scheduled experiments succeeded' } 1 { 'Queue finished with local failures' } }
    }
    foreach ($id in $Experiments) {
        if ($rows[$id].State -eq 'PENDING' -and $code -in @(75, 80)) {
            $rows[$id].State = 'SKIPPED'
            $rows[$id].Reason = $reason
        }
    }
    Publish-R5AQueue $rows $Experiments $Publish $reason
    return @{ Code = $code; Reason = $reason; Experiments = $rows }
}
