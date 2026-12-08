# R5-A Windows process isolation and bounded resource checks.

function Initialize-R5AJobObjectType {
    if ('R5A.NativeJob' -as [type]) { return }
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
namespace R5A {
  public static class NativeJob {
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    public static extern IntPtr CreateJobObject(IntPtr attrs, string name);
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool SetInformationJobObject(IntPtr job, int infoClass, ref ExtendedLimitInfo info, uint length);
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern IntPtr OpenProcess(uint access, bool inherit, uint pid);
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool TerminateProcess(IntPtr process, uint code);
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool TerminateJobObject(IntPtr job, uint code);
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool QueryInformationJobObject(IntPtr job, int infoClass, out BasicAccountingInfo info, uint length, out uint returned);
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool CloseHandle(IntPtr handle);
    [StructLayout(LayoutKind.Sequential)] public struct BasicLimitInfo {
      public long PerProcessUserTimeLimit, PerJobUserTimeLimit; public uint LimitFlags;
      public UIntPtr MinimumWorkingSetSize, MaximumWorkingSetSize; public uint ActiveProcessLimit;
      public UIntPtr Affinity; public uint PriorityClass, SchedulingClass;
    }
    [StructLayout(LayoutKind.Sequential)] public struct IoCounters { public ulong ReadOperationCount, WriteOperationCount, OtherOperationCount, ReadTransferCount, WriteTransferCount, OtherTransferCount; }
    [StructLayout(LayoutKind.Sequential)] public struct BasicAccountingInfo {
      public long TotalUserTime, TotalKernelTime, ThisPeriodTotalUserTime, ThisPeriodTotalKernelTime;
      public uint TotalPageFaultCount, TotalProcesses, ActiveProcesses, TotalTerminatedProcesses;
    }
    [StructLayout(LayoutKind.Sequential)] public struct ExtendedLimitInfo {
      public BasicLimitInfo BasicLimitInformation; public IoCounters IoInfo;
      public UIntPtr ProcessMemoryLimit, JobMemoryLimit, PeakProcessMemoryUsed, PeakJobMemoryUsed;
    }
  }
}
'@
}

function ConvertTo-R5AWindowsArgument([string]$Value) {
    # CommandLineToArgvW-compatible escaping for ProcessStartInfo.Arguments.
    $v = [string]$Value
    $builder = [Text.StringBuilder]::new('"')
    $slashes = 0
    foreach ($char in $v.ToCharArray()) {
        if ($char -eq '\') { $slashes++; continue }
        if ($char -eq '"') {
            [void]$builder.Append(('\' * (2 * $slashes + 1))).Append('"')
            $slashes = 0
            continue
        }
        if ($slashes) { [void]$builder.Append(('\' * $slashes)); $slashes = 0 }
        [void]$builder.Append($char)
    }
    if ($slashes) { [void]$builder.Append(('\' * (2 * $slashes))) }
    [void]$builder.Append('"')
    return $builder.ToString()
}

function Invoke-R5AChildProcess {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$PythonPath,
        [Parameter(Mandatory)][string[]]$PythonArgs,
        [Parameter(Mandatory)][string]$WorkingDirectory,
        [Parameter(Mandatory)][string]$StdoutPath,
        [Parameter(Mandatory)][string]$StderrPath,
        [long]$DeadlineUtc = 0,
        [scriptblock]$OnPoll,
        [int]$PollSeconds = 2,
        [int]$CleanupWaitSeconds = 10
    )
    foreach ($path in @($PythonPath, $WorkingDirectory)) {
        if (!(Test-Path -LiteralPath $path)) { throw "Required child process path not found: $path" }
    }
    foreach ($path in @($StdoutPath, $StderrPath)) {
        $parent = Split-Path -Parent $path
        if ($parent -and !(Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    }

    # The small bootstrap waits before importing/running the trainer. This gives
    # the parent time to assign it to a per-run Job Object, so every later
    # DataLoader child is covered even if the trainer process crashes natively.
    Initialize-R5AJobObjectType
    $job = [R5A.NativeJob]::CreateJobObject([IntPtr]::Zero, $null)
    if ($job -eq [IntPtr]::Zero) { throw "CreateJobObject failed: $([Runtime.InteropServices.Marshal]::GetLastWin32Error())" }
    $limit = [R5A.NativeJob+ExtendedLimitInfo]::new()
    $basic = [R5A.NativeJob+BasicLimitInfo]::new()
    $basic.LimitFlags = 0x00002000 # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    $limit.BasicLimitInformation = $basic
    if (![R5A.NativeJob]::SetInformationJobObject($job, 9, [ref]$limit, [Runtime.InteropServices.Marshal]::SizeOf($limit))) {
        $err = [Runtime.InteropServices.Marshal]::GetLastWin32Error(); [void][R5A.NativeJob]::CloseHandle($job)
        throw "SetInformationJobObject failed: $err"
    }

    $payload = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes((ConvertTo-Json -InputObject ([string[]]$PythonArgs) -Compress)))
    $gate = Join-Path ([IO.Path]::GetTempPath()) ("r5a-release-{0}.gate" -f [guid]::NewGuid().ToString('N'))
    $bootstrap = @'
import os, sys, time, json, base64, runpy
gate, payload, workdir = sys.argv[1:4]
while not (os.path.exists(gate) and open(gate, encoding="ascii").read().strip() == "run"):
    time.sleep(0.1)
args = json.loads(base64.b64decode(payload))
os.chdir(workdir)
sys.argv = args
runpy.run_path(args[0], run_name="__main__")
'@
    $allArgs = @('-B', '-u', '-c', $bootstrap, $gate, $payload, $WorkingDirectory)
    $arguments = (($allArgs | ForEach-Object { ConvertTo-R5AWindowsArgument $_ }) -join ' ')
    $envRoot = Split-Path -Parent $PythonPath
    $pathParts = @($envRoot, (Join-Path $envRoot 'Library\bin'), (Join-Path $envRoot 'Scripts'), $env:PATH)
    $childPath = $pathParts -join ';'
    $process = $null
    $assigned = $false
    $timedOut = $false
    $startedUtc = [DateTime]::UtcNow
    $rootPid = 0
    $jobQueryError = $null
    try {
        $oldPath = $env:PATH
        try {
            $env:PATH = $childPath
            $process = Start-Process -FilePath $PythonPath -ArgumentList $arguments -WorkingDirectory $WorkingDirectory `
                -RedirectStandardOutput $StdoutPath -RedirectStandardError $StderrPath -NoNewWindow -PassThru
        } finally { $env:PATH = $oldPath }
        $rootPid = [int]$process.Id
        $native = [R5A.NativeJob]::OpenProcess(0x0100 -bor 0x0001 -bor 0x0400 -bor 0x1000, $false, [uint32]$rootPid)
        if ($native -eq [IntPtr]::Zero) {
            $err = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
            if (!$process.HasExited) { $process.Kill() }
            [void]$process.WaitForExit([Math]::Max(1, $CleanupWaitSeconds) * 1000)
            throw "OpenProcess($rootPid) failed: $err"
        }
        try {
            if (![R5A.NativeJob]::AssignProcessToJobObject($job, $native)) {
                $err = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
                [void][R5A.NativeJob]::TerminateProcess($native, 1)
                [void]$process.WaitForExit([Math]::Max(1, $CleanupWaitSeconds) * 1000)
                throw "AssignProcessToJobObject($rootPid) failed: $err"
            }
            $assigned = $true
        } finally { [void][R5A.NativeJob]::CloseHandle($native) }
        Set-Content -LiteralPath $gate -Value 'run' -Encoding ascii

        while (!$process.HasExited) {
            if ($DeadlineUtc -gt 0 -and [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() -ge $DeadlineUtc) {
                $timedOut = $true
                [void][R5A.NativeJob]::TerminateJobObject($job, [uint32]3221225786)
                break
            }
            if ($OnPoll) { try { & $OnPoll $process } catch { Add-Content -LiteralPath (Join-Path (Split-Path -Parent $StderrPath) 'process_helper_errors.log') -Value "[$([DateTime]::UtcNow.ToString('o'))] OnPoll: $($_.Exception.Message)" } }
            [void]$process.WaitForExit([Math]::Max(1, $PollSeconds) * 1000)
            $process.Refresh()
        }
        # The job is private to this invocation. Terminating it cannot affect
        # unrelated Python, CUDA, or NVIDIA processes.
        [void][R5A.NativeJob]::TerminateJobObject($job, 1)
        [void]$process.WaitForExit([Math]::Max(1, $CleanupWaitSeconds) * 1000)
        $activeInJob = 1
        $totalInJob = 0
        $cleanupUntil = [DateTime]::UtcNow.AddSeconds([Math]::Max(1, $CleanupWaitSeconds))
        do {
            $accounting = [R5A.NativeJob+BasicAccountingInfo]::new()
            [uint32]$returned = 0
            if (![R5A.NativeJob]::QueryInformationJobObject($job, 1, [ref]$accounting, [Runtime.InteropServices.Marshal]::SizeOf($accounting), [ref]$returned)) {
                $jobQueryError = "QueryInformationJobObject failed: $([Runtime.InteropServices.Marshal]::GetLastWin32Error())"
                break
            }
            $activeInJob = [int]$accounting.ActiveProcesses
            $totalInJob = [int]$accounting.TotalProcesses
            if ($activeInJob -eq 0 -or [DateTime]::UtcNow -ge $cleanupUntil) { break }
            Start-Sleep -Milliseconds 250
        } while ($true)
    } finally {
        Remove-Item -LiteralPath $gate -Force -ErrorAction SilentlyContinue
        [void][R5A.NativeJob]::CloseHandle($job)
    }
    $process.Refresh()
    $code = [int]$process.ExitCode
    $unsigned = [BitConverter]::ToUInt32([BitConverter]::GetBytes($code), 0)
    [pscustomobject]@{
        Code = $code
        CodeHex = ('0x{0:X8}' -f $unsigned)
        RootPid = $rootPid
        StartedUtc = $startedUtc.ToString('o')
        EndedUtc = [DateTime]::UtcNow.ToString('o')
        CleanupOk = ($activeInJob -eq 0 -and $assigned)
        ActiveProcessesAfterCleanup = $activeInJob
        TotalProcessesInJob = $totalInJob
        TimedOut = $timedOut
        JobQueryError = $jobQueryError
        StdoutPath = $StdoutPath
        StderrPath = $StderrPath
    }
}

function Invoke-R5ANvidiaQuery([string] $Query, [int] $TimeoutSeconds = 10) {
    $smi = Get-Command nvidia-smi -CommandType Application -ErrorAction Stop | Select-Object -First 1
    $start = [Diagnostics.ProcessStartInfo]::new($smi.Source)
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $start.ArgumentList.Add($Query)
    $start.ArgumentList.Add('--format=csv,noheader,nounits')
    $queryProcess = [Diagnostics.Process]::Start($start)
    try {
        $stdout = $queryProcess.StandardOutput.ReadToEndAsync()
        $stderr = $queryProcess.StandardError.ReadToEndAsync()
        if (!$queryProcess.WaitForExit($TimeoutSeconds * 1000)) {
            if (!$queryProcess.HasExited) { $queryProcess.Kill() }
            [void]$queryProcess.WaitForExit(3000)
            throw 'nvidia-smi did not return within the query timeout'
        }
        $detail = $stderr.GetAwaiter().GetResult().Trim()
        if ($queryProcess.ExitCode -ne 0) { throw "nvidia-smi exit $($queryProcess.ExitCode): $detail" }
        return $stdout.GetAwaiter().GetResult() -split '\r?\n' | Where-Object { $_ }
    } finally {
        $queryProcess.Dispose()
    }
}

function Get-R5AResourceHealth {
    [CmdletBinding()]
    param([switch]$CudaProbe, [string]$PythonPath, [int]$ProbeTimeoutSeconds = 30,
          [pscustomobject]$Baseline, [double]$MaxGpuDeltaMiB = 1024,
          [string]$WorkingDirectory = (Get-Location).Path, [string]$LogDirectory,
          [int]$GpuQueryTimeoutSeconds = 10,
          [scriptblock]$CommitMemoryQuery)
    $result = [ordered]@{
        sampled_utc = [DateTime]::UtcNow.ToString('o')
        gpu_query_ok = $false
        gpu_query = $null
        gpu_error = $null
        commit_used_mib = $null
        commit_limit_mib = $null
        commit_percent = $null
        gpu_used_mib = $null
        gpu_free_mib = $null
        cuda_probe_requested = [bool]$CudaProbe
        cuda_probe_ok = $null
        cuda_probe_code = $null
    }
    try {
        $text = @(Invoke-R5ANvidiaQuery '--query-gpu=index,memory.used,memory.total,power.draw,temperature.gpu,clocks.gr' $GpuQueryTimeoutSeconds)
        $result.gpu_query = $text
        $result.gpu_query_ok = $text.Count -gt 0
        if (!$result.gpu_query_ok) { $result.gpu_error = 'nvidia-smi gave no GPU rows' }
        if ($result.gpu_query_ok -and $text[0] -match '^\s*\d+\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([^,]+)\s*,\s*([^,]+)\s*,\s*([^,]+)') {
            $result.gpu_used_mib = [double]$Matches[1]
            $result.gpu_free_mib = [Math]::Max(0, [double]$Matches[2] - [double]$Matches[1])
            $result.gpu_power_w = $Matches[3].Trim()
            $result.gpu_temperature_c = $Matches[4].Trim()
            $result.gpu_graphics_clock_mhz = $Matches[5].Trim()
        } elseif ($result.gpu_query_ok) {
            $result.gpu_query_ok = $false
            $result.gpu_error = 'nvidia-smi returned an unrecognized memory query.'
        }
    } catch { $result.gpu_error = $_.Exception.Message }
    $commitQuery = if ($CommitMemoryQuery) { $CommitMemoryQuery } else {
        { Get-CimInstance -ClassName Win32_PerfFormattedData_PerfOS_Memory -OperationTimeoutSec 5 -ErrorAction Stop }
    }
    $attemptLimit = 3
    for ($attempt = 1; $attempt -le $attemptLimit; $attempt++) {
        try {
            $memoryRows = @(& $commitQuery)
            if ($memoryRows.Count -ne 1) { throw "Commit memory query returned $($memoryRows.Count) rows; exactly one is required." }
            $memory = $memoryRows[0]
            if ($null -eq $memory -or $null -eq $memory.CommittedBytes -or $null -eq $memory.CommitLimit) {
                throw 'Commit memory query returned no committed-byte or commit-limit value.'
            }
            if ([double]$memory.CommittedBytes -lt 0 -or [double]$memory.CommitLimit -le 0) {
                throw "Commit memory query returned invalid values: CommittedBytes=$($memory.CommittedBytes); CommitLimit=$($memory.CommitLimit)."
            }
            $result.commit_used_mib = [Math]::Round($memory.CommittedBytes / 1MB, 1)
            $result.commit_limit_mib = [Math]::Round($memory.CommitLimit / 1MB, 1)
            $result.commit_percent = [Math]::Round(100 * $memory.CommittedBytes / $memory.CommitLimit, 1)
            $result.commit_query_attempts = $attempt
            break
        } catch {
            $exception = $_.Exception
            $detail = "attempt $attempt/${attemptLimit}: $($exception.GetType().FullName): $($exception.Message)"
            $detail += "; error=$($_.FullyQualifiedErrorId)"
            if ($null -ne $exception.HResult) { $detail += ('; hresult=0x{0:X8}' -f $exception.HResult) }
            foreach ($statusName in @('StatusCode', 'NativeErrorCode', 'ErrorCode')) {
                $statusProperty = $exception.PSObject.Properties[$statusName]
                if ($statusProperty -and $null -ne $statusProperty.Value) { $detail += "; $statusName=$($statusProperty.Value)" }
            }
            if ($exception.InnerException) { $detail += "; inner=$($exception.InnerException.GetType().FullName): $($exception.InnerException.Message)" }
            $result.commit_error = if ($result.commit_error) { "$($result.commit_error) | $detail" } else { $detail }
            $result.commit_query_attempts = $attempt
            Write-Warning "Commit memory CIM query failed: $detail"
            if ($attempt -lt $attemptLimit) { Start-Sleep -Milliseconds 250 }
        }
    }
    $gpuNearIdle = !$Baseline -or ($result.gpu_used_mib -le $Baseline.gpu_used_mib + $MaxGpuDeltaMiB)
    $commitRecovered = $null -ne $result.commit_percent -and $result.commit_percent -lt 90 -and
        (!$Baseline -or $result.commit_percent -le $Baseline.commit_percent + 15)
    if ($CudaProbe -and $result.gpu_query_ok -and $gpuNearIdle -and $commitRecovered) {
        if (!$PythonPath -or !(Test-Path -LiteralPath $PythonPath)) {
            $result.cuda_probe_ok = $false
            $result.cuda_probe_error = 'A valid fusion PythonPath is required for CUDA probe.'
        } else {
            if ($LogDirectory) { New-Item -ItemType Directory -Path $LogDirectory -Force | Out-Null }
            $probeRoot = if ($LogDirectory) { $LogDirectory } else { [IO.Path]::GetTempPath() }
            $probe = Join-Path $probeRoot ("r5a-cuda-probe-{0}.py" -f [guid]::NewGuid().ToString('N'))
            $probeOut = Join-Path $probeRoot 'health-cuda-probe.stdout.log'
            $probeErr = Join-Path $probeRoot 'health-cuda-probe.stderr.log'
            try {
                @('import torch', 'assert torch.cuda.is_available()', 'x = torch.empty(1, device="cuda")', 'torch.cuda.synchronize()') | Set-Content -LiteralPath $probe -Encoding utf8
                $priorPath = $env:PATH
                $root = Split-Path -Parent $PythonPath
                try {
                    $env:PATH = (@($root, (Join-Path $root 'Library\bin'), (Join-Path $root 'Scripts'), $priorPath) -join ';')
                    $p = Start-Process -FilePath $PythonPath -ArgumentList ((@('-B', $probe) | ForEach-Object { ConvertTo-R5AWindowsArgument $_ }) -join ' ') -PassThru -NoNewWindow -WorkingDirectory $WorkingDirectory -RedirectStandardOutput $probeOut -RedirectStandardError $probeErr
                    if (!$p.WaitForExit([Math]::Max(1, $ProbeTimeoutSeconds) * 1000)) {
                        try { $p.Kill(); [void]$p.WaitForExit(3000); $result.cuda_probe_error = 'CUDA probe timed out.' }
                        catch { $result.cuda_probe_error = "CUDA probe timed out and owned process cleanup failed: $($_.Exception.Message)" }
                        $result.cuda_probe_ok = $false
                    }
                    else { $result.cuda_probe_code = [int]$p.ExitCode; $result.cuda_probe_ok = ($p.ExitCode -eq 0) }
                } finally { $env:PATH = $priorPath }
            } catch { $result.cuda_probe_ok = $false; $result.cuda_probe_error = $_.Exception.Message }
            finally { Remove-Item -LiteralPath $probe -Force -ErrorAction SilentlyContinue }
        }
    }
    $result.Ok = [bool]($result.gpu_query_ok -and $gpuNearIdle -and $commitRecovered -and
        (!$CudaProbe -or $result.cuda_probe_ok -eq $true))
    $result.Reason = if (!$result.gpu_query_ok) { 'GPU query failed' }
        elseif ($null -eq $result.commit_percent) { if ($result.commit_error) { "Commit memory query failed: $($result.commit_error)" } else { 'Commit memory query failed without a provider error.' } }
        elseif ($result.commit_percent -ge 90) { 'Windows Commit usage is at or above 90%' }
        elseif ($Baseline -and $null -ne $Baseline.gpu_used_mib -and $null -ne $result.gpu_used_mib -and $result.gpu_used_mib -gt ($Baseline.gpu_used_mib + $MaxGpuDeltaMiB)) { 'GPU memory has not returned near the idle baseline' }
        elseif (!$commitRecovered) { 'Windows Commit has not returned near the starting baseline' }
        elseif ($CudaProbe -and $result.cuda_probe_ok -ne $true) { 'CUDA initialization probe failed' }
        else { 'GPU and Commit health are within recovery thresholds' }
    return [pscustomobject]$result
}

function Wait-R5AResourceRecovery {
    [CmdletBinding()]
    param(
        [int]$TimeoutSeconds = 120,
        [int]$PollSeconds = 10,
        [switch]$CudaProbe,
        [string]$PythonPath,
        [pscustomobject]$Baseline,
        [scriptblock]$ShouldStop,
        [string]$WorkingDirectory = (Get-Location).Path,
        [string]$LogDirectory
    )
    $deadline = [DateTime]::UtcNow.AddSeconds([Math]::Max(0, $TimeoutSeconds))
    $checks = [Collections.Generic.List[object]]::new()
    do {
        if ($ShouldStop -and (& $ShouldStop)) {
            return [pscustomobject]@{ Ok = $false; Reason = 'Stop requested'; Checks = $checks.ToArray() }
        }
        $remaining = [Math]::Max(1, [int]($deadline - [DateTime]::UtcNow).TotalSeconds)
        $probeSeconds = [Math]::Min(30, $remaining)
        $querySeconds = [Math]::Min(10, $remaining)
        $health = Get-R5AResourceHealth -CudaProbe:$CudaProbe -PythonPath $PythonPath -Baseline $Baseline -WorkingDirectory $WorkingDirectory -LogDirectory $LogDirectory -ProbeTimeoutSeconds $probeSeconds -GpuQueryTimeoutSeconds $querySeconds
        $checks.Add($health)
        if ($health.Ok) {
            return [pscustomobject]@{ Recovered = $true; Ok = $true; Reason = $health.Reason; Checks = $checks.ToArray(); Last = $health }
        }
        if ($ShouldStop -and (& $ShouldStop)) { return [pscustomobject]@{ Recovered = $false; Ok = $false; Reason = 'Stop requested'; Checks = $checks.ToArray(); Last = $health } }
        if ([DateTime]::UtcNow -ge $deadline) { break }
        Start-Sleep -Seconds ([Math]::Min([Math]::Max(1, $PollSeconds), [Math]::Max(1, [int]($deadline - [DateTime]::UtcNow).TotalSeconds)))
    } while ($true)
    return [pscustomobject]@{ Recovered = $false; Ok = $false; Reason = $checks[$checks.Count - 1].Reason; Checks = $checks.ToArray(); Last = $checks[$checks.Count - 1] }
}
