# CPU-only Windows adapter checks for the R5-A process isolation helper.
# Run with: pwsh -NoProfile -File tests/test_r5a_windows_process.ps1
[CmdletBinding()]
param(
    [string]$PythonPath = 'C:\Users\96451\.conda\envs\fusion\python.exe',
    [string]$OutputDirectory = (Join-Path ([IO.Path]::GetTempPath()) ("r5a-process-test-{0}" -f [guid]::NewGuid().ToString('N')))
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\r5a_windows_process.ps1')
if (!(Test-Path -LiteralPath $PythonPath)) { throw "Python executable not found: $PythonPath" }
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$root = [IO.Path]::GetFullPath($OutputDirectory)

function Invoke-TestCase([string]$Name, [string]$Code, [int]$ExpectedCode, [string]$ExpectedHex = '') {
    $scriptPath = Join-Path $root "$Name.py"
    Set-Content -LiteralPath $scriptPath -Value $Code -Encoding utf8
    $result = Invoke-R5AChildProcess -PythonPath $PythonPath -PythonArgs @($scriptPath) `
        -WorkingDirectory $root -StdoutPath (Join-Path $root "$Name.stdout.log") `
        -StderrPath (Join-Path $root "$Name.stderr.log") -PollSeconds 1
    if (!$result.CleanupOk) { throw "$Name cleanup failed. Active=$($result.ActiveProcessesAfterCleanup)" }
    if ($result.Code -ne $ExpectedCode) { throw "$Name exit mismatch: got $($result.Code), expected $ExpectedCode ($($result.CodeHex))." }
    if ($ExpectedHex -and $result.CodeHex -ne $ExpectedHex) { throw "$Name NTSTATUS mismatch: got $($result.CodeHex), expected $ExpectedHex." }
    Write-Host "$Name PASS code=$($result.Code) hex=$($result.CodeHex)"
    return $result
}

try {
    [void](Invoke-TestCase 'exit-zero' 'raise SystemExit(0)' 0)
    [void](Invoke-TestCase 'exit-two' 'raise SystemExit(2)' 2)
    $nativeCode = @'
import ctypes
ctypes.windll.kernel32.ExitProcess(ctypes.c_uint32(0xC0000005))
'@
    [void](Invoke-TestCase 'native-access-violation' $nativeCode (-1073741819) '0xC0000005')

    $childCode = @'
import subprocess, sys
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
raise SystemExit(2)
'@
    $owned = Invoke-TestCase 'owned-child-cleanup' $childCode 2
    if ($owned.TotalProcessesInJob -lt 2 -or $owned.ActiveProcessesAfterCleanup -ne 0) {
        throw 'The owned child was not tracked and reaped by the job.'
    }
    Write-Output "All R5-A CPU-only process adapter checks passed. Output: $root"
} catch {
    Write-Error $_
    exit 1
}
