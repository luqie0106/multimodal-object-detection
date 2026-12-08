$ErrorActionPreference = 'Stop'
Set-Location C:/Users/96451/projects/mmd
$py = 'C:/Users/96451/.conda/envs/fusion/python.exe'
$root = 'C:/Users/96451/projects/mmd/runs/research/r25-codex'
[void][IO.Directory]::CreateDirectory($root)
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:PYTHONUTF8 = '1'
$env:R25_DATA = 'runs/cache/mmd-r24-v1/data'
Write-Output "Launch status: R25 Codex CPU diagnostics; logs: $root/focused.stdout.log, $root/focused.stderr.log, $root/cached.stdout.log, $root/cached.stderr.log"
$code = 1
try {
    $p = Start-Process -FilePath $py -ArgumentList @('r25_codex_diagnostics.py', 'focused') -WorkingDirectory 'C:/Users/96451/projects/mmd' -RedirectStandardOutput "$root/focused.stdout.log" -RedirectStandardError "$root/focused.stderr.log" -Wait -PassThru -NoNewWindow
    $code = $p.ExitCode
    if ($code -eq 0) {
        $p = Start-Process -FilePath $py -ArgumentList @('r25_codex_cached_heads.py') -WorkingDirectory 'C:/Users/96451/projects/mmd' -RedirectStandardOutput "$root/cached.stdout.log" -RedirectStandardError "$root/cached.stderr.log" -Wait -PassThru -NoNewWindow
        $code = $p.ExitCode
    }
} catch {
    [IO.File]::WriteAllText("$root/launcher_failure.txt", ($_ | Out-String))
} finally {
    [IO.File]::WriteAllText("$root/exit_code.txt", "$code`n")
}
Write-Output "Final workload exit code: $code"
exit $code
