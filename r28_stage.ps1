# R28 private child Job Object: return only after the failed CUDA process and workers exit.
#Requires -Version 7.0
param([Parameter(Mandatory)][string]$Request)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$r=Get-Content -LiteralPath $Request -Raw | ConvertFrom-Json
$code=80
try {
    . (Join-Path $PSScriptRoot 'r5a_windows_process.ps1')
    $result=Invoke-R5AChildProcess -PythonPath (Join-Path $PSScriptRoot '.r11-envs/deim/Scripts/python.exe') `
        -PythonArgs ([string[]]$r.argv) -WorkingDirectory $PSScriptRoot `
        -StdoutPath "$($r.log)/stdout.log" -StderrPath "$($r.log)/stderr.log" -PollSeconds 60
    $result | ConvertTo-Json -Depth 6 | Set-Content "$($r.log)/process.json"
    $code=if($result.CleanupOk){[int]$result.Code}else{81}
}catch{
    $_ | Out-String | Set-Content "$($r.log)/launcher_failure.txt"
}finally{
    Set-Content "$($r.log)/exit_code.txt" -Value $code -Encoding ascii
}
exit $code
