#Requires -Version 7.0
$ErrorActionPreference='Stop'
$path=Join-Path $PSScriptRoot '../run_mmd_r11_windows.ps1'
$tokens=$null;$errors=$null
[System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path $path),[ref]$tokens,[ref]$errors) | Out-Null
if($errors.Count){throw ($errors | ForEach-Object {$_.Message} | Out-String)}
$source=Get-Content $path -Raw
foreach($required in @('Local\MMD-R5A-GPU','Invoke-R5AChildProcess','-StdoutPath','-StderrPath',
 'ExecutionTimeLimit ([TimeSpan]::Zero)','waiting-for-RTfull',"'--interrupt-after-epoch','1'",
 "'--resume','--interrupt-after-epoch','2'",'MEMORY_HEADROOM','512',
 'optimizer_steps_max','24-image preview','exit_code.txt','if(!$completed)',
 'if($Resume -and !$completed)')){
 if(!$source.Contains($required)){throw "Missing lifecycle contract: $required"}
}
Write-Output 'R11 launcher PowerShell syntax and lifecycle assertions passed; CUDA and scheduled-task execution remain untested.'
