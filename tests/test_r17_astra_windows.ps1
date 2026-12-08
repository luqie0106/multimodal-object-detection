#Requires -Version 7.0
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$files=@('run_mmd_r17_astra_cpu_windows.ps1','run_mmd_r17_astra_windows.ps1')
foreach($file in $files){
 $tokens=$null;$errors=$null
 $ast=[Management.Automation.Language.Parser]::ParseFile((Resolve-Path $file),[ref]$tokens,[ref]$errors)
 if($errors.Count){throw ($errors | Out-String)}
}
$text=Get-Content run_mmd_r17_astra_windows.ps1 -Raw
foreach($required in @('ExecutionTimeLimit ([TimeSpan]::Zero)','Local\MMD-R5A-GPU','WaitOne(0)','Stage ''upstream''','Stage ''epoch2-resume''','-RedirectStandardOutput')){
 if($required -eq '-RedirectStandardOutput'){
  if(!(Get-Content r5a_windows_process.ps1 -Raw).Contains($required)){throw 'Shared runner lost output redirection'}
 }elseif(!$text.Contains($required)){throw "Missing execution contract: $required"}
}
# No approval: fail before registration, subprocess launch or GPU queries.
$tmp=Join-Path ([IO.Path]::GetTempPath()) ('r17-astra-launch-test-'+[guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory $tmp | Out-Null
try{
 $noApproval=Join-Path $tmp 'denied.json'
 @{approved=$false;approved_by_user='';operations=@()} | ConvertTo-Json | Set-Content $noApproval
 $threw=$false
 try{& ./run_mmd_r17_astra_windows.ps1 -Mode Start -Approval $noApproval -JobId r17-contract-denied}catch{$threw=$true}
 if(!$threw){throw 'Unapproved task was not rejected'}
 if(Test-Path runs/val/mmd-r17-astra-jobs/r17-contract-denied){throw 'Unapproved task wrote a launch directory'}
}finally{Remove-Item $tmp -Recurse -Force}
'PASS: 2 PowerShell parsers, launch contracts, unapproved Start rejection; no scheduled task registration'
