#Requires -Version 7.0
param([string]$Output='runs/ops/r18-preparation/windows-tests',[string]$Attempt='unauthorized-regression',[string]$Approval='runs/ops/r18-preparation/approval-template.json')
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory $Output -Force | Out-Null
$result=@{}
foreach($file in @('run_mmd_r18_windows.ps1','run_mmd_r18_cpu_windows.ps1','r18_windows_inventory.ps1','r18_windows_gpu.ps1')){
 $tokens=$null;$errors=$null
 [void][Management.Automation.Language.Parser]::ParseFile((Join-Path (Get-Location) $file),[ref]$tokens,[ref]$errors)
 if($errors.Count){throw ($errors | Out-String)}
 $result[$file]='parsed'
}
$before=@(Get-ScheduledTask | Where-Object TaskName -like 'MMD-R18-*' | Select-Object -ExpandProperty TaskName)
$job=$Attempt
if(Test-Path "runs/ops/r18-jobs/$job"){throw 'Regression JobId already exists'}
$p=Start-Process pwsh -ArgumentList @('-NoProfile','-File','run_mmd_r18_windows.ps1','-Mode','Register','-JobId',$job,'-Approval',$Approval) -PassThru -Wait -NoNewWindow -RedirectStandardOutput "$Output/rejected.stdout.log" -RedirectStandardError "$Output/rejected.stderr.log"
if($p.ExitCode -eq 0){throw 'Unapproved registration accepted'}
$after=@(Get-ScheduledTask | Where-Object TaskName -like 'MMD-R18-*' | Select-Object -ExpandProperty TaskName)
if(($before -join '|') -ne ($after -join '|')){throw 'Unauthorized test changed scheduled tasks'}
$result['unauthorized_registration']='rejected';$result['no_scheduled_task_created']=$true
$result | ConvertTo-Json | Set-Content "$Output/result.json"
"R18 Windows CPU launcher tests passed; logs: $Output; final exit code: 0"
