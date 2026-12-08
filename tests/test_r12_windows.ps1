#Requires -Version 7.0
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot)
$tokens=$null;$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile((Join-Path (Get-Location) 'run_mmd_r12_windows.ps1'),[ref]$tokens,[ref]$errors)
if($errors.Count){throw ($errors | Out-String)}
. ./r5a_windows_queue.ps1
if((Get-R5AFailure 1 'torch.cuda.OutOfMemoryError: CUDA out of memory').Classification -ne 'CUDA_OOM'){throw 'OOM classification regression'}
if((Get-R5AFailure 1 'R5A_SHARED_INPUT: data identity changed').Classification -ne 'SHARED_INPUT'){throw 'Shared-input classification regression'}
# Exercise actual launcher admission function in a temporary filesystem, without launching any task/GPU.
$function=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'RfCompliance'},$true)
Invoke-Expression $function.Extent.Text
$testRoot=Join-Path ([IO.Path]::GetTempPath()) ('mmd-r12-test-'+[guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory $testRoot | Out-Null
try{
 $rfCompliance=Join-Path $testRoot 'compliance.json'
 $rejected=$false;try{[void](RfCompliance)}catch{$rejected=$true};if(!$rejected){throw 'Missing approval must block RF'}
 @{approved=$false;evidence=''} | ConvertTo-Json | Set-Content $rfCompliance
 $rejected=$false;try{[void](RfCompliance)}catch{$rejected=$true};if(!$rejected){throw 'Unapproved RF must fail'}
 @{approved=$true;evidence='Written organizer confirmation';lineage='DINOv2 LVD-142M + official COCO'} | ConvertTo-Json | Set-Content $rfCompliance
 [void](RfCompliance)
}finally{Remove-Item $testRoot -Recurse -Force}
'R12 PowerShell parser/classifier/admission CPU checks passed; no GPU/task launched.'
