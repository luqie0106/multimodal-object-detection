#Requires -Version 7.0
# Execute the actual RF admission block with CPU mocks, no GPU or tasks.
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$source=Get-Content run_mmd_r12_windows.ps1 -Raw
$start=$source.IndexOf("  if(`$Kind -in @('RFOnly','RFSmoke','Admit')")
$end=$source.IndexOf("  if(`$Kind -eq 'DEIMOnly'){",$start)
if($start -lt 0 -or $end -lt 0){throw 'RF block missing'}
$block=$source.Substring($start,$end-$start)
function EnsureAdmission {throw 'Queue preflight: no matching rf CUDA smoke admission'}
function Publish {param($state,$detail)}
function Wait-R5AResourceRecovery {param($Baseline,[switch]$CudaProbe,$PythonPath,$WorkingDirectory,$LogDirectory,$ShouldStop);return @{Ok=$true}}
function SmokeRF([string]$p){
 $script:calls.Add($p)
 if($script:failure -eq 'CUDA_OOM' -and $p -eq 'M-768-b2-a8'){return}
 $script:lastFailure=@{Classification=$script:failure};throw 'mock admission failure'
}
$AutoAdmit=$true;$RfProfile='';$baseline=$null;$fusion='unused';$repo=$PWD;$job='unused';$stopFile='unused'
foreach($case in @(
 @{kind='Queue';failure='PYTHON_ERROR';blocked=$false;count=1;throws=$true},
 @{kind='Queue';failure='CUDA_OOM';blocked=$false;count=2;throws=$false},
 @{kind='RFOnly';failure='PYTHON_ERROR';blocked=$false;count=1;throws=$true},
 @{kind='Queue';failure='MEMORY_HEADROOM';blocked=$false;count=2;throws=$true}
)){
 $Kind=$case.kind;$script:failure=$case.failure;$script:lastFailure=$null;$rfBlocked=$false
 $failures=[Collections.Generic.List[object]]::new();$script:calls=[Collections.Generic.List[string]]::new()
 $caught=$false
 try{Invoke-Expression $block}catch{$caught=$true}
 if($caught -ne $case.throws){throw "Unexpected exception behavior: $($case.kind)/$($case.failure)"}
 if($rfBlocked -ne $case.blocked -or $script:calls.Count -ne $case.count){throw 'Wrong admission/fallback result'}
 if($script:calls[0] -ne 'M-1024-b2-a8'){throw 'High resolution is not first'}
 if($case.failure -eq 'CUDA_OOM' -and $script:calls[1] -ne 'M-768-b2-a8'){throw 'Memory fallback must be 768/b2/a8'}
 if($case.failure -eq 'PYTHON_ERROR' -and $script:lastFailure.Classification -ne 'PYTHON_ERROR'){throw 'Python failure classification lost'}
}
'Actual RF admission block passed: 1024 first, 768 only after memory failure, Python errors stop and preserve the failed job.'
