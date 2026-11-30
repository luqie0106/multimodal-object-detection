#Requires -Version 7.0
# Exercises the actual Stage function with a fake child (no GPU or scheduled task).
param([string]$Runner='run_mmd_r15_windows.ps1')
$ErrorActionPreference='Stop'
$repo=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $repo
$tokens=$null;$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile((Join-Path $repo $Runner),[ref]$tokens,[ref]$errors)
if($errors.Count){throw ($errors.Message -join '; ')}
$stageAst=$ast.Find({param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Stage'},$true)
Invoke-Expression $stageAst.Extent.Text
foreach($fn in 'RecordedHash','SourceMatches'){
 $def=$ast.Find({param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $fn},$true)
 if(!$def){throw "Runner function not found: $fn"}
 Invoke-Expression $def.Extent.Text
}
$job=Join-Path $repo ('runs/ops/r15-queue-test-'+[guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory $job | Out-Null
$stopFile=Join-Path $job 'stop.requested';$stamp='test';$stages=@{};$code=0;$Resume=$false
$source=Join-Path $job 'runtime.py';Set-Content $source '# fixture'
$launch=[pscustomobject]@{source=[pscustomobject]@{$source=(Get-FileHash $source).Hash}}
$script:calls=0;$script:fakeCode=75
function CheckStop {if(Test-Path $stopFile){$script:code=75;throw 'Cooperative stop'}}
function Publish([string]$state,[string]$stage){$script:lastStage=$stage}
function Invoke-R5AChildProcess {
 param($PythonPath,$PythonArgs,$WorkingDirectory,$StdoutPath,$StderrPath,$PollSeconds,$OnPoll)
 $script:calls++;$script:seenPath=$PythonPath
 Set-Content $StdoutPath 'mock stdout';Set-Content $StderrPath 'mock stderr'
 return [pscustomobject]@{Code=$script:fakeCode;CleanupOk=$true}
}
try{
 $absolute=Join-Path $repo 'fixture-python.exe'
 Stage 'smoke' $absolute @('runtime.py','fit') 75
 if(!$stages.smoke.success -or $code -ne 0 -or $seenPath -ne $absolute){throw 'Expected75 or rooted Python handling failed'}
 $Resume=$true
 Stage 'smoke' $absolute @('runtime.py','fit') 75
 if($calls -ne 1){throw 'Successful stage reran during resume'}
 $Resume=$false;$fakeCode=1;$failed=$false
 try{Stage 'failed' 'relative-python.exe' @('runtime.py','collect')}catch{$failed=$true}
 if(!$failed -or $stages.failed.success -or (Get-Content "$job/logs/failed-test/exit_code.txt") -ne '1'){throw 'Child failure not persisted/rejected'}
 Set-Content $source '# changed'
 $before=$calls;$rejected=$false
 try{Stage 'source-changed' $absolute @('runtime.py','fit')}catch{$rejected=$_.Exception.Message -like 'Source changed*'}
 if(!$rejected -or $calls -ne $before){throw 'Changed source reached child'}
 # Run the actual terminal delivery block against small fixture logs/files.
 $id='rf-large-1400';$stage=Join-Path $job $id;$Kind='Queue'
 New-Item -ItemType Directory "$stage/evidence/logs" -Force | Out-Null
 @{state='completed';files=@{}} | ConvertTo-Json | Set-Content "$stage/artifact_index.json"
 Set-Content "$stage/status.json" '{"state":"completed"}'
 Set-Content "$stage/exit_code.txt" 0
 New-Item -ItemType Directory "$job/logs/$id-deliver-final" -Force | Out-Null
 Set-Content "$job/logs/$id-deliver-final/stdout.log" 'delivery complete'
 Set-Content "$job/logs/$id-deliver-final/stderr.log" ''
 Set-Content "$job/logs/$id-deliver-final/exit_code.txt" 0
 $block=$ast.Find({param($node) $node -is [Management.Automation.Language.IfStatementAst] -and $node.Extent.Text.StartsWith("if(`$Kind -eq 'Queue')")},$true)
 if(!$block){throw 'Actual terminal delivery block not found'}
 Invoke-Expression $block.Extent.Text
 $manifest=Get-Content "$stage/artifact_index.json" -Raw | ConvertFrom-Json -AsHashtable
 if(!$manifest.files.ContainsKey('evidence/logs/rf-large-1400-deliver-final/exit_code.txt')){throw 'Delivery child exit log absent'}
 foreach($name in $manifest.files.Keys){if((Get-FileHash (Join-Path $stage $name)).Hash.ToLower() -ne $manifest.files[$name].sha256){throw "Delivery hash differs: $name"}}
 'R15 Windows checks passed: expected75, absolute path, resume skip, raw failure, source identity, complete terminal delivery hashes.'
}finally{
 Remove-Item $job -Recurse -Force
}
