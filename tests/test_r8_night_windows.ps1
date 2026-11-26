# CPU-only: parse real scripts and exercise the actual F3 continuation policy.
$ErrorActionPreference='Stop'
foreach($name in @('run_mmd_r8_night_windows.ps1','run_mmd_r8_yolo26_windows.ps1')){
 $tokens=$null;$errors=$null
 $ast=[System.Management.Automation.Language.Parser]::ParseFile((Join-Path $PSScriptRoot "../$name"),[ref]$tokens,[ref]$errors)
 if($errors.Count){throw ($errors | Out-String)}
 if($name -eq 'run_mmd_r8_night_windows.ps1'){
  $fn=$ast.Find({param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Test-IsolatedF3Failure'},$true)
  Invoke-Expression $fn.Extent.Text
 }
}
if(!(Test-IsolatedF3Failure 'project-version' 'ImportError: cannot import name TRAIN_FILES')){throw 'Independent project packaging failure must permit healthy YOLO26'}
if(!(Test-IsolatedF3Failure 'pack' 'TypeError: int32 not JSON serializable')){throw 'Independent CPU serialization failure must permit healthy YOLO26'}
foreach($row in @(@('collect','RuntimeError: export failed'),@('verify','ValueError: corrupted result'),@('pack','ValueError: sidecar SHA256 differs'),@('project-version','CUDA out of memory'))){
 if(Test-IsolatedF3Failure $row[0] $row[1]){throw 'GPU/integrity failure must stop the relevant queue'}
}
'R8 night parser and F3 continuation policy passed.'

# Regression for night job 20261126-174323: Invoke-R5AChildProcess starts `python -B -u -c ...`, so passing pwsh as the
# executable made pwsh reject '-B'. Child launchers must go through LauncherStage and receive exact arguments.
$source=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../run_mmd_r8_night_windows.ps1') -Raw
if($source -match '(?m)ProcessStage\s+''[^'']+''\s+\$engine'){throw 'pwsh launchers must not use the Python bootstrap ProcessStage'}
. (Join-Path $PSScriptRoot '../r5a_windows_process.ps1')
$tokens=$null;$errors=$null
$ast=[System.Management.Automation.Language.Parser]::ParseFile((Join-Path $PSScriptRoot '../run_mmd_r8_night_windows.ps1'),[ref]$tokens,[ref]$errors)
$fn=$ast.Find({param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'LauncherStage'},$true)
if(!$fn){throw 'LauncherStage is missing'}
Invoke-Expression $fn.Extent.Text
$tmp=Join-Path ([IO.Path]::GetTempPath()) ("r8-night-test-"+[guid]::NewGuid().ToString('N')+" with space")
New-Item -ItemType Directory -Path $tmp | Out-Null
try{
 $job=Join-Path $tmp 'job';$stop=Join-Path $job 'stop.requested';New-Item -ItemType Directory -Path $job | Out-Null
 $engine=(Get-Process -Id $PID).Path
 function Publish([string]$State){}
 $child=Join-Path $tmp 'child launcher.ps1'
 Set-Content -LiteralPath $child -Value 'param([string]$Mode,[string]$Name); [Console]::Out.WriteLine("mode=$Mode name=$Name"); [Console]::Error.WriteLine("err-line"); exit 7'
 $r=LauncherStage 'fake-launch' @('-NoProfile','-ExecutionPolicy','Bypass','-File',$child,'-Mode','Train','-Name','a b')
 if($r.Code -ne 7){throw "Expected child exit 7, got $($r.Code)"}
 if((Get-Content "$job/fake-launch/exit_code.txt" -Raw).Trim() -ne '7'){throw 'Exit code was not persisted'}
 if((Get-Content "$job/fake-launch/stdout.log" -Raw).Trim() -ne 'mode=Train name=a b'){throw 'Launcher arguments were not passed exactly'}
 if((Get-Content "$job/fake-launch/stderr.log" -Raw).Trim() -ne 'err-line'){throw 'stderr was not captured separately'}
}finally{Remove-Item -LiteralPath $tmp -Recurse -Force}
'R8 night launcher-stage subprocess chain passed.'
