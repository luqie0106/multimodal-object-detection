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
