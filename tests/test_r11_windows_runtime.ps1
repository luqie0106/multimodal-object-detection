#Requires -Version 7.0
# Run the real script in child pwsh processes with a fake child-process boundary.
# No scheduled tasks, Python, package installation, network or CUDA are invoked.
$ErrorActionPreference='Stop'
$repo=Split-Path $PSScriptRoot -Parent
$fixture=Join-Path ([IO.Path]::GetTempPath()) ('r11-binding-'+[guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory $fixture | Out-Null
$engine=(Get-Process -Id $PID).Path
try{
 $source=Get-Content "$repo/run_mmd_r11_windows.ps1" -Raw
 $fileBlock=[regex]::Match($source,'(?s)\$files=@\((.*?)\)\s*function CodeIdentity').Groups[1].Value
 $files=@([regex]::Matches($fileBlock,"'([^']+)'" ) | ForEach-Object {$_.Groups[1].Value})
 foreach($file in $files){Copy-Item "$repo/$file" "$fixture/$file"}
 @'
function Invoke-R5AChildProcess {
 param($PythonPath,$PythonArgs,$WorkingDirectory,$StdoutPath,$StderrPath,$PollSeconds,$OnPoll)
 Set-Content $StdoutPath ($PythonArgs -join ' ')
 Set-Content $StderrPath ''
 return [pscustomobject]@{Code=0;CleanupOk=$true}
}
'@ | Set-Content "$fixture/r5a_windows_process.ps1"
 Set-Content "$fixture/r5a_windows_queue.ps1" '# No GPU helpers: unexpected GPU entry must fail.'
 $joined=($files | ForEach-Object {"$_=$((Get-FileHash "$fixture/$_" -Algorithm SHA256).Hash)"}) -join "`n"
 $identity=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($joined)))
 $index=0
 function Case($kind,$dependency,$profile,$expected,[switch]$Explicit,[switch]$Stale){
  $script:index++
  $id='20990101-{0:d6}' -f $script:index
  $job="$fixture/runs/val/mmd-r11-jobs/job-$id"
  New-Item -ItemType Directory $job -Force | Out-Null
  @{job_id=$id;kind=$kind;after_r10_job_id=$dependency;profile=$profile;code_identity=$(if($Stale){'stale'}else{$identity})} | ConvertTo-Json | Set-Content "$job/plan.json"
  $before=(Get-FileHash "$job/plan.json").Hash
  $argv=@('-NoProfile','-NonInteractive','-File',"$fixture/run_mmd_r11_windows.ps1",'-Mode','Run','-Kind',$kind,'-JobId',$id)
  if($Explicit){$argv+=@('-AfterR10JobId','20261127-082551','-Profile','L-1024-b2')}
  & $engine @argv
  if($LASTEXITCODE -ne $expected){throw "Unexpected child exit $LASTEXITCODE for $kind/$id"}
  if((Get-Content "$job/exit_code.txt" -Raw).Trim() -ne "$expected"){throw 'Missing/wrong persisted exit'}
  $status=Get-Content "$job/status.json" -Raw | ConvertFrom-Json
  if($expected -eq 0){
   if($status.state -ne 'completed'){throw 'Initialization failed'}
   if(!(Get-ChildItem "$job/*/stdout.log")){throw 'Did not reach mocked Setup/Prepare child boundary'}
  }else{
   if($status.state -ne 'failed'){throw 'Failure state missing'}
   $failure=Get-ChildItem "$job/failure-*.txt" | Get-Content -Raw
   if(!$failure -or $failure -notmatch 'ScriptStackTrace'){throw 'Original ErrorRecord not retained'}
  }
  if((Get-FileHash "$job/plan.json").Hash -ne $before){throw 'Original plan was modified'}
 }
 Case 'Setup' $null $null 0
 Case 'Setup' '' '' 0 -Explicit
 Case 'Setup' '20261127-082551' 'L-1024-b2' 0
 Case 'Prepare' $null $null 0
 Case 'Finalize' $null $null 0
 Case 'Queue' $null $null 80
 Case 'Setup' $null $null 80 -Stale
 # Invalid supplied values still fail real parameter binding, before script execution.
 & $engine -NoProfile -NonInteractive -File "$fixture/run_mmd_r11_windows.ps1" -Mode Run -Kind Setup -JobId 20990101-999999 -AfterR10JobId invalid 2> "$fixture/invalid-binding.log"
 if($LASTEXITCODE -eq 0){throw 'Invalid dependency unexpectedly accepted'}
 if((Get-Content "$fixture/invalid-binding.log" -Raw) -notmatch 'AfterR10JobId'){throw 'Binding failed for an unrelated reason'}
 $tta=$source.IndexOf("if(`$Kind -in @('RTViews','Queue'))")
 $deim=$source.IndexOf("if(`$Kind -in @('DEIMSmoke','Queue'))")
 $ir=$source.IndexOf("if(`$Kind -eq 'IRSmoke')")
 if(!($tta -ge 0 -and $tta -lt $deim -and $deim -lt $ir)){throw 'Wrong queue order'}
 if($source.Contains("if(`$Kind -in @('IRSmoke','Queue'))") -or $source.Contains("if(`$Kind -in @('IRTrain','Queue'))")){throw 'Cancelled IR training re-entered automatic Queue'}
 Write-Output 'R11 real parameter binding/runtime initialization passed: 7 child execution cases plus invalid binding; no workloads launched.'
}finally{Remove-Item $fixture -Recurse -Force}
