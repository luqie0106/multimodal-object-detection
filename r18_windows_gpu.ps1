# WDDM lists desktop C+G applications under compute-apps. Exempt only frozen,
# hash-verified desktop binaries; never Python, unknown binaries or type C.
function Get-R18BlockingGpuProcesses {
 $allow=Get-Content "$PSScriptRoot/runs/ops/r18-preparation/desktop-gpu-allowlist.json" -Raw | ConvertFrom-Json
 if($allow.schema -ne 'mmd-r18-wddm-desktop-v1'){throw 'Unknown desktop allowlist'}
 $start=[Diagnostics.ProcessStartInfo]::new((Get-Command nvidia-smi).Source)
 $start.UseShellExecute=$false;$start.CreateNoWindow=$true;$start.RedirectStandardOutput=$true;$start.RedirectStandardError=$true
 $start.ArgumentList.Add('-q');$start.ArgumentList.Add('-x')
 $proc=[Diagnostics.Process]::Start($start)
 try{
  $stdout=$proc.StandardOutput.ReadToEndAsync();$stderr=$proc.StandardError.ReadToEndAsync()
  if(!$proc.WaitForExit(10000)){$proc.Kill();throw 'NVIDIA query timeout'}
  if($proc.ExitCode -ne 0){throw "NVIDIA query failed: $($stderr.GetAwaiter().GetResult())"}
  [xml]$xml=$stdout.GetAwaiter().GetResult()
  if(@($xml.nvidia_smi_log.gpu).Count -ne 1){throw 'Expected exactly one registered GPU'}
  foreach($entry in $xml.nvidia_smi_log.gpu.processes.process_info){
   $name=[string]$entry.process_name;$kind=[string]$entry.type;$id=0
   if(![int]::TryParse([string]$entry.pid,[ref]$id) -or $id -le 0){throw 'Unknown GPU process identity'}
   $known=@($allow.entries | Where-Object {$_.path -eq $name -and $_.type -eq $kind})
   $desktop=$kind -eq 'C+G' -and $known.Count -eq 1 -and (Test-Path -LiteralPath $name)
   if($desktop){$desktop=(Get-FileHash -LiteralPath $name -Algorithm SHA256).Hash.ToLower() -eq $known[0].sha256}
   if(!$desktop){$id}
  }
 }finally{$proc.Dispose()}
}
