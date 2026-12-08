#Requires -Version 7.0
param(
    [Parameter(Mandatory)] [ValidateSet('Start','Status')] [string] $Mode,
    [switch] $Worker,
    [switch] $Retry
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$base = Join-Path $root 'runs/ops/r45-environment'
$logs = Join-Path $base 'logs'
$taskName = 'MMD-R45-LTDETR-Environment'
$python = Join-Path $root '.r11-envs/deim/Scripts/python.exe'
$envPython = Join-Path $root '.r45-envs/ltdetr/Scripts/python.exe'

if ($Mode -eq 'Status' -and !$Worker) {
    $codePath = Join-Path $logs 'exit_code.txt'
    $task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    $code = if (Test-Path $codePath) { (Get-Content $codePath -Raw).Trim() } else { 'running/pending' }
    "Task=$taskName; state=$($task.State); exit=$code; stdout=$logs/stdout.log; stderr=$logs/stderr.log"
    exit 0
}

if (!$Worker) {
    if (Test-Path $base) {
        $previous = Join-Path $logs 'exit_code.txt'
        if (!$Retry -or !(Test-Path $previous) -or (Get-Content $previous -Raw).Trim() -eq '0') {
            throw "Existing environment setup record: $base"
        }
        $archiveIndex = 1
        do { $archiveName = 'attempt-{0:D2}' -f $archiveIndex; $archive = Join-Path $logs $archiveName; $archiveIndex++ } while (Test-Path $archive)
        New-Item -ItemType Directory -Path $archive -Force | Out-Null
        foreach ($name in @('stdout.log','stderr.log','launcher-error.log','exit_code.txt')) {
            $source = Join-Path $logs $name
            if (Test-Path $source) { Move-Item -Force $source (Join-Path $archive $name) }
        }
    }
    if (!(Test-Path $python)) { throw "Pinned Python/Torch environment missing: $python" }
    New-Item -ItemType Directory -Path $logs -Force | Out-Null
    $identity = & $python -c 'import sys,torch,torchvision; print(sys.version); print(torch.__version__); print(torchvision.__version__)'
    if ($LASTEXITCODE -ne 0 -or $identity.Count -lt 3 -or $identity[1] -ne '2.7.1+cu128' -or $identity[2] -ne '0.22.1+cu128') {
        throw 'Base runtime must be Python 3.10 with torch 2.7.1+cu128 and torchvision 0.22.1+cu128'
    }
    @{
        utc = [datetime]::UtcNow.ToString('o')
        python = $python
        python_identity = @($identity)
        venv = (Join-Path $root '.r45-envs/ltdetr')
        packages = @{ lightly_train = '0.18.0'; torch = '2.7.1+cu128'; torchvision = '0.22.1+cu128' }
        isolation = 'independent venv; explicit .pth reuses immutable pinned Torch runtime from .r11-envs/deim'
        task = $taskName
    } | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $base 'launch.json')
    $workerRetry = if ($Retry) { ' -Retry' } else { '' }
    $action = New-ScheduledTaskAction -Execute (Get-Command pwsh).Source -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Mode Start -Worker$workerRetry" -WorkingDirectory $root
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 8) -MultipleInstances IgnoreNew
    if ($Retry) { Unregister-ScheduledTask -TaskName $taskName -Confirm:$false -ErrorAction SilentlyContinue }
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings | Out-Null
    Start-ScheduledTask -TaskName $taskName
    "Launch status: started $taskName; stdout=$logs/stdout.log; stderr=$logs/stderr.log; exit=$logs/exit_code.txt"
    exit 0
}

$code = 1
try {
    $venvDir = Split-Path $envPython -Parent | Split-Path -Parent
    New-Item -ItemType Directory -Path (Split-Path $venvDir -Parent) -Force | Out-Null
    if (!(Test-Path $envPython)) {
        $p = Start-Process -FilePath $python -ArgumentList @('-m','venv',$venvDir) -PassThru -Wait -RedirectStandardOutput (Join-Path $logs 'venv.stdout.log') -RedirectStandardError (Join-Path $logs 'venv.stderr.log')
        if ($p.ExitCode -ne 0) { throw "venv creation failed: $($p.ExitCode)" }
    }
    # The .r11 interpreter is a venv based on the shared fusion Conda runtime.
    # A normal child venv would otherwise see fusion's different Torch build.
    # Disable system-site inheritance and expose only the pinned R11 package dir.
    $venvConfig = Join-Path $venvDir 'pyvenv.cfg'
    if (Test-Path $venvConfig) {
        $configText = Get-Content $venvConfig -Raw
        $configText = [regex]::Replace($configText, '(?im)^include-system-site-packages\s*=\s*true\s*$', 'include-system-site-packages = false')
        Set-Content $venvConfig $configText
    }
    $runtimeSite = Join-Path $root '.r11-envs/deim/Lib/site-packages'
    if (!(Test-Path $runtimeSite)) { $runtimeSite = Join-Path $root '.r11-envs/deim/lib/site-packages' }
    if (!(Test-Path $runtimeSite)) { throw "R11 runtime site-packages missing: $runtimeSite" }
    Set-Content (Join-Path $venvDir 'Lib/site-packages/r45_runtime.pth') $runtimeSite
    # Torch is already installed in the inherited base runtime and is checked
    # before launch. Do not constrain against a CUDA local version absent from
    # the configured index; pip treats that exact local-version constraint as
    # unavailable even though the matching installed runtime is visible.
    $install = Start-Process -FilePath $envPython -ArgumentList @('-m','pip','install','--disable-pip-version-check','lightly-train==0.18.0') -PassThru -Wait -RedirectStandardOutput (Join-Path $logs 'stdout.log') -RedirectStandardError (Join-Path $logs 'stderr.log')
    if ($install.ExitCode -ne 0) { throw "pip install failed: $($install.ExitCode)" }
    $verify = @'
import importlib.metadata as md, json, sys, torch, torchvision, lightly_train
from pathlib import Path
assert torch.__version__ == "2.7.1+cu128", torch.__version__
assert torchvision.__version__ == "0.22.1+cu128", torchvision.__version__
assert md.version("lightly-train") == "0.18.0", md.version("lightly-train")
print(json.dumps({"python":sys.version,"torch":torch.__version__,"torchvision":torchvision.__version__,"lightly_train":md.version("lightly-train"),"torch_path":torch.__file__,"lightly_train_path":lightly_train.__file__,"cuda_available":torch.cuda.is_available(),"packages":{d.metadata["Name"]:d.version for d in md.distributions()}},indent=2))
'@
    $verifyPath = Join-Path $base 'verify.py'
    Set-Content -Path $verifyPath -Value $verify
    $check = Start-Process -FilePath $envPython -ArgumentList @($verifyPath) -PassThru -Wait -RedirectStandardOutput (Join-Path $base 'environment.json') -RedirectStandardError (Join-Path $logs 'verify.stderr.log')
    if ($check.ExitCode -ne 0) { throw "runtime import verification failed: $($check.ExitCode)" }
    $pipCheck = Start-Process -FilePath $envPython -ArgumentList @('-m','pip','check') -PassThru -Wait -RedirectStandardOutput (Join-Path $logs 'pip-check.stdout.log') -RedirectStandardError (Join-Path $logs 'pip-check.stderr.log')
    Set-Content (Join-Path $logs 'pip-check.exit_code.txt') $pipCheck.ExitCode
    if ($pipCheck.ExitCode -ne 0) { throw "pip check failed: $($pipCheck.ExitCode)" }
    $code = 0
} catch {
    $_ | Out-File (Join-Path $logs 'launcher-error.log')
    $code = 1
} finally {
    Set-Content (Join-Path $logs 'exit_code.txt') $code
}
exit $code
