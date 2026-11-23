$ErrorActionPreference = 'Stop'

$repo = $PSScriptRoot
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$model = 'runs/rgbdt/bt1-rgbdt-yolo11s-1024-b4-60ep/weights/best.pt'
$manifest = '.e02-split/multimodal_val_30.txt'
$dataset = 'datasets/Train2000'
$output = 'runs/val/wave0/zip-bt1a'
$logs = Join-Path $repo 'runs/val/wave0/zip-bt1a-logs'

Set-Location -LiteralPath $repo
Get-Item -LiteralPath $conda, 'make_results_zip.py', $model, $manifest, $dataset | Out-Null
if (Test-Path -LiteralPath $output) {
    throw "Scoring output already exists: $output"
}
New-Item -ItemType Directory -Path $logs | Out-Null

$stdout = Join-Path $logs 'stdout.log'
$stderr = Join-Path $logs 'stderr.log'
$exitFile = Join-Path $logs 'exit_code.txt'
$env:PYTHONIOENCODING = 'utf-8'
$command = '/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u make_results_zip.py --model "{1}:1024" --val-list "{2}" --dataset "{3}" --device 0 --cap 0 --output "{4}""' -f $conda, $model, $manifest, $dataset, $output

Write-Host "Scoring BT1-A. Progress is written to $stdout"
$code = 1
try {
    $process = Start-Process -FilePath $env:ComSpec -ArgumentList $command -WorkingDirectory $repo -NoNewWindow `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr -Wait -PassThru
    $code = $process.ExitCode
} catch {
    $_ | Out-String | Add-Content -LiteralPath $stderr -Encoding UTF8
} finally {
    Set-Content -LiteralPath $exitFile -Value $code -Encoding Ascii
}
Write-Host "R0-A exit code: $code"
exit $code
