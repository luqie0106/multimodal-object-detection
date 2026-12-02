# R32 production handoff (Windows project root)

No version number or checkpoint is selected here. A plain arm appends the admitted X Final or Best EMA at weight 4 to the exact V12 streams (total 19.5). `LocalCredit-Final` uses the same Final proposals. Neither arm drops V12's full/four-window enhanced parent. R28's **V10** replace4 control does not define a V12 replacement. R6/R7 and arms that need them are blocked while their weights and admission are missing.

## 1. CPU admission for each selected X

Use the actual successful R32 X-study `evidence/admission.json`, produced only after R28's final **and** best exports/validation. Deploy these root `r32_production*` files with the exact research code they reference. In PowerShell 7:

```powershell
$deim = '.\.r11-envs\deim\Scripts\python.exe'
$fusion = 'C:/Users/96451/.conda/envs/fusion/python.exe'
$src = 'XFinal'  # or XBest, if selected
$prep = 'runs/ops/r32-preparation'
$profile = "$prep/$src-profile.json"
# Set $matrix to the completed X study's evidence/admission.json.
& $deim -B r32_production_export.py profile --source $src --matrix-admission $matrix --out $profile
if ($LASTEXITCODE) { throw 'Profile creation failed' }
$hp = (Get-FileHash $profile).Hash.ToLowerInvariant()
$aid = "admit-$src-01"  # new identifier per attempt
pwsh -NoProfile -File .\r32_production_windows.ps1 -Mode Start -Phase Admit -JobId $aid -InputFile $profile -Sha256 $hp -Source $src -Minutes 15
pwsh -NoProfile -File .\r32_production_windows.ps1 -Mode Wait -JobId $aid
if ($LASTEXITCODE) { throw 'CPU admission failed' }
$admission = "runs/ops/r32-production/$aid/admission.json"
```

`profile` hashes the actual checkpoint, candidate gzip, H600 score/report, native evaluation and effective configuration. `admit` hides CUDA before importing torch, restores and fingerprints the complete EMA, checks the pinned DEIMv2 source/runtime and class map, and compares eight manifest-spaced inputs from the official H600 val dataset (loader workers=0) to the RGB/empty-target production transform bit-for-bit. It verifies `[width,height]` and exercises the official query-class top300 postprocessor on synthetic tensors. It performs **zero detector forwards**. Real H600 FP32 export evidence comes from the original R28 stages. Use the original Train2000 root, exact R28 `.r11-envs/deim` environment and runtime files; no missing dependency is fetched.

## 2. Bind the selection, then authorize its file digest

Do this only after selection. `$versions` is a mapping of **newly assigned** version IDs to `@{route='none'; x='XFinal' or 'XBest'; head=$null}`. LocalCredit is restricted to XFinal. Its `head` is the following record (all paths below are the actual outputs from the selected successful study/deploy attempts):

```powershell
function Ref($path) { @{ path=[string]$path; sha256=(Get-FileHash -LiteralPath $path).Hash.ToLowerInvariant() } }
# Only for the selected LocalCredit-Final arm:
# $head = Ref $fullJoblib
# $head.kind = 'LocalCredit-Final'
# $head.deployment = Ref $deployEvidenceJson      # deploy attempt: evidence/deployment.json
# $head.training = Ref $oofTrainingJson          # x attempt: evidence/training/LocalCredit-Final.json
# $head.witness = Ref $localWitnessJson          # x attempt: evidence/local-witness.json
# $versions[$assignedId] = @{route='none';x='XFinal';head=$head}
# Build $sources for exactly the distinct parents used across $versions, e.g.:
$sources = @{}; $sources[$src] = @{profile=(Ref $profile);admission=(Ref $admission)}
# $selectionRecord is your actual H600 selection/decision record. $freeze must be a NEW path.
$code = (& $fusion -B r32_production.py code-hashes | Out-String | ConvertFrom-Json -AsHashtable)
$freezeRecord = @{schema='mmd-r32-freeze-v1';state='frozen';selection=(Ref $selectionRecord);versions=$versions;sources=$sources;code=$code}
if (Test-Path $freeze) { throw 'Refusing to replace a freeze' }
$freezeRecord | ConvertTo-Json -Depth 10 | Set-Content $freeze -Encoding utf8
$digest = (Get-FileHash $freeze).Hash.ToLowerInvariant()
& $fusion -B r32_production.py check --freeze $freeze --sha256 $digest
& $fusion -B r32_production.py ready --freeze $freeze --sha256 $digest
```

`check` inspects the freeze and project sources only. `ready` verifies the external H600 evidence/model hashes and, for LocalCredit, loads the **newly deployed full** head in the R31/R32 fusion environment. The bound training record, feature matrix digest and witness specification must agree with the deployment record. Review the file and obtain production authorization for that exact digest, selected versions and wall-time budget. Do not use the R31 head, a fold checkpoint, H600 candidate rows, or a historical results ZIP as a stand-in for production inputs.

## 3. Authorized shared export and delivery

```powershell
# Use the approved SHA, a fresh $job and the approved $minutes (one wall deadline includes all stages).
pwsh -NoProfile -File .\r32_production_windows.ps1 -Mode Start -Phase Production -JobId $job -InputFile $freeze -Sha256 $approvedSha -Minutes $minutes -AuthorizeProduction
pwsh -NoProfile -File .\r32_production_windows.ps1 -Mode Wait -JobId $job
```

Run on the original Windows host with the sealed R29/V10 history. The interactive local scheduled task survives SSH disconnect (user must remain logged on), refuses competing GPU/Python workloads, and uses the shared GPU mutex, temporary sleep hold, and private Job Objects. Each selected **distinct** X costs 1,000 FP32 RGB forwards; multiple versions sharing Final export it once. A typed CUDA OOM receives at most one unchanged retry within the original deadline and after cleanup, with hash-bound completed image shards reused. Generic runtime errors, input drift, deadline and cleanup failures stop the attempt. There is no retry across jobs, model substitution or automatic platform upload. Budget on the actual machine; this adapter has no measured Test1000 runtime.

`runs/ops/r32-production/<job>/` contains the immutable input snapshot, authorization, separate per-stage `stdout.log`, `stderr.log`, process/exit records, exported bank and receipts. CPU fusion verifies all 4,000 historical view hashes and reconstructs every V12 TXT against the published archive. LocalCredit uses V12+Final pretop200, `a1024` **as-is** then XFinal classwise NMS70, 32 features, the selected head and original score transform/top100. A fresh candidate replay checks the final TXT bytes. Successful `delivery/<version>/{results.zip,project_version.zip,final_validation.json}` is published only after complete validation. The project ZIP contains the adapter, configs, bound source reports, selection, and selected LocalCredit head/provenance where applicable. Detector checkpoints, dataset, original V12 banks and upstream R28/V12 runtime assets are external; restore the paths in the freeze/profile for replay.
