# Cross package contract (CPU, from completed outputs)

`r32_cross_package.py pack --version VERSION (--rows FILE | --txt-dir DIR) --delivery-root DIR --freeze FILE --asset-manifest FILE` stages on the delivery filesystem, validates, then publishes a fresh `DIR/VERSION/{results.zip,project_version.zip,final_validation.json}`. Optional `--staging-root` must be on the same filesystem. `verify` takes the same arguments except `--rows/--txt-dir` and `--staging-root`. Python entry points: `package(version, delivery_root, freeze, asset_manifest, *, rows=None, txt_dir=None, staging_root=None)` and `verify(version, delivery_root, freeze, asset_manifest)`.

`freeze` is the producer's immutable recipe/plan JSON. The assignments are **V16** = `cross-x-realcredit`, **V17** = `cross-realcredit`, **V18** = fixed `codex-cross` fallback. Only V16 includes XFinal export evidence. V16/V17 include the original 201,696-byte R31 deployment head; V18 has no joblib. `asset_manifest` is a **post-fusion** JSON receipt. It binds the frozen plan digest and the per-version output digest. Do not edit the freeze to add prediction hashes after inference. Reference paths in the receipt are absolute or relative to the receipt's directory. Never put credentials in either JSON.

Receipt keys (JSON; `ref` means `{"path": "…", "sha256": "<64 lowercase hex>"}`):

- `schema: "mmd-r32-cross-package-assets-v1"`, `freeze_sha256`, `versions: {VERSION: {"arm": ARM, "kind": "rows" or "txt", "sha256": OUTPUT_HASH}}`. Rows are a stem-keyed JSON or JSON.gz (R24 packed format); use the whole input file SHA-256. For TXT input use `txt_digest(directory)` (canonical sorted filename → length/SHA index of actual bytes). The reporter must bind the output to the actual producing arm.
- `r6_archive`: ref to the actual original D-FINE source tar (full producer digest). `r7_patch`: ref to **the original changed server `.py` file**; `r7_patch_target`: its upstream-relative `engine/...py` path. Both required even for V18. The driver and packager require a Python snapshot, not a `.patch`/`.diff` input. The packager derives a readable diff against the sealed upstream DEIMv2 ZIP and includes both representations.
- `reports: {"R6": ref, "R7": ref}`: validated `report.json` receipts. Native `mmd-r32-route2-native-export-v1` requires the hash-matched `parity.json` alongside. For `mmd-r32-route2-external-native-v1`, require the original completed-export/checkpoint/input-payload attestations and `parity_sha256: null`; no `parity.json` is read or generated. Both require the correct frozen model, archive and patch provenance. Use the accepted report hashes from the producing/import stages. `head`: ref to the exact R31 full joblib for learned arms (omit for fixed-only).
- `code`: mapping of producer-relative source/launcher names to their SHA-256; can instead be supplied as `freeze.code`. Must cover current packaging, exporter and fusion scripts. The historical runtime/config closure is restored from the pinned local V15 code ZIP; no network dependency. Optional `base_project`: ref to that exact ZIP if relocated.

## Producer (Windows PowerShell 7)

Normally `r32_cross_job.py finish` produces the receipt and packages both versions. To package an **already completed** fusion into a fresh delivery root, then independently reopen it:

```powershell
$py = 'C:/Users/96451/.conda/envs/fusion/python.exe'
$work = 'runs/ops/r32-cross/v16-v17' # fallback: runs/ops/r32-cross/fixed-cross
$v = 'V16'                          # V17 for D; V18 for the separate fixed-only plan
$dst = "$work/delivery-check"
& $py -B r32_cross_package.py pack --version $v --rows "$work/rows/$v.json.gz" --delivery-root $dst --freeze "$work/plan.json" --asset-manifest "$work/assets.json"
if ($LASTEXITCODE) { throw 'Packaging failed' }
& $py -B r32_cross_package.py verify --version $v --delivery-root $dst --freeze "$work/plan.json" --asset-manifest "$work/assets.json"
if ($LASTEXITCODE) { throw 'Revalidation failed' }
Get-FileHash -Algorithm SHA256 "$work/plan.json","$work/assets.json","$dst/$v/final_validation.json"
```

For `kind: "txt"` use `--txt-dir <directory-containing-only-final-TXTs>` instead of `--rows`; bytes, including empty files and line endings, are preserved. Every version gets exactly one pair of flat results and single-prefix project ZIPs. The published directory must not already exist. Git is not needed: `tools/route2_frozen` includes the byte-pinned historical wrappers (`train_rgbir.py`, `dfine_prepare.py` included). R6's actual original D-FINE source and YAML include tree are taken from the accepted archive; R7's original upstream ZIP, server change and effective model config travel with the submission. Detector weights, input data, original candidate banks and intermediate views remain external.

## Receiver (Mac)

Transfer both ZIPs **and** the producer's `final_validation.json`, `plan.json`, `assets.json`. Check these three JSON digests against the independently recorded Windows values. Keep the original bytes, including Windows paths: verify does not follow those paths. From this checkout (or the authenticated extracted version's project root), using Python 3.10+:

```sh
work=/path/to/received/v16-v17
v=V16
shasum -a 256 "$work/plan.json" "$work/assets.json" "$work/delivery/$v/final_validation.json"
python3 -B r32_cross_package.py verify --version "$v" --delivery-root "$work/delivery" \
  --freeze "$work/plan.json" --asset-manifest "$work/assets.json"
```

The verifier uses standard-library Python and the legacy scorer/ZIP validators; no sklearn, detector environment or image data is needed. It checks both ZIP CRCs, SHA-256 and byte sizes, project file index and base code, freeze/receipt bytes, source/head pairing, the **sealed** official filename set, 1,000 flat TXTs, six finite wire fields, canonical class IDs 0–11, positive normalized box size, bounded score and ≤100 rows/image. Derived corners use the same FP32/8-decimal tolerance as the V14/V15 receiver; the serialized fields have no tolerance. The report records total counts and legality only. It does not produce per-class or per-image distribution statistics, claim a Test score, or run inference.

Synthetic package regression on this Mac (from project root):

```sh
PYTHONPATH=. /opt/homebrew/anaconda3/bin/python -B tests/test_r32_cross_package.py -v
```
