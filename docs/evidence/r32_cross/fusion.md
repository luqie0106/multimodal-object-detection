# Frozen Cross fusion: interface and CPU replay

`r32_cross_fusion.py` consumes two **admitted official Test1000 raw candidate files**: true-IR R6 D-FINE BestAP and R7 DEIMv2-L Final, in those roles. Its output is directly usable by the existing results writer. Arm keys are recipe names, independent of assigned submission version IDs.

| Arm key | WBF input after the 16 V12 streams | Final ranking |
|---|---|---|
| `cross-x-realcredit` | R6 × 0.5, R7 × 0.5, XFinal × 4; total 20.5 | Original R31 RealCredit **full** head |
| `cross-realcredit` (R31 D) | R6 × 0.5, R7 × 0.5; total 16.5 | Same full head |
| `codex-cross` (explicit fallback) | R6 × 0.5, R7 × 0.5; total 16.5 | Unmodified WBF scores, cutoff/top100 |

### Call from the packager

Use the original Windows `fusion` environment with assertions enabled, working directory the project root. The caller admits the route exports and supplies the candidate paths plus their verified role-specific SHA-256s. A digest on its own does not establish checkpoint/modality provenance. The file representation is a gzip JSON object `{stem: [[class, cx, cy, w, h, confidence], ...]}` in normalized image coordinates. Exact official stem coverage, finite clipped positive boxes, class IDs and ≤300 rows/image are checked with `r15_score.read_candidate_rows`. The normal all-version path is:

```python
from r32_cross_fusion import fuse_many, WITH_X, D, FIXED

outputs = fuse_many([WITH_X, D], r6=raw6_path, r7=raw7_path,
                    expected={'R6': admitted_r6_sha, 'R7': admitted_r7_sha})
# outputs[arm][stem] -> list[e05_competition_eval.Box], ordered, <=100.
# For an explicitly requested fixed-only fallback: fuse_many([FIXED], ...).
```

`fuse_test(arm, *, r6, r7, xfinal=None, head=None, expected=None)` returns the single `{stem: rows}` map. For callers that have already bound both input paths, `expected` is optional in Python; supply it for an independent byte check. The CLI requires both raw digests:

```powershell
& C:/Users/96451/.conda/envs/fusion/python.exe -B r32_cross_fusion.py `
    --arm cross-x-realcredit --r6 $raw6 --r6-sha256 $h6 --r7 $raw7 --r7-sha256 $h7 `
    --out $freshFusedJsonGz
```

The CLI writes a fresh fused `.json.gz` only (`r24_data.prediction_bytes`). Package with `make_results_zip.write_archive` from the in-memory rows or from the unpacked file. No automatic version/fallback selection. `--xfinal` and `--head` can relocate the two assets; their digests cannot be changed:

| Asset | Default path on captain | Required SHA-256 |
|---|---|---|
| Existing V14/V15 Test XFinal raw bank | `runs/ops/r32-production/v14-v15-01/cache/XFinal/candidates.json.gz` | `4d3cb4ff6660f218a73ea85d5460ad5f5e618bf447abe16aae44d7e7fcf0384b` |
| Original R31 deployment head | `runs/research/mmd-r31-astra/models/RealCredit-full.joblib` | `de8913d3781816ebd0369246bd9c7cbafada08d15304b01ab189a5f2dff4fc78` |

X identity is from the archived V15 `submission_manifest.json` and `sources/XFinal/report.json` (report SHA `dd0ee23f7b4e3822bc9ef3af13a74dd4606039abfc39edcfb4a73990c2322799`, 299,773 Test raw rows). Head identity is from [the original R31 paired record](../r31_astra/paired.json), verified **before deserialization**. Fallback needs neither asset. Production reuses `r32_production.base` for ID/manifest, member, plan and 4,000 view-shard verification. For each of the 1,000 stems it also checks the reconstructed V12 TXT bytes against the pinned historical ZIP before returning any arm.

### Frozen H600 contract

* Base is the [R31 build order and weights](../r31_astra/build.json): the 12 unchanged YOLO streams share 3.5, then the original R, D, F at 2, 2, 4 (class-aware NMS .70), then the full + **all four** windows enhanced W at 4. Production uses `r29_astra_production.enhanced_parent(..., 'A')`: NMS on four accepted lists, concatenate with **raw full parent**, NMS again. No top100 or W replacement before joint WBF.
* Apply the original `r9_cpu.d2_rt_duplicates_lib.nms` once per raw R6, R7 and (if applicable) XFinal stream at .70. Feed these lists to `postproc_eval.fuse` in table order; class-aware WBF .75, `conf_type=avg`, default overflow false, skip .001. Fixed `codex-cross` is `submit(fused,0)` from `research/r31/run.py:migrate`; Codex's archived final candidate gzip hash matches Astra's R31 `Cross` exactly (`a0597c1ef33513a8380977922bde9ceacb18708ec12513c9bbc67ec5c2c45bc4`). The R7-only option in the historical exploratory `candidate.json` is not part of these frozen recipes.
* Learned arms use `r32_astra.pretop`: valid rows strictly above `float32(.001)`, stable descending confidence, first **200**. `r32_astra.features` and the original `r31_astra.context`/`credit` construct an ordered `float32[n,32]` matrix:
  1. Columns 0–7: WBF confidence, zero-based rank/100, log width, log height, maximum earlier same-class IoU, that rival's confidence (zero without overlap), count of earlier same-class IoUs ≥.5, count of all other same-class IoUs ≥.5.
  2. Columns 8–19: **post-NMS R6** credit. At .50, .75, .90, .95, in order, emit `[best unrestricted IoU × witness confidence, best unspent value, unrestricted − unspent]`. Consume the fresh witness in original proposal order; reset capacity for each threshold and source.
  3. Columns 20–31: identical ordering for **post-NMS R7**. XFinal affects proposals and thus context; it is not a third witness. No class ID, image ID, learned column selection or new calibration.
* `r32_astra.rerank` applies `sqrt(base_confidence * clip(utility, .001, 1))`, then `submit(...,0)` for the final cutoff, valid-box check and stable top100. It preserves category and geometry. Training used separate R31 fold heads for OOF evaluation; production always loads the single original full head for both learned arms.

### Actual replay and its limits

[Replay driver](fusion_replay.py) · [machine receipt and row/feature fingerprints](fusion_replay.json). Executed on captain `tianxuan` in fresh scratch `C:/Users/96451/AppData/Local/Temp/r32-cross-fusion-14140fd2dfa240359cc59d38e08d3b8d/` with separate `stdout.log`, `stderr.log`, persisted `exit.txt=0`, a 240-second limit, below-normal priority and two numerical threads. Runtime was 11.906 s, peak working set 350,277,632 bytes; NumPy 1.26.4, ensemble-boxes 1.0.11, scikit-learn 1.7.2, joblib 1.6.0. Receipt SHA-256: `e634a3c2663f8aa162120a636828e474a85bba0923ba3ab8dbe33f3d4ebe15bc`.

We fixed indices `0,60,...,540` of the 600-image manifest before opening predictions. This covers **10 images, 40 actual local windows, all five folds**, 2,000 pretop rows per learned arm, and 1,000 output rows per arm. On these stems:

1. Raw historical members and four accepted lists reproduced archived full-length `FullLocal-A` exactly, then archived V12 top100 exactly. The same production `image_arms` used by `fuse_many` reproduced fixed Cross rows exactly. Both Cross pretop200 and fixed Cross+Final top100 equaled their archives.
2. Every one of the 64,000 `float32` entries for Cross+Final (2,000 × 32) equaled the corresponding feature slice from hash-checked `Refit-Final.npz`; only `x` was opened. For D, features equaled the legacy ordered R31 feature construction, and the input rows equaled the archived R31 Cross pretop. Archived held-out **fold** heads reproduced both saved `RealCredit` and `Refit-Final-transfer` top100 rows exactly, including coordinates, scores and order (before text rounding).
3. The actual **full** R31 head ran on both sets of sampled proposals. All returned rows equaled the original R31 score formula evaluated directly on the legacy feature layout. The receipt records one complete-row fingerprint per stem per arm. These full-head rows are **new deployment-function witnesses**; there is no historical full-head H600 prediction archive to compare them to.

No AP, head fit, labels, Test images, or detector forward was used. This replay covers numerical fusion on the fixed H600 sample, not all 600 images, production Test row emission, route export parity, or packaging. The runtime Test checks described above execute when `fuse_many` is called on admitted production inputs.
