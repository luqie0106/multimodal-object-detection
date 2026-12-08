# MMD spatial edge fusion audit

Date: 2026-12-07. Experiment identity: `spatial-edge-20261207` (descriptive ID; no R48 assigned). Current workspace HEAD: `f0cc162ae862d7a52050e74825d1337f2f845e80`.

## Current delivery status

R10 input transfer is complete: 17 existing files were copied directly from AutoDL to Tianxuan, never through Mac. The actual raw audit passed: 991800 rows, 551 tiled images and 49 fallback images, matching SHA and window metadata. The complete original B0/B1/B2 replay with 600 scene draws finished with exit0 at `runs/ops/spatial-edge-20261207/r10-replay-01/results/r10_fix.json`. The table below matches this actual replay. B3 is now **COMPLETE on the single-model H600 replay** (exit0, 85 s; see "B3 actual result" below). V35–V38 B3 production-pool scoring is **NOT RUN** (see the limitation there). Do not rerun the old bootstrap.

The asset-access section below records the earlier failed Windows lookup, before the user supplied the working AutoDL connection. Its missing-cache statements apply only to that earlier stage. Current inputs are on Tianxuan at `runs/ops/spatial-edge-20261207/inputs/`; transfer and audit receipts are retained there.

Those legacy scores are for one D-FINE-L RGB detector on the historical H600 holdout. They are not V35–V38 production-pool results. The old “full image” anchor was the same D-FINE-L checkpoint at size 768, so the numbers cannot establish a production gain for the current V35–V38 pools.

| Historical R10 arm | mAP50–95 | AP50 | AP75 | AP90 | AP95 | Δ mAP vs A0 (95% scene CI) | Δ AP90 vs A0 (95% scene CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 whole image 768 | 50.0677 | 74.9386 | 51.1836 | 21.1631 | 8.7070 | — | — |
| B0 raw tiles + A0, fixed fallback | 48.4201 | 73.3640 | 49.8291 | 18.7352 | 5.4362 | −1.6476 [−4.1200, −0.1968] | −2.4280 [−8.0829, +0.7647] |
| B1 conditional edge deletion + A0 | 48.9814 | 74.0674 | 50.4419 | 19.2564 | 5.6837 | −1.0862 [−3.6011, +0.2197] | −1.9067 [−7.8364, +0.9980] |
| B2 delete all internally touching tile rows + A0 | 50.2694 | 75.4427 | 51.3945 | 20.1162 | 7.9695 | +0.2017 [−0.9124, +1.0241] | −1.0470 [−2.1834, +0.5757] |

B1 uses the previously frozen R2 definition: a tile-side prediction is internally touching when it is within `<2 px` of an interior tile edge; delete it only if another window has a same-class, non-touching box with IoU `>=0.50`. B2 removes every internally touching prediction. An original-image boundary is not an interior tile edge. Both historical controls change the candidate set, unlike B3, which holds candidate rows, NMS, top-300, WBF cluster membership, member scores, and final top-100 policy fixed while changing only coordinates.

The committed raw identity is SHA-256 `399e1da09c1004da3d4e3db0287d86884ad3bf804b4536ceb18f121fa43e7c78`, representing 551 tiled images × 6 windows × 300 queries = 991,800 rows. The historical source lists the AutoDL path `/root/autodl-tmp/mmd/runs/route2_r10/candidates/route2-r10-a1-tile768.raw.json.gz` and a Windows copy under `D:\mmd-data\r10_cands\`.

## B3 core implementation

[fusion.py](../research/spatial_edge/fusion.py) is the small geometry core. It reconstructs the R10 row’s tile window from `tile_id`, uses the historical `<2 px` side rule, and leaves a real image border visible. Its caller supplies clusters already associated by the B0 WBF operation. The function keeps each frozen cluster’s class, member list, and confidence; for each edge it averages only visible observations using the existing `score × source_weight`. If no tile member observes an edge, it uses that cluster’s whole-image anchor. Without an anchor, any edge with no visible observation drops the cluster and records the missing sides. It never uses GT or joins different frozen clusters.

R10 raw rows contain both pre-clip tile-pixel boxes and pre-clip original-pixel boxes. `r10_member_from_raw_row` preserves those coordinates and does not clip them implicitly. The legacy B0 adapter clipped original coordinates to image bounds before filtering zero-area rows; `clip_r10_original_box` exposes that same operation and the sides it clipped so a future runner can count it. That runner must compute visibility from the raw tile-pixel coordinates, record pre-clip overhangs, apply the frozen B0 NMS/top-300 path, freeze B0 WBF cluster membership and confidence, then call `fuse_frozen_cluster` without rematching.

The core consumes a frozen cluster; the end-to-end adapter that traces B0 WBF membership lives in [run_r10_b3.py](../research/spatial_edge/run_r10_b3.py). V35–V38 production delivery archives contain final competition packages; this task did not read those predictions.

## B3 actual result (single D-FINE-L, historical H600)

Experiment `spatial-edge-20261207-r10-b3`. Scope: A0 whole-image 768 + R10 raw tiles, one checkpoint, H600 only. **Not a V35–V38 production result.** GT is read only by the scorer; it never takes part in candidate selection or coordinate fusion. Clusters are the B0 WBF clusters, traced rather than rematched.

### Adapter gate (run before B3)

`--b0-only`, attempt02, exit0, 44.2 s, peak RSS 810,416 KiB. Passed all of: traced WBF equals the real `postproc_eval.fuse()` on all 551 tiled images (275,922 clusters); raw geometry equals `asset-audit.json` (9 reversed or zero-area rows, 77,852 rows outside the image before clipping); A0 / B0raw / B2 mAP equal the completed replay with delta 0.0 pp. attempt01 failed (exit1, kept at `b3-01-b0check-attempt01-failed-visibility-rounding`): on 94 of 991,791 rows the collector decided edge contact on unrounded values and stored 2-decimal coordinates, so a stored 2.00 or 766.00 can be a rounded 1.996 / 766.004. Rows whose stored internal-touch flag is 1 are treated as touching on that rounded boundary (`visibility_rounding_resolved`); flag-0 rows keep the strict `<2 px` rule. After this, reconstructed visibility agrees with the stored flag on every NMS survivor. Image-border contact stays visible.

### Scores (mAP and AP in %, scene bootstrap 600 draws, seed 20261206)

| Arm | mAP50–95 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| A0 whole image | 50.0677 | 74.9386 | 51.1836 | 21.1631 | 8.7070 |
| B0raw | 48.4201 | 73.3640 | 49.8291 | 18.7352 | 5.4362 |
| B2 | 50.2694 | 75.4427 | 51.3945 | 20.1162 | 7.9695 |
| B3dropOnly (B3 deletion set, B0 coordinates) | 49.9185 | 75.3751 | 51.4061 | 19.4451 | 5.5552 |
| **B3** | **50.3782** | 75.3517 | 51.3376 | 20.4049 | 8.6352 |

| Paired difference (pp) | mAP50–95 | AP75 | AP90 | AP95 |
|---|---|---|---|---|
| B3 − B0raw | +1.958 [+0.971, +3.672] | +1.509 [+0.371, +2.868] | +1.670 [−0.706, +6.328] | +3.199 [+0.832, +8.247] |
| B3 − A0 | +0.311 [−1.459, +1.288] | +0.154 [−1.579, +1.874] | −0.758 [−2.283, +0.872] | −0.072 [−2.420, +1.534] |
| B3 − B2 | +0.109 [−1.054, +0.664] | −0.057 [−1.287, +0.614] | +0.289 [−0.790, +1.004] | +0.666 [−0.744, +1.309] |
| B3dropOnly − B0raw | +1.498 [+0.515, +2.852] | +1.577 [+0.409, +2.983] | +0.710 [+0.145, +2.345] | +0.119 [+0.001, +2.119] |
| B3 − B3dropOnly | +0.460 [+0.024, +1.183] | −0.068 [−0.280, +0.103] | +0.960 [−1.276, +5.419] | +3.080 [+0.724, +7.698] |

### Candidate deletion and coordinate change

- 47,581 of 275,922 clusters (17.2%) have an edge no tile member sees and no whole-image anchor, so B3 drops them. Their B0 confidence is low (mean 0.056, median 0.037, p95 0.159), but 11,474 of them sat in the B0 final top100. Every image is saturated at 100 boxes in every arm (60,000 boxes each), so deletion frees slots for lower-ranked clusters rather than shrinking the output. All 551 tiled images lost at least one cluster. Missing edges: left 12,823, top 18,276, right 12,235, bottom 12,754.
- Because deletion occurred, `B3dropOnly` was added as required. Of the +1.958 pp B0→B3 gain, +1.498 pp (about 76%) is already obtained by deletion alone and +0.460 pp (about 24%, lower CI bound +0.024) by coordinates.
- Coordinates changed on 2,761 clusters (left 648, top 879, right 538, bottom 827). Almost all came from the whole-image anchor (647/878/535/825), so B3 mostly replaces a cut tile edge by the A0 edge. Mean edge shift 14.6–25.1 px (median 6.3–12.1); mean B0-vs-B3 box IoU on changed clusters 0.947.
- Top-100 greedy matches vs B0raw: IoU.90 B3 +47/−8 (990→1029), B2 +47/−12, A0 972; IoU.95 B3 +44/−2 (314→356), B2 350, A0 335. dropOnly adds almost none (IoU.90 +1/−0, IoU.95 +0/−0), so the high-IoU hits come from the coordinate change.
- GT cohorts (4,028 GT): GT crossing an interior window edge (1,789) IoU.95 matches B0 238 → B3 280 (A0 265); non-crossing GT (2,239) B0 76 → B3 76 (A0 70). Area and aspect cohorts are in the JSON.
- By area (standard COCO groups): small AP A0 24.63 → B3 28.04; large AP A0 67.17, B0raw 61.77, B3 64.63. Tiles help small objects; whole image is still better on large ones.
- Per class, the B0→B3 gain is concentrated in tricycle: 51.83 → 66.00 (+14.17, about 1.18 pp of the 1.96 pp mean) while A0 has 71.42. Excluding tricycle, B3 − B0raw is about +0.8 pp. Against A0, B3 is lower on seat (−2.6), tricycle (−5.4), boat (−1.0) and sign (−1.0), higher on person (+2.5).

### Interpretation

B3 clearly beats B0 and the CI excludes zero, and it recovers the AP95 that tile cutting destroyed (8.64 vs A0 8.71). It does **not** separate from A0 (+0.31 pp, CI crosses zero, AP90 −0.76 pp) or from the cheaper B2 deletion control (+0.11 pp, CI crosses zero). Most of the mAP gain comes from deleting clusters, which B2 already does without per-edge logic, and a single rare class carries about 60% of it. Per-edge fusion contributes a real but small, high-IoU localization gain (AP95 +3.08 pp, +44 IoU.95 matches against 2 lost). **This does not show that the slicing route is effective**; it shows that the cut-edge damage in B0 is repairable. Single checkpoint, one holdout, exploratory.

### V35–V38 limitation (asset check before the approved re-dump; resolved by the next section for H600)

Not run. The reviewer asked to keep the strong-pool check open on the strength of the coordinate contribution (+0.460 pp vs B3dropOnly, CI excludes 0; AP95 +3.08 pp), so the assets were checked. Two experiments must not be confused.

**CPU-A: reuse B3 as an extra candidate stream (no new inference).**
- Same images: the R10 manifest and the pinned pool H600 manifest (`mmd_r38_r39_v16.json` → `.e02-split/multimodal_val_30.txt`) share all 600 stems (intersection 600/600).
- **Blocking gap: per-box B3 predictions were never persisted.** `b3_results.json` holds only aggregates; the runner kept the B3 boxes in memory and wrote nothing else (`b3-01-full` has no prediction file). Persisting them means re-running the unchanged runner with a dump (about 85 s CPU, bit-identical by the parity gate), which the reviewer excluded as "do not recompute B3". Not done; needs a decision.
- Contract limits even with boxes: V36/V38 use the 32-D TransferExpanded head, which is kind-independent, and `research/r45/evaluate.py::add_native_rows` already appends an extra raw stream as kind −1, so a B3 stream could be added there. V35/V37 use the 35-D head with a 3-kind one-hot (WBF/C4/Best); a new kind is outside the frozen head, and V37 explicitly forbids relabeling a stream as an unseen kind. Putting B3 inside the frozen WBF would change the frozen stream list and weights. So CPU-A could cover V36/V38 only, as an added native stream.
- The B3 stream comes from one D-FINE-L RGB checkpoint (`3a76a83c…`) at mAP 50.38, against about 59.9 for the pools. Its checkpoint SHA does not appear in the frozen pool spec; I did not verify whether it is related to the pool's RGBIR D-FINE stream R6.

**GPU-B: regenerate tiled candidates for the strong parents.** The 19 frozen base streams contain one tiled stream (`F1/r1_tiles_2x2`), none for Final/Best/C4 or the D-FINE-L parent with R10 geometry. Per-edge fusion on them needs raw rows with tile ids and pre-clip coordinates from new tiled GPU inference on H600, plus the same on Test1000 for any submission. NOT RUN; R45 owns the GPU.

**Production path.** The R10 A0/A1 caches are H600-only. A `find / -xdev` by the names `route2-dfine-l8_s0*` and `route2-r10-*` found nothing on Tianxuan outside `inputs/`; I did not search for Test1000 candidates or the checkpoint by content, so their absence is not established. A positive CPU-A result would remain an H600 proxy; a submission would need tiled Test1000 candidates, which as far as examined means GPU inference.

No V35–V38 gain is claimed.

### B3 as an extra WBF stream in V35–V38 (approved CPU rescoring, H600 only)

Experiment `spatial-edge-20261207-b3-pool-rescore`. The approved re-dump (`b3-02-dump`, exit0, 86 s) persisted per-box B0raw / B3 / B3dropOnly banks; every metric equals `b3-01-full` (only 13 cohort floats differ, at most 2.2e-16). Wiring follows the teammate-verified `tools/teammate/r44_rescore.py`: rebuild the frozen no-Full proxy, reproduce the recorded baseline (tolerance 1e-7 mAP fraction; all four reproduced, V37 −3.07e-8 as the teammate also saw), append **one extra WBF stream** (class-aware NMS 0.70, fixed weight 1, never aliased as C4/Best/Final/C3), WBF total weight becomes base+1, frozen scene-fold OOF heads, no refit, no weight search. This is a new WBF stream, not a new native alternative source, so no 35-D one-hot kind is needed or invented. The teammate script itself cannot run on Tianxuan (its imports require Windows), so [rescore_pools.py](../research/spatial_edge/rescore_pools.py) re-implements the same wiring on the portable R47 loading path. Cross-check: V36+A0 +0.031 and V36+A1 −0.006 equal the teammate's numbers.

Δ mAP50–95 vs the frozen baseline, pp (scene bootstrap, 600 draws, seed 20261207); baselines V35 59.8070, V36 59.9834, V37 59.9470, V38 60.0255:

| Stream | V36 (32-D) | V38 (32-D) | V35 (35-D) | V37 (35-D) |
|---|---|---|---|---|
| A0 whole 768 | +0.031 [−0.09, +0.17] | +0.007 [−0.05, +0.09] | −0.039 [−0.22, +0.07] | +0.003 [−0.15, +0.13] |
| A1 tile 768 | −0.006 [−0.11, +0.12] | +0.003 [−0.12, +0.13] | −0.087 [−0.22, +0.01] | −0.018 [−0.13, +0.24] |
| B0raw | +0.001 [−0.11, +0.15] | +0.054 [−0.04, +0.16] | −0.013 [−0.19, +0.06] | −0.041 [−0.14, +0.25] |
| B3dropOnly | +0.026 [−0.09, +0.16] | +0.058 [−0.04, +0.16] | −0.011 [−0.19, +0.07] | −0.032 [−0.13, +0.26] |
| **B3** | **+0.024** [−0.09, +0.16] | **+0.059** [−0.04, +0.16] | **+0.001** [−0.18, +0.08] | **−0.032** [−0.13, +0.26] |

Paired differences of B3 (pp): vs B3dropOnly −0.002 / +0.001 / +0.012 / −0.000 (V36/V38/V35/V37; every CI contains 0); vs B0raw +0.024 [−0.002, +0.048] / +0.005 / +0.014 / +0.009; vs A0 −0.007 / +0.051 / +0.040 / −0.035; vs A1 +0.030 / +0.056 / +0.088 / −0.014. All CIs cross zero.

Top-100 same-class IoU coverage, B3 vs baseline (new/lost GT): IoU.90 +27/−14 (V36), +19/−9 (V38), +22/−14 (V35), +27/−15 (V37); IoU.95 +8/−4, +6/−7, +4/−5, +8/−5. AP90 for B3: +0.176 / −0.017 / +0.104 / +0.177 pp.

Reading. (1) Inside the strong pools B3 is at most a weak positive: +0.059 (V38) and +0.024 (V36), ≈0 on V35 and negative on V37; mean over the four 0.013 pp. (2) The B3 − B3dropOnly difference is ≈0 everywhere, so the coordinate repair that was worth +0.46 pp on the single model contributes essentially nothing once the stream is one of 20+ WBF votes; the single-model AP95 gain does not carry over. (3) B3 is not reliably better than simply adding A0 (better on V38/V35, worse on V36/V37). (4) The size of these deltas is within the range the H600 proxy overstates online (earlier rounds measured a roughly 0.45 factor), so no stable gain is claimed. Under the production-admission rule (cheap candidate, weak positive allowed, never described as stable) B3 as a weight-1 WBF stream qualifies for a trial recipe on V38 (+0.059) and, more weakly, V36 (+0.024); V35 and V37 do not. Caveat that blocks any submission: the stream needs the same D-FINE-L RGB checkpoint run at whole-image 768 and in 768 tiles on Test1000. The H600 caches cannot be reused, and that inference is GPU work I have not scheduled behind R45. I did not check that Test1000 inputs or the checkpoint file are in place.

Operational notes. First attempt `pool-rescore-01` scored V36 completely, then exited 1 on a key typo in my progress print (score.json was already saved and is valid); the fix reran only V38, V35, V37 as `pool-rescore-02` (exit0, 1379 s, peak RSS 1.73 GB, CPU5, nice 19, one thread, MemoryMax 3G, no GPU; R45 step 5998 → 6063 meanwhile, not signalled). Evidence: [V36](evidence/spatial_rgbir_20261207/b3-pool-rescore-V36.json), [V38/V35/V37](evidence/spatial_rgbir_20261207/b3-pool-rescore-V38-V35-V37.json), [dump results](evidence/spatial_rgbir_20261207/r10-b3-dump-results.json). Bank SHAs: B0raw `3bb53342…c56be4e`, B3 `a652de13…2615bd7`, B3dropOnly `75425efc…483f43`; `rescore_pools.py` `5c7041377339522ebd84c11e56a4a1bef4a10a25946f28a0528d470e0e6b5fc2`; score.json V36 `edc2c87b…242007`, others `764af941…ee505e`.

### Reproduction

Units: `mmd-spatial-edge-r10-b3-b0check-20261207` (exit1, kept), `...-attempt02` (exit0), `mmd-spatial-edge-r10-b3-full-20261207` (exit0, 85.18 s, peak RSS 817,296 KiB, CPU5, nice 19, one thread, MemoryMax 3G, no GPU). Launcher [launch_r10_b3.sh](../research/spatial_edge/launch_r10_b3.sh) with `b0check` or `full`; outputs under `runs/ops/spatial-edge-20261207/b3-01-{b0check,full}/` on Tianxuan. Hashes: runner `359b3c89d9eebda092c3a0c25a76e5698f07383d850152cad47460ad94efad80`, launcher `ad0e50167eb8707eaa13183ee3dd5271fc7896da71fb9bb2fc1cda3f10b8e4c8`, `fusion.py` `7b81b1417b2cc41d2160456953ec6ec339d7882b95de76ffcb41e5fc85a0288e`, raw `399e1da0…ee7c78`, A0 cache `e5bfcb99…e93e8c`, completed replay `r10_fix.json` `57922a4a…b3885`, result `b3_results.json` `ba0d430f0e9b77456d5e9d8ae5b31d2223ed7cdaecbec8db9a21303a82535514`. R45 was not signalled; its step moved 5949 → 5951 during the run. Evidence: [r10-b3-full-results.json](evidence/spatial_rgbir_20261207/r10-b3-full-results.json), [r10-b3-b0-adapter-check.json](evidence/spatial_rgbir_20261207/r10-b3-b0-adapter-check.json).

## Asset access and storage evidence

The expected raw basename was absent from the MMD checkout, its ignored files, the local Downloads directory, and the other checked local Route 2 worktree. Existing SSH aliases for the teammate host were unreachable or resolved elsewhere; the accessible `tx` host did not contain the AutoDL path. On Tianxuan, the exact `mmd-data/r10_cands` path was checked on the existing read-only `/mnt/windows` OS-root mount, the `/mnt/mmdtraining` subdirectory, the `/mnt/mmdprivate/windows` alias, and each existing `/run/media/luqie/{程序,工作,文件,资料,RESTORE}` NTFS volume. No target directory was found. At that earlier stage no data was transferred and no new mount was attempted. The later authorized direct AutoDL-to-Tianxuan transfer succeeded.

The complete Tianxuan `lsblk`, `findmnt`, `blkid`, permission, and exact-path output is retained in [storage_inventory.txt](../runs/ops/spatial-edge-20261207/storage_inventory.txt). R45’s data path is `/dev/nvme0n1p3` mounted at `/mnt/mmdtraining` as NTFS subdirectory `/MMD-Linux-Training`; the same device is also mounted read-only at `/mnt/windows`. It was not recursively scanned. The only unmounted NTFS partition listed by `lsblk` is `/dev/nvme0n1p4` (963 MiB, UUID `DC2CE2852CE25A52`, GPT recovery type `de94bba4-06d1-4d40-a16a-bfd50179d6ac`). `blkid -p` could not read it as the current user; `sudo -n` returned `sudo: interactive authentication is required`. It was not mounted. The four other NTFS data volumes were already mounted and their roots did not contain `mmd-data`.

## Synthetic verification

The same 12 stdlib contract checks passed on macOS and on Tianxuan Linux. They verify side-specific visibility, preservation of real image boundaries, R10 window and row mapping, fallback, explicit clipping audit, no-anchor drop, immutable member/confidence behavior, and fail-fast handling of invalid or reversed boxes. This is an implementation check only; it does not validate actual-model parity or algorithm gain.

Linux receipt: [linux-receipt.json](../runs/ops/spatial-edge-20261207/linux/linux-receipt.json), exit code `0`, Python `3.14.4`, runtime `0.04 s`, peak RSS `17,860 KiB`, no GPU/data access. The two tested source files were copied to the isolated `runs/ops` directory and matched these SHA-256 values: `fusion.py` `c99c2b46142dc6e94767c0ace48e4f68c03465fe8f42647967b16147bc0384d9`; `test_fusion.py` `a2f15dbc7a338d796380618a0c5ef09e4204eff6e004054c063c57181bc26345`. Logs and per-platform exit files are retained beside the receipt. Exact command:

```bash
python3 -m unittest discover -s research/spatial_edge -p 'test_*.py' -v
```

## Decision

| Direction | Baseline | New result | Strong-pool net gain | Cost | Evidence | Next step |
|---|---|---|---|---|---|---|
| R10 B0/B1/B2 review | Historical A0+A1 H600 mAP 48.4201 / 48.9814 / 50.2694 | Actual complete 600-draw CPU replay exit0; B2 mAP CI crosses zero and AP90 remains −1.0470 pp | Not applicable; this is a single-model legacy pool | Historical GPU inference plus CPU scoring; current task performed complete CPU replay | Historical H600, one D-FINE-L checkpoint | Keep as mechanism context; do not call a production result |
| B3 edge-visible fusion | Historical B0, mAP 48.4201 | 50.3782 (+1.958 vs B0, CI [+0.971, +3.672]); vs A0 +0.311 and vs B2 +0.109, both CIs cross zero; deletion alone gives +1.498, coordinates +0.460 | Not applicable; single-model H600 | 0 GPU; 85 s CPU on TX | Complete, exit0, adapter parity gate passed | Do not claim the slicing route works; mechanism is repairable cut-edge damage, mostly deletion |
| V35–V38 strong pools (H600 proxy, B3 as one weight-1 WBF stream) | Frozen no-Full baselines 59.807 / 59.983 / 59.947 / 60.026 | B3 Δ: V35 +0.001, V36 +0.024, V37 −0.032, V38 +0.059 pp; all CIs cross 0; B3 − B3dropOnly ≈ 0 everywhere | Weak positive on V38/V36 only; not a stable gain | 0 GPU; CPU 1379 s + 86 s re-dump | H600 proxy, 4 pools, one checkpoint; baselines reproduced | Trial-recipe candidate on V38 (then V36) under the production-admission rule; Test1000 needs D-FINE-L whole+tile inference (GPU), not scheduled |
