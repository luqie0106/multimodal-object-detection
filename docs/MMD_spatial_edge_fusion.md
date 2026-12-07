# MMD spatial edge fusion audit

Date: 2026-12-07. Experiment identity: `spatial-edge-20261207` (descriptive ID; no R48 assigned). Current workspace HEAD: `f0cc162ae862d7a52050e74825d1337f2f845e80`.

## Current delivery status

R10 input transfer is complete: 17 existing files were copied directly from AutoDL to Tianxuan, never through Mac. The actual raw audit passed: 991800 rows, 551 tiled images and 49 fallback images, matching SHA and window metadata. The complete original B0/B1/B2 replay with 600 scene draws finished with exit0 at `runs/ops/spatial-edge-20261207/r10-replay-01/results/r10_fix.json`. The table below matches this actual replay. B3 core and synthetic checks are complete, but its end-to-end scoring runner and actual B3 results are **NOT COMPLETE** at final delivery. No independent B3 task is confirmed scheduled; the next session must finish the fixed-cluster adapter, then score using the existing inputs and completed controls. Do not rerun the old bootstrap. V35–V38 B3 production-pool scoring is NOT RUN.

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

The current core consumes a frozen cluster; it is not a data loader or end-to-end WBF trace exporter. Actual R10 rows are now available and validated, but the fixed-cluster end-to-end adapter is unfinished, so **B3 was not scored** and no strong-pool gain is claimed. V35–V38 production delivery archives contain final competition packages; this task did not read those predictions.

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
| B3 edge-visible fusion | Historical B0, mAP 48.4201 | Core and synthetic contracts complete; raw experiment NOT RUN | NOT RUN | 0 GPU; <0.1 s synthetic CPU on TX | Engineering contract only | Raw cache is available; finish the B0 fixed-cluster trace adapter and actual B3 scorer |
| V35–V38 strong pools | Frozen no-Full H600 proxy pools | NOT RUN | NOT RUN | 0 | Outer fixed-cluster B3 scoring is not implemented | Do not infer a V35–V38 gain from legacy R10 |
