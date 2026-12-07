# Final CPU admission result

Attempt05 completed on Tianxuan, exit0 / passed=true: 16 rectangles, one same-backend square exact parity check, 86.780s total, 1887.74MiB peak RSS. Full H600/AP/GPU evaluation NOT RUN. See docs/evidence/spatial_rgbir_20261207/rect-cpu-attempt05.json and the handoff. Do not rerun this completed attempt.

# C4 equal-pixel-budget rectangle admission

Status: attempt05 is running in Tianxuan user-systemd after preserving four earlier fail-fast/engineering attempts. Unit: `mmd-spatial-rect-c4-fixed16-20261207-attempt05.service`. It uses CPU6 at nice19/one thread with MemoryMax3GiB and CPUQuota100%; initial square-source predictions have begun writing under `runs/ops/spatial-rect-c4-fixed16-20261207/attempt-05/results/`. The final exit code and receipt remain pending.

The frozen C4 source is the R43 DEIM-D-FINE-X / HGNetv2-B5 build. The Tianxuan assets are bound by the R43 receipts:

- `runs/incoming/r43-c4/train/epoch100.pth`, SHA256 `ce9127da2f044c1d6c0602391f1267d1abe604c5b0be99f141c9cb838175d12c`.
- `runs/ops/r43-production/source/DEIM`, extracted from the pinned DEIM archive SHA256 `dd55f0a9f15cae0d72c0a65ac0a370ef652099b51fd52beba477c664c68223b5`.
- `runs/incoming/r43-c4/endpoint/candidates.json.gz`, frozen 600-image H600 native candidate cache, SHA256 `875e5e7a9f569e150c9606fedb6a87e922781157d28b7b8150b2d7eb4d183e08`.

The square control uses the checkpoint's original `[1024,1024]` config and exact pinned runtime preprocessing. It compares CPU output against the frozen GPU H600 cache as a cross-device diagnostic. The experiment then rebuilds the model's 1024 encoder positions and decoder anchors in the same CPU process and requires exact per-row equality against the untouched square pass. This second square pass validates that the adapter leaves the frozen square behavior unchanged on the same backend.

For the rectangle, `eval_spatial_size` is `[768,1344]` in H,W order. Both dimensions divide all C4 strides `[8,16,32]`; feature maps are `[96,168]`, `[48,84]`, `[24,42]`, for 21,168 anchors. The input has 1,032,192 pixels, 1.5625% fewer than 1024². Decoder anchors and valid masks are regenerated from that explicit size. The pinned encoder positional helper builds a W-by-H `ij` grid, then flattens it against H-major feature tokens. The entry's process-only position extension creates an H-by-W row-major map and retains the exact old position values for square inputs. It verifies the square cache elementwise before inference and does not modify the source files or checkpoint.

The fixed list is 16 evenly spaced entries from the signed H600 image manifest. The entry reads only visible RGB images and the existing C4 candidate cache; it does not open annotations, score AP, train, access Test1000, or change a production package. Original resolutions are read and recorded per image, including the manifest's 640x360 images; all variants use the same fixed tensor sizes and original-image postprocessing still receives `[width,height]` as in `native_runtime.py`.

The launcher creates separate `stdout.log`, `stderr.log` and `exit_code.txt` per attempt under `runs/ops/spatial-rect-c4-fixed16-20261207/attempt-NN/`; Python result artifacts are placed in each attempt's `results/` child. The entry loads effective configuration through the native runtime's JSON copy path to preserve numeric types and constructor attributes. It records source/config/weight/input identities, exact same-backend square parity for one fixed image, a cross-device square cache comparison, rectangle shapes, inference timings, and peak RSS. Square and adapter-square predictions are written before rectangle inference; rectangle rows are appended to a JSONL journal after each image. It exits with code 75 if RSS exceeds 3 GiB, MemAvailable falls below 3.5 GiB, R45's recent update median exceeds 105% of the startup baseline, R45 leaves its train stage, or the 25-minute wall budget expires.

The entry has passed local Python syntax compilation and launcher shell syntax validation only. The full C4 CPU admission remains pending execution; no result should be inferred from these static checks.
