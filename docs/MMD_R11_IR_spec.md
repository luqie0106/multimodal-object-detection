# R11: IR-only YOLO11s baseline

R11 tests whether the competition's infrared stream can independently support the same YOLO11s route used by the earlier RGB B model. It uses the official frozen 1,400-image training and 600-image holdout split, the same COCO-initialized YOLO11s checkpoint, seed, optimizer selection, and requested BT1 RGB60 arguments.

## Data handling

`r11_ir.py prepare` accepts the original extracted `Train2000` directory or `Train2000.zip`. It reads only `infrared/` and `labels/` and writes a derived dataset under `runs/data/r11-ir-uint8/Train2000` by default. The derived dataset uses Ultralytics' ordinary three-channel image loader. The IR files are copied byte for byte to `visible/`; the original label files are copied to `labels/`. Pixel values and channel order are unchanged, and no per-image scaling or silent bit-depth truncation is used. The preparer rejects source formats outside 8-bit PNG/JPEG rather than guessing a conversion.

The audited official archive has SHA-256 `791d8433…27954116`; `infrared/` contains 1,851 PNGs and 149 JPEGs. PNG IHDR and JPEG SOF headers show 8-bit samples. All 2,000 decode as RGB, with 1920×1080 PNGs and 640×360 JPEGs. Raw channel ranges are 0–255 for R, G, and B, and 121 images have three exactly identical channels. The training loader presents the source RGB data as BGR, as in the RGB baseline. Since the source already has three 8-bit channels, R11 copies the files unchanged. Before a formal run, `prepare` validates all 2,000 images and labels against the frozen manifests and records hashes and the metadata above. Re-running preparation checks the cache against this record and rejects a changed source or modified cache.

## Training recipe

`mmd_r11_ir.json` pins YOLO11s initialization SHA-256 `85a76fe8…502d5`, seed 0, deterministic mode, 60 epochs, 1024 input, batch 4, NBS 16, AMP, mosaic, and close-mosaic 10. The old RGB run saved `optimizer: auto`; at 5,280 estimated iterations, this repository's Ultralytics resolves it to AdamW with `lr0=0.000625`, momentum `0.9`, and warmup bias LR `0.0`. The trainer verifies that runtime resolution instead of substituting a guessed optimizer.

H600 validation selects `best.pt` using the same routine as the RGB run. H600 is not included in the training list. `last.pt` retains FP32 EMA, optimizer moments, GradScaler state, LR schedule, and the epoch log prefix so an interrupted run can resume with the same optimizer state. A recovery smoke uses `--interrupt-after-epoch 1`, then `--resume --interrupt-after-epoch 2`; the first process exits 75 after committing its epoch checkpoint.

## Commands

```bash
python r11_ir.py prepare --source /path/to/Train2000.zip
python r11_ir.py preflight --name r11-ir-yolo11s-1024-b4-60ep \
  --weights weights/pretrained/yolo11s.pt --weights-sha256 85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5
python r11_ir.py fit --name r11-ir-yolo11s-1024-b4-60ep --stop-file runs/rgbdt/r11.stop \
  --weights-sha256 85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5
python r11_ir.py inspect --name r11-ir-yolo11s-1024-b4-60ep --weights-sha256 85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5 --complete
python r11_ir.py collect --name r11-ir-yolo11s-1024-b4-60ep --dataset runs/data/r11-ir-uint8/Train2000 \
  --weights-sha256 85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5 \
  --output runs/val/r11-ir/candidates
python r11_ir.py score --name r11-ir-yolo11s-1024-b4-60ep --eval-dataset /path/to/Train2000 \
  --candidate-dir runs/val/r11-ir/candidates --output runs/val/r11-ir/score
```

`fit`, `inspect`, and `collect` all use the prepared derived dataset as `--dataset`. Its `visible/` files are byte-identical to source IR, so H600 candidate collection can read the same derived IR data and preserves the split's original image stems. `score` uses `--eval-dataset` to read the original labeled Train2000 root.

Candidate scoring delegates to the shared R11 evaluation module for single-model and enhanced F1 reporting and controlled modality deletion/addition checks. This route never reads or scores Test1000.
