# CFT: native proposal audit

Full fixed first 32 independent scenes, 270 GT. These are held-out training-fold native detections, not mature-pool improvements. No new training, GPU, production workloads or Test1000.

**Decision: seal this LLVIP transfer.** True aligned input did beat spatially disrupted IR, but person AP was 1.387% versus 1.382% for the same model fed RGB grayscale. At .50/.75/.90 the native person TPs were 6/1/0 (true) versus 11/3/0 (grayscale); neither found any of the 2 broad person holes in this fixed cohort. At .85 and above no strict hole was recovered. This does not rule out the modality; it does not justify H600 or a new fitting run for this transfer. Sensor pairs have matched raster dimensions; a dimension match does not imply calibrated subpixel registration.

| Arm | Native mAP50–95 (12 classes) | Before Top100 | After Top100 |
|---|---:|---:|---:|
|T|0.11558%|23|23|
|S|0.00000%|34|34|
|R|0.11513%|145|145|

## T-R: strict_old_geometry_missing

| IoU | Eligible | Left only (scenes) | Right only | Both | Left-only categories |
|---|---:|---:|---:|---:|---|
|0.50|2|0 (0)|0|0||
|0.75|19|0 (0)|0|0||
|0.85|50|0 (0)|0|0||
|0.90|69|0 (0)|0|0||
|0.95|90|0 (0)|0|0||

## T-S: strict_old_geometry_missing

| IoU | Eligible | Left only (scenes) | Right only | Both | Left-only categories |
|---|---:|---:|---:|---:|---|
|0.50|2|0 (0)|0|0||
|0.75|19|0 (0)|0|0||
|0.85|50|0 (0)|0|0||
|0.90|69|0 (0)|0|0||
|0.95|90|0 (0)|0|0||

## T-R: strict_old_and_both_control_geometry_missing

| IoU | Eligible | Left only (scenes) | Right only | Both | Left-only categories |
|---|---:|---:|---:|---:|---|
|0.50|2|0 (0)|0|0||
|0.75|19|0 (0)|0|0||
|0.85|50|0 (0)|0|0||
|0.90|69|0 (0)|0|0||
|0.95|90|0 (0)|0|0||

All same-identity cohorts, per-class AP, ten IoUs and actual native TP costs: [aggregate](evidence/audit.json). [Independent readback](evidence/readback.json). See [contract](CONTRACT.md) for high-precision category mapping, controls and limits.
