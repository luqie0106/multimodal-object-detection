# Mapillary: native proposal audit

Full fixed first 96 independent scenes, 825 GT. These are held-out training-fold native detections, not mature-pool improvements. No new training, GPU, production workloads or Test1000.

**Decision: seal the current Mapillary readout; do not spend GPU or run production.** Against the identical COCO architecture, it contributed no unique .50 strict recovery among 38 geometry holes. An animal at .75, a sign at .85/.90 and a car at .95 are real strict-position evidence, but the scene counts are sparse and street-light native class AP was zero. Removing the exclusive light/trash vocabulary cost only one native TP at .50 and did not change any native TP totals at .65 or above.

| Arm | Native mAP50–95 (12 classes) | Before Top100 | After Top100 |
|---|---:|---:|---:|
|M|6.15028%|468|468|
|MS|0.11108%|468|468|
|MR|6.06777%|443|443|
|C|9.30993%|421|421|
|CS|0.02013%|421|421|
|CR|9.30993%|421|421|

## M-C: strict_old_geometry_missing

| IoU | Eligible | Left only (scenes) | Right only | Both | Left-only categories |
|---|---:|---:|---:|---:|---|
|0.50|38|0 (0)|0|1||
|0.75|200|1 (1)|2|1|animal: 1|
|0.85|422|1 (1)|7|0|sign: 1|
|0.90|558|1 (1)|4|0|sign: 1|
|0.95|706|1 (1)|0|1|car: 1|

## M-C: strict_old_and_C_anyclass_geometry_missing

| IoU | Eligible | Left only (scenes) | Right only | Both | Left-only categories |
|---|---:|---:|---:|---:|---|
|0.50|37|0 (0)|0|0||
|0.75|197|1 (1)|0|0|animal: 1|
|0.85|415|1 (1)|0|0|sign: 1|
|0.90|554|1 (1)|0|0|sign: 1|
|0.95|705|1 (1)|0|0|car: 1|

## M-MS: strict_old_geometry_missing

| IoU | Eligible | Left only (scenes) | Right only | Both | Left-only categories |
|---|---:|---:|---:|---:|---|
|0.50|38|1 (1)|0|0|person: 1|
|0.75|200|2 (2)|0|0|person: 1, animal: 1|
|0.85|422|1 (1)|0|0|sign: 1|
|0.90|558|1 (1)|0|0|sign: 1|
|0.95|706|2 (2)|0|0|person: 1, car: 1|

## MR-CR: strict_old_geometry_missing

| IoU | Eligible | Left only (scenes) | Right only | Both | Left-only categories |
|---|---:|---:|---:|---:|---|
|0.50|38|0 (0)|0|1||
|0.75|200|1 (1)|2|1|animal: 1|
|0.85|422|1 (1)|7|0|sign: 1|
|0.90|558|1 (1)|4|0|sign: 1|
|0.95|706|1 (1)|0|1|car: 1|

All same-identity cohorts, per-class AP, ten IoUs and actual native TP costs: [aggregate](evidence/audit.json). [Independent readback](evidence/readback.json). See [contract](CONTRACT.md) for high-precision category mapping, controls and limits.
