# R44 experimental production V34–V39

Both positive R44 mechanisms are authorized. Recipes are frozen before new Test fusion, using V30/V32 (current user-reported tied champions) and V28 (original research composition). TransferExpanded retains the old full32-feature RealCredit head; ExpandedContext fits one35-feature deployment head for each composition after scene-fold diagnostics. V28 reuses its original training arrays/OOF evidence. All fixed head parameters come from the original R44 protocol.

V34/V35 = V30 Transfer/Context, V36/V37 = V32 Transfer/Context, V38/V39 = V28 Transfer/Context. C4 and Best alone add raw alternatives to WBF pre200. Kind columns remain WBF0/C4=1/Best=2. Final is WBF-only. Native score uses the actual source budget divided by actual total; Best2 in V32 is never treated as Best4.

All detector candidates and 4000 W views are reused. No detector training, native inference, downloads, package installs, Test tuning, or automatic submission. V30/V32 and all V28–V33 paired archives must remain byte-identical. The new context heads are trained on noFull historical H600 proxies; Full production and historical parent changes remain an explicit transfer limitation. Adaptation AP does not gate or choose these frozen versions.

Run on Windows from the repository root in the existing fusion environment:

```powershell
./research/r44_production/launch.ps1 -Stage prepare -Attempt prepare-01
./research/r44_production/launch.ps1 -Stage adapt -Attempt adapt-01
./research/r44_production/launch.ps1 -Stage produce -Attempt produce-01
./research/r44_production/launch.ps1 -Stage receipt -Attempt receipt-01
```

Run each stage only after the preceding stage exits0. Existing attempts/output folders cannot be overwritten. Scheduled jobs return launch status and separate stdout/stderr/exit-code paths immediately; workload progress stays in the files. `produce` validates all 1000 TXT rows, extracts each paired source package to isolation, reconstructs from SHA-bound original native banks and compares all TXT bytes. Context packages include only their new small head; old models/data/candidates remain external.

Mac delivery: `python3 research/r44_production/pull_delivery.py`. Output is `runs/delivery/r44-v34-v39/`, with per-version `results.zip`, `project_version.zip`, manifests and final validations. Mac verifies every archive and package member SHA, image set, rows and feature-head payload contract before issuing its signed receipt. Submission is manual.
