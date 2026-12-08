# R31 Route2 independent CPU fusion study

Results and limits: `docs/MMD_R31_codex_research.md`. Raw scores, source identities, coverage, scene OOF, statistics, stdout/stderr and exit codes: `docs/evidence/r31_codex/`.

Primary research candidate: `candidate.json` (V12 + R6 Best .5 + R7 Final .5), H600 58.915378%, +0.364641pp vs V12. This does not authorize production or change V12. The 601 existing H600 files have been verified and the exact V12 baseline/migration completed. See `V12_SYNC.md`, the exact 601-file CSV/JSON manifest, `pull_v12.sh` and the standard-library `verify_v12.py`.

Use the existing Mac environment, from the repository root:

```bash
/Users/hualaiwu/.conda/envs/fusion/bin/python research/r31/run.py prepare
/Users/hualaiwu/.conda/envs/fusion/bin/python research/r31/run.py matrix
/Users/hualaiwu/.conda/envs/fusion/bin/python research/r31/run.py diagnose
/Users/hualaiwu/.conda/envs/fusion/bin/python research/r31/run.py oof
/Users/hualaiwu/.conda/envs/fusion/bin/python research/r31/run.py consensus
/Users/hualaiwu/.conda/envs/fusion/bin/python research/r31/run.py stats
/Users/hualaiwu/.conda/envs/fusion/bin/python research/r31/run.py budget
```

These commands reproduce the research on a fresh output directory with the original local assets. Every scored experiment ID is immutable: the runner rejects an existing ledger ID. Do not rerun completed experiments in place. Large banks and predictions stay under ignored `runs/research/mmd-r31-codex/`; the local trusted pickle is only a loading cache, not a portable input format.

The independent checkout uses read-only source aliases:

- `runs/val` → `/Users/hualaiwu/Documents/mmd/runs/val`
- `runs/research/route2-import` → the original manually imported Round6/7 directory
- `runs/research/r29-readonly` → `/Users/hualaiwu/Documents/mmd/runs/research/mmd-r29-astra`

The ordinary `.e02-split` manifest files are tracked in Git. The teammate reports/code are read through the pinned local `origin/route2-teammate` ref; no checkout or merge is required. On another checkout, provide the original asset paths/aliases before running. No source bank is reconstructed from score summaries.

The following migration commands have completed after the user transferred the existing V12 files (do not rerun existing experiment IDs):

```bash
python3 research/r31/verify_v12.py
/Users/hualaiwu/.conda/envs/fusion/bin/python research/r31/run.py migrate \
  > runs/research/mmd-r31-codex/logs/migrate.stdout.log \
  2> runs/research/mmd-r31-codex/logs/migrate.stderr.log
migration_code=$?
echo "$migration_code" > runs/research/mmd-r31-codex/logs/migrate.exit_code.txt
```

Migration first reconstructs and checks V12 exactly, then evaluates only Final1, Best/Final .5/.5 and R6Best/R7Final .5/.5, plus conditional paired scene statistics. It never runs detector inference. This path completed with exit 0 on the real V12 inputs. `migration_coverage.py` then measured novelty against the full old raw pool plus local shards, and separated cutoff/top100 losses without repeating fusion or AP scoring. Results, conditional statistics and logs are in `docs/evidence/r31_codex/migration_*.json` and `logs/migrate.*`.

The initial finite method/OOF protocol and the later exploratory consensus extension are recorded separately. Historical H600 checkpoint/model/recipe selection and shared train/holdout scenes are not removed by fusion-level OOF or bootstrap. No Test1000 inputs, remote GPU work, environment installs or formal competition packages are part of R31.
