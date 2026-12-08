# Claude handoff preservation — 2026-12-08

Source: local branch `research/cross-modal-alignment-20261208`, originally 55 staged files at `0e16be8`; no GitHub pull was used. The three other registered worktrees were clean. Untracked `research/rpsb_final60_production/` belongs to existing production work and is excluded from this preservation commit.

The synthesis, five evidence sections, diagnostic source and numerical JSON/CSV receipts exist locally. SHA256SUMS checks pass, with p0c/p1_ir script paths mapped to `research/align_study/`. Small original logs excluded by the global log ignore rule are explicitly included. The original p0b CSV bytes (CRLF) are retained.

P0-B contact sheet JPGs contain competition image content and remain untracked/ignored. Their hashes in the original SHA256SUMS are retained as provenance; a clone without private JPGs cannot verify those entries. No images, checkpoints, prediction archives, environments or credentials are included. A focused secret-pattern scan of the handoff files found no matches.

All four original tx temporary directories were copied, without modifying originals, to:

`/home/luqie/projects/mmd/runs/research/align-handoff-20261208/claude-tmp-originals.tar.gz`

SHA256: `477830be80956f0ec7289ad6da9ffda2d6ca9451bd22fc08ff7b21b17e0dec0b` (12 MiB). This private backup includes original logs, intermediate receipts and contact sheets; it is intentionally kept outside Git. Numerical experiments were not rerun during preservation.

Live tx admission: RTX 5050 Laptop, 12 MiB GPU memory in use, MemAvailable 12416 MiB, swap used 922 MiB, memory PSI avg10/60/300 all zero. No running MMD workload was listed. Final60 production persisted exit 0; v2 status is completed/pipeline_complete, service ExecMainStatus=0. Existing failed pool/bootstrap service attempts were left untouched. The tx-monitor five-minute timer remains enabled.
