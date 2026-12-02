# R30 isolated research

Decision report: [`docs/MMD_R30_astra_research.md`](../../docs/MMD_R30_astra_research.md).

Final decision is in appendix A: competition-first dual-track admission; original P1/P2 paired studies are optional. R30 is closed pending R28 final results and captain route selection. Prior raw evidence and source snapshots retain their original delivery identities; the appendix and decision index are subsequent documentation revisions.

- `protocol.json`, `analyze.py`: bounded annotation, split, crop-supervision and original RGB quality diagnostics, Mac CPU only.
- `split_protocol.json`, `design_split.py`: one metadata-constrained scene split after the default GroupKFold proposal failed representativeness.
- `sources.json`, `fetch_sources.py`: bounded primary-paper/official-source snapshots, no weights or datasets.
- `probe_rtv4.py`: exact official gradient-name helper with scalar stubs; no deep model execution.
- `next_stage_plan.json`: proposed training decisions and endpoints, not an execution authorization.
- `audit_evidence.py`: original archive-label byte identity, saved-result hashes and split isolation checks.

All raw outputs, ID lists, snapshots, image digests, logs and failures are under the Git-ignored `runs/research/mmd-r30-astra/`. Scripts refuse to replace experiment directories. Existing experiments should be reused; these commands document the executed entry points, not a request to rerun:

```sh
/Users/hualaiwu/.conda/envs/fusion/bin/python research/r30/analyze.py E01
/Users/hualaiwu/.conda/envs/fusion/bin/python research/r30/analyze.py E02
/Users/hualaiwu/.conda/envs/fusion/bin/python research/r30/analyze.py E03
/Users/hualaiwu/.conda/envs/fusion/bin/python research/r30/analyze.py E04
/Users/hualaiwu/.conda/envs/fusion/bin/python research/r30/design_split.py
/Users/hualaiwu/.conda/envs/fusion/bin/python research/r30/probe_rtv4.py
/Users/hualaiwu/.conda/envs/fusion/bin/python research/r30/audit_evidence.py
```

Actual execution redirected each entry point to separate stdout/stderr files. E04's initial archive-layout failure and original source are retained. Full Train2000 was already present locally; no dataset transfer or Windows workload was required.
