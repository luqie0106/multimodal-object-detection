# IRX Final50 EMA | frozen competition comparison

Production only, separate from the negative H600 IR-content verdict. In both arms replace only ECDetFull ×2 in original P13-swap3 (total weight 46.5). Use the same existing Train1400 IRX Final50 EMA (35,000 updates). Real uses RGB plus aligned IR; zero uses pixel-black IR via the same normalization as H600. Both reuse the fixed downstream SAM33 + Agree20; each also yields the original frozen HS variant. No shuffled arm, retraining, retuning, SW1, MG, or submissions. This is a slot substitution against a Train2000 ECDetFull production parent, not a controlled estimate of an IR training effect.

First launch stopped at a transform assertion before any detector forward. The physical Resize was unchanged (YAML tuple vs JSON array); the recovery normalized the representation and verified a real CPU sample and strict EMA load before execution under the existing queue. S3 H600 finished before this production began. Successful GPU stages consumed 554.0 s of elapsed stage time, including setup. One forward per image per arm, shared exact SAM prompts and only necessary new extraction (see geometry receipt). Paths and gate/stage details in complete.json.

All four ZIPs were independently hashed on TX; original HS assets were untouched. Each package has 1,000 CRC-verified TXT files. The ZIPs remain on TX under `~/projects/mmd/runs/production/irx-fixed-20261214b/delivery/<recipe>/results.zip`. Leaderboard scores are not yet established.

| Recipe | SHA256 |
| --- | --- |
| P13-swap3-IRX-real-SAM33-Agree20 | `21de318e8110e54bc97b775b12bf2357827a253fd5ca2f43e33496eccbc4fb8b` |
| P13-swap3-IRX-real-SAM33-Agree20-HS | `4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a` |
| P13-swap3-IRX-zero-SAM33-Agree20 | `9a6f0857d85950ddad71ab601a00755b57445548442e0a0ea0cf428bc55bc13d` |
| P13-swap3-IRX-zero-SAM33-Agree20-HS | `1bc62cf975eb2b7e648e7df4dee7fedf3c99d6f778e1ec603b00421e9400c733` |
