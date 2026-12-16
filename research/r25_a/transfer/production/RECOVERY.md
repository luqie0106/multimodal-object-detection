# B1-T fixed Real+HS production: recovered and independently checked
The authorized three frozen A700 candidate banks (F/R/D) and F_A parent queries
completed on TX. The GPU wrapper exited 0; the systemd job exited 1 in receipt
construction, after writing and checking its one ZIP. The name `f` for the F
receipt was shadowed by the later `ZipFile` context; no complete.json was written.
The original exit status is preserved. No forward, fit, pack or job was rerun.

Independent checks on TX validated all 1,000 matching file names, ZIP CRC,
100,000 fixed seats, exact class/geometry multisets, and every ordered output
row against its saved score lineage and the original 61.7 baseline. Scores
changed on 80,342 rows (74,916 primary and 5,426 HS). Three native banks and the
full parent query cache matched the producer hashes. The package was copied to
Mac and its SHA256 matched TX. No package, weights or candidates are in Git.

TX: `~/projects/mmd/runs/production/r25-a-b1t-realhs-20261215/delivery/results.zip`.
Service: 694.207 elapsed seconds, 681.749 CPU seconds; GPU lock 658.560 seconds;
RAM peak 5,377,142,784 bytes, no swap peak. Peak reserved VRAM 679,477,248 bytes
(maximum across F/R/D receipts). The earlier blocked admission separately used
1.25 CPU seconds and no GPU. This is competition verification only, with no
online score or automated submission. B1-T's scientific verdict is unchanged.

See `final/verification.json`, `final/attempt.exit`, and `final/gpu.exit`.
