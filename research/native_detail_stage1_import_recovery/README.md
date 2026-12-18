# Native detail stage 1: entry-point repair

Initial study had a completed H/L teacher bank but stopped in cumulative CPU
logging. Recovery #118 fixed logging and reused the bank. The new failure
occurred before any student update: after `quality` puts its EdgeCrafter
source on sys.path, the local training script is running as `__main__`,
but `detail.py` imports an unqualified `train`. That resolves to the
upstream EdgeCrafter CLI, where symbol A does not exist.

Rename the byte-identical local trainer to `nd_stage1_trainer.py` and
name it explicitly in the two detail imports and service launcher. The
upstream path/import and decoder source are untouched. CPU regression
reproduced the conflict with import order and used the real A700 loader
construction, then verified both full H/L cached teacher layouts and
data identities without a CUDA context, model update or teacher extraction.
Cached bank SHA256: `59c22a7572811293d8357ac74f094eb7c5f07b5093113e77b47c967222b54acb`.
Reuse historical same-mother C and the original frozen H/L settings and
unchanged B700/H600 export/scoring. No test data, production or scientific
result is claimed by this entry-point check.

Owner authorization Sentinel_65c7b60a75ec8191bb7d3a0b0a86d532;
existing systemd/FIFO actual position #126. Prior #118 receipt is immutable;
its top-level 100.214151 GPU seconds, 107.252099 CPU core-seconds and
108.412736 wall seconds already charge the original and first recovery.
The separately reported original synthetic check adds 2.613 CPU core-seconds
and 4.615 wall seconds; this CPU regression adds 3.510 core-seconds and
4.880 wall seconds. Effective carried: 100.214151 GPU seconds, 113.375099
CPU core-seconds, 117.907736 wall seconds. Remaining original budgets
1,999.785849 GPU seconds, 4,086.624901 CPU core-seconds, 3,482.092264 wall
seconds (service safety margin applies). No resource budget reset. This
branch archives code and small audit receipts only, not data, predictions,
teacher features or weights.
