# 1280-clock → XFinal×4: production result

Real FIFO entry #115 completed with exit 0. This was one standalone
label-free Test1000 pack based on the original 61.7% RealHS artifact,
not an online result or a new scientific evaluation. The baseline 1,000
S0 rows-per-image banks and final 1,000 TXT files matched exactly before
treatment. The only replacement is XFinal direct slot index 18, ×4,
using the fixed 1280-clock checkpoint and single full-image RGB view.
No TTA, training, submission, param sweep or ×2 arm.

Full WBF / RealCredit with TransferExpanded / NMS90 / Top100 / SAM33 /
Agree20 / HS were retained. 1,000 native image forwards produced
299,970 rows; treatment S0 changed 1,000 images.
SAM reused exactly matched 42,008 rows (42.02%),
recomputed 57,964 distinct prompt instances covering
57,971 output rows, and reported peak 3.654 GiB
reserved (native 0.713 GiB).

The ZIP contains 1,000 TXT, 100,000 rows, 12 classes and
max100 rows/image. CRC, full archive relayout check and TX→Mac independent
SHA verification passed. All 1,000 final images changed,
with 37,914 rows identical in every field.
ZIP SHA256: `affce7827dac889472b44c018b0c53dad180ee20bf85408bcce28f2c2c17e3ce`.

Formal service consumption: GPU lock 7.966 min
(native 166.338 s, SAM
311.612 s); wall 1046.847 s;
CPU 17.268 core-min; RAM peak 6.129
GiB; disk 24.148 MiB; cgroup swap limit 0. Plain CPU
development smoke is a separate earlier step and not included in the
formal service accounting. No weights, candidate banks, predictions,
competition ZIPs or dataset content are part of this repository receipt.
