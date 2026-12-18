# V2: same-forward D endpoint recovery

This narrowly amends the [frozen formal scope](https://github.com/luqie0106/multimodal-object-detection/blob/4b9661832a3a7ab127f1ee8f36c18a6ec0616a2d/research/hybrid_qf/der_train1400/FORMAL_BUDGET.md) following explicit owner approval. The original export stops remain intact. These are implementation and dispatch receipts, not AP results.

- **Observed mismatch:** original A/H export both stopped on D of their first authorized image. Their 300-row current exports disagreed exactly with the respective archives (110/45 class-order mismatches; maximum score discrepancies 0.00027856/0.00011266). The sanctioned current D_A extractor also has zero exact six-field matches per image against the historical R20 bank on three archived B images, even when order is ignored. Independent CPU tests reproduced the A/H historical input tensors bit-for-bit. Pinned D checkpoint/hash, underlying source and effective FP32 input do not supply a demonstrated exact historical recovery. No tolerances, rank matches, or feature reattachment have been used.
- **D_A:** restore data access with the same pinned Final100/R20 EMA and the original true inference/source-link checks; emit this forward's exact current FP32 candidates and query identity. Existing B data and its disjoint B243/B457 assets are unchanged. The historical A candidate archive is verified separately and does not supply candidate rows or features.
- **Mature H:** same current FP32 R28 XFinal coordinates and query in slot XFinal ×4; same current FP32 IRX Train1400 Real in ECDet ×2. R remains exact archived RF native Final ×4, including row values and ordering. Exact archived S0 P2E2/P13E2 is independently replayed first (38.5/42.5). REF* replaces D and E in their original slots only and runs the untouched core; original XFinal and ECDet each keep their distinct original NMS70 ingress, all other 23 streams/gates/credit/witnesses remain fixed. V2 is evaluated against that joint D+E reference at S0; the old reference is reported separately. It is not a full RealHS or production result.
- **No fresh B forward:** bind #122's certified D to #124's successful R-only recovery, together with the completed whole B700 admission. Mature H only, no additional A-only evaluation; the two training arms and hyperparameters, all 100 open seats, diagnostics and controls are unchanged.
- **Original immutable stops** charge A 6.560175 GPU s, 39.747047 core-s, 46.080420 wall-s and H 6.954069 GPU s, 56.855755 core-s, 65.164289 wall-s. Recovery subtracts these from the original stage limits, and conservatively debits an additional 15 core-s / 30 wall-s per stage for operational prep and CPU diagnosis. GPU budgets still total at most 63 minutes across A/H/T. No V1 order/gate change, no H fitting, no Test1000, no production and no main mutation.

## Reproducible dispatch

The two export source variants in this directory are each the exact deployed bytes; the same dispatcher is used for both. It consumes only the original prior-stop receipt and charged CPU admission, then seals a finite independent user-systemd task on the existing queue and shared GPU lock.

| stage | Original FIFO slot | recovery | sealed source manifest SHA256 |
|---|---:|---|---|
| A700 | 135 | v2-train1400-a700-dref-20261219a | 81b91239114349a041dc8c8efb9213b990340aea491bdc5c2c09e1022f40907d |
| Mature H600 | 136 | v2-train1400-mature-h600-dref-20261219a | 0e5e8a52ed861f6b72ba5c0927b3df8d8038aa781560064bbc42011ee5466968 |
| Train + locked mature score | only when both real seals validate | v2-train1400-stage-t-dref-20261219a | in its independent run plan/terminal |

The T implementation and original preregistered controls live in this directory's parent; T's start is not inferred from the presence of deployed source. A source can be sealed only after actual forward completion with native row provenance.

## A E/R-only resource recovery (#137)

A recovery #135 sealed current D_A on all 700 images (208,820 legitimate rows, PT SHA256 `bec198c657ebc749e59cbeb5c8e90ac7fc2df32cd21e7a8c105caa8f587e4178`). E reached exactly its counted first32 runtime gate: remaining E projection 198.074 s plus unchanged 72 s R reserve exceeded the remaining 262.893 s by 7.181 s. No E predictions were persisted; the 32-frame gate only produced its timing receipt. #135 at this point was an engineering/resource stop, and consumed cumulative 215.782 GPU s, 256.372 CPU core-s, and 285.302 wall s. H remained independent and running.

The owner then explicitly authorized **+180 GPU seconds for A only**. The A phase hard limit therefore becomes 660 s. The owner subsequently confirmed that **A/H/T actual GPU lock use still has a cumulative 63-minute limit (3,780 s)**. T receives at most `min(2700, floor(3780 − actual A cumulative − actual H cumulative))`, without altering training dose or forecast stops. The previous additive 66-minute interpretation is superseded. A CPU, wall, RAM, reserved memory, disk and swap limits and the H phase hard limits are unchanged. #137 was actually appended behind running #136 without restarting H. The new A dispatcher in `er/dispatch.py` uses the **identical** `a/export.py` bytes, exact preexisting D artifact hashes and original output paths, and runs just E then R with the same admission and R identity checks. A's existing usage is debited; no first32 shortcut was used.

- #137: `v2-train1400-a700-dref-er-20261219a`
- Recovery executable-source seal SHA256: `36043230c9ea25916aca85f185d4193939454729a326689afeddc830a12bf354`
- Queue spec SHA256: `aceac2c98550495407566e7fc378134cfb0ff8e43747a18854ace00f227b88a1`

Only successful A/H terminal receipts enable T. None of this execution or budgeting establishes a scientific AP result.

## Mature RF gate: the unresolved historical numerical endpoint

#136 stopped on its first R frame after preserving true D and E banks (600 each, 179,883 / 179,997 legitimate rows, PT SHAs `7d9605b9…` / `c028975e…`). R had 300 current and 300 archived rows, but 183 class disagreements in row order, max candidate score difference 0.0072937 and max normalized coordinate difference 0.961337. Large ranked coordinate discrepancies do not estimate actual displacement between corresponding boxes. The failing exporter did not persist its new rows; no honest current/old unordered overlap statistic is possible with these receipts. This stop was not a resource failure or negative AP result. R new assets and combined manifest were never sealed, and T had not entered the queue.

A bounded [zero-GPU CPU witness](mature_rf_cpu_witness.json) matched all six historical saved inputs to the actual official validation loader at the exact model interface including normalized tensor, shape 1×3×768×1344, padding mask, no-padding flag and original size. Exact saved Windows RF native-FP16 post tensors were independently converted into the old candidate archive, 1,799/1,799 six-field rows equal both ordered and unordered on these six images. Original and current FP16 autocast and recorded precision flags agree. All 11 pinned files of the official RF-DETR 1.12.1 package match their historical normalized SHA256 and the failed run validated the same Final100 EMA state hash. This is not proof of old/new row equality: no exact numerical engine repair was identified and no new H GPU trial was made during that diagnosis. H has 218.494 s remaining on its unchanged 600 s GPU budget.

## Approved mature R-only recovery and final reference contract (#138)

A new specific owner authorization permits the unchanged Final100 RF-native-Final weights and native official FP16 forward to emit a distinct current-platform endpoint. It supersedes the requirement that mature RF's numerical rows equal the original Windows bank. **A700 R remains exactly historical**; the scoped authorization does not reinterpret an A failure. Only mature R is newly forwarded; the already-complete D/E banks are reused at their original immutable paths after all four bytes/SHA matches. Mature R now also records all-image human-auditable ordered and exact unordered overlap against the separately pinned old bank, but none of the old candidate rows or rank identities feed the current feature association.

- Actual FIFO #138: `v2-train1400-mature-h600-dref-r-20261219a`, after the running #137 (without preemption).
- Source seal `4335c584022b05222a7d1330e949ee478c870a32b820365d096e0eae8f3f32a0`, queue spec `caaceb7f42139ec2e31466e8e098edb4e025c341629b167590f693ee8c770d63`.
- No increase to H 600 GPU s, and actual combined A+H+T remains hard-capped at 3,780 s; approved A phase limit is separately 660 s. T does not change scheduling, dose or number of comparisons to fit remaining time.
- Final mature `REF*` uses only the three real same-forward slots D/XFinal ×4, E/ECDet ×2 and R/RF-native-Final ×4. D/R retain original member ingress (NMS .70, prefilter 0), E retains its own original member ingress (NMS .70, .001 prefilter). The other 22 sources, total weights, WBF75, C4/Best raw paths, R6/R7 witness and original fold RealCredit/Top100 selection stay fixed. Each old original S0 still must independently replay exactly and is not fed into the active V2 path. Report old→REF* actual AP separate from REF*→each V2 arm; this remains a mature crossed-endpoint S0 study, not full RealHS or online production.

## Accepted banks and stage T handoff

A700 #137 and mature H600 #138 finished with authentic exit 0. A's R bank matched the ordered historical candidate rows exactly on all 700 images; H uses the explicitly authorized current same-forward R, not an approximate matching of old rows. H's current R 177,915 rows and archived R 177,926 rows had zero identical six-field tuples within each same image over all 600 images. The first image measured 0/300 even ignoring order. The same-forward H-R itself passed every provenance check and ran 52.413 GPU lock seconds.

| item | authentic seal |
|---|---|
| A700 manifest | `c3726ac534ac283b2e57d3eef73b0819b0bafe92730d14a4ee12a2baa767f964` |
| H600 mature manifest | `06017b76523b0970516f6613a9ead8e58060cb1034e4cbf95a8564e8dfcd53b9` |
| H600 current R archive | `83a5abff9534ada4a7b992e196b88b1980be15a73868a250b0bf2d114350bf02` |
| #139 T plan | `e2b716b44fc4ff765a6e0bcc54d3a4a19d02f65e1c545abff0ba2e4142e6e714` |
| #139 T queue spec | `5164a5e543bee2230059fc84b9446791846af36c4fe61a7236d5b9cec12aea17` |

A accumulated 468.186 GPU s, 508.646 CPU core-s and 547.948 wall-s; H accumulated 433.919 GPU s, 509.862 CPU core-s and 557.481 wall-s. Both had zero swap. Combined actual 902.105 GPU s leaves 2,877.895 s under the aggregate 3,780 s; T therefore retains its unchanged 2,700 s phase cap without reducing updates. #139 was actually handed to the independent user-systemd cgroup (RAM 7 GiB, no swap, one CPU quota and 74m57s runtime safety cap) and began the CPU old-S0 proof. This records dispatch, not successful passage of T's per-step budget or formal scoring.

## T reader engineering recovery (#141; pinned previous replay reused)

#139 completed both old mature S0 identity gates (600/600 each) and generated the locked new same-endpoint dual references without inference or label fitting, then stopped before the first model update. Training's local R_A checkpoint SHA literal was only **54** hexadecimal characters, missing `2eefeb9bb5`. The 64-digit SHA in the approved manifests (R20 A-only RF) never changed. The actual A/R archive file SHA, shape, source flag, precision, split and size matched exactly. The correction is a full SHA check, not a bypass or model replacement.

The actual trainer reader was then run inside a CPU-only, single-thread low-priority cgroup with no GPU and no optimizer. It opened every native partition and official A700, B700 and label-free H600 stems, and packed real sample input (A 982 rows, B 999, H 1000 on both distinct mature references). Result: 0 updates, 0 GPU, 4.057 CPU seconds / 5.177 seconds service wall, peak 985.6 MiB and zero swap. This check did not score AP. The paired reproved old/endpoint references remain in their original paths and use the original plan/receipt SHA; neither is regenerated or reattached to a different detector.

- #139 genuine stop receipt: `6ae66db90f9a230896d059802bcbca3aa2f7c1b11a7eb4e1c509ef8aa22c91c3`.
- Exact old replay receipt reused across both pools: `a074de6cf661f7af010f9d96f2587db69cc79f81fb1bb58ad88e511d317b9e8e`.
- Actual queued #141 immediately after existing active #140: `v2-train1400-stage-t-dref-reader-20261219a`, plan `d4be673beb9676b5b5cfcebbdc12e5f673792370b15d3c6de34bc85c99c6ea3b`, spec `b4e7153fc7b0c9b2d7c8a68fec1ede86b588eb79c740caf2b1d5a3081f718f37`.
- Previous #139 2.031 locked GPU seconds, 334.393 CPU core-seconds, 336.316 service wall seconds and 7,247,804 bytes are counted. The new T allocator takes the lower prior-aware cap and uses **2,697 GPU seconds**, full unchanged training/validation doses only if they fit the real first-40-update admissions. A/B/H definitions, checkpoints, input representation, learning configuration and end-point criteria are unchanged.

### Formal first-40 updates

#141 passed the recorded [true first-40 resource and gradient admission](stage_t_first40.json) with 0.29827 seconds per robust effective update, 0.04974 seconds per true mature H evaluation image (no H labels in the throughput check), and 1489.61 seconds of extrapolated remaining GPU work within the remaining ceiling. All eight required paths had nonzero finite gradients. The subsequent real systemd check showed active training, a 7 GiB hard memory cap, 2.038 GiB peak counted RAM and zero swap. At that check the CUDA process used 340 MiB according to nvidia-smi; this is a snapshot, not maximum PyTorch reserved memory. The task continues in the same unlimited-by-SSH systemd service with both exact 2,100-update arms fixed; neither AP nor scientific outcome is available at admission.

## Final score-only continuation

#141 completed both fixed arms (2,100 + 2,100 official optimizer updates) and both H600 prediction pools before the original CPU-stage stop. The locked runner's H annotation SHA literal had **61** hex characters: `391` was missing. The approved, strictly hashed mature H exporter already pins the correct **64**-character SHA `0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d` for the same canonical 600-image, 4,028-object, 12-class file. No annotation file, truth rule, fitting phase, loss, prediction data or scoring formula changed. The corrected scoring source has the exact old executable bytes with just this literal repaired.

The [score-only continuation](score_only.py) authenticates the original plan, terminal, actual annotation, both terminal checkpoints, prediction files and exact prior S0 replay. It reads only those frozen created assets, writes the new outcome separately, and counts its CPU/wall/disk time in the original T budget. It does not use GPU, rerun inference, train, produce Test1000 output or modify main. The initial CPU service was rejected before data access because user systemd did not apply the requested CPU affinity (observed CPU 0.074s). Its trace was retained and charged; the continuation applied the project's explicit `taskset -c 6` form, held the existing CPU heavy-replay flock, validated identities and entered actual scoring. Unit: `mmd-v2-train1400-stage-t-score-only-affinity-20261219a.service`.

Formal locked timing, metrics, high-precision match counts and final scientific stop are in the [final result](formal/RESULT.md). The second CPU scoring attempt corrected only the ordinary outer-pool/inner-arm indexing typo once exposed. The accumulated receipt preserves both earlier engineering stops and no GPU rerun.
