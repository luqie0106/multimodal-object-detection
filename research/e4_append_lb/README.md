# One E4 Append package from the actual 61.8 LB baseline

Owner: Sentinel_0654fa54f3fc8191b008b43e5aa25b04, one fixed package,
manual submission only. On today's absolute 22:00 Beijing cutoff. Hard
GPU 180 s detector + 540 s SAM (720 cumulative), 1,080 CPU core-s,
1,560 active wall s, host 8 GiB, +0.55 GiB disk, no swap. CUDA reserved
4.6 GiB is telemetry/warning, not an implementation-added OOM.

- H600 evidence ed7873af13adfc8a31664d8ccaa84afa27b23e5e55e12eeb7c9b518c5049269d:
  original exact ORD Append P2E2 +.181005 pp; P13E2 +.160011 pp. No
  Singleton/Set, witness matching, online tuning, added WBF vote or
  additional detector arm. The sole verified matching ORD bank is a 600
  H600 archive. No available authenticated ORD E2 Test1000 bank was found.
- Only ORDINARY E2 fixed 1400-update EMA checkpoint
  741d7931d8e9ae0641afb5d508e1e6788c3e90d437797162886bb4564501e9fe.
  One true originals Test1000 BF16 + FP32 post-process, 1024 input,
  raw300 (not standalone Top100), then E4’s original .001/NMS70 ingress.
  Hash-compatible exact cache may substitute only if that identical
  Test1000/weights/config/row contract is already present.
- Start from the sealed LB S0 after the complete old WBF/credit/NMS90/
  Top100 path (S0 53a76734…, LB ZIP 93e61055…, intact 28 routes/50.5).
  Old R16 implementation must byte-reproduce all 1,000 original LB TXT
  before this one variant. E4's actual prepare() provides exact
  .03 score, same-class .98 duplicate exclusion, original cutoff and
  stable Top100. No detector model is added to WBF. New raw300/NMS70
  rows compete only at this fixed post-credit seat boundary.
- Carry the original native SAM33/Agree20/HS and 1000 TXT/shape/CRC/SHA
  checks. Import original *successful* R16 geometry.py and redirect
  the output pointers and new S0 reader only. Exact same image+prompt+
  model/settings donor only; zero misses means zero SAM CUDA; otherwise
  only missing prompt keys. Retain one new package separately from
  the original. Do not automatically submit or reuse a changed prompt.
- Cold prep parsed the two actual Python entrypoints and CLI, verified
  source/asset paths, identical historical geometry contract and metadata.
  This does not attest Test1000 detector/SAM results. Same ORD checkpoint
  actual H600 export 41.21 s/600; old exact LB R16 SAM decode 219.36 s
  with 18,281 missing prompt keys. Both justify bounded attempts,
  not a guarantee, cache or timing assumption.

## Operator handoff (original queue and host protections)

The detached service owner is the only writer. It pins the independently
reviewed code, actual GPU idle/physical lease, scope and dependencies,
deadline (CLOCK_MONOTONIC plus actual UTC/boottime watch), prior receipts,
and totals. No new scheduler or GPU service outside the existing queue.

Use output parent runs/production/e4-append-lb-realhs-20261219a on TX.
The sole published permit is authorized.json, absolute path. Use a private
source subdir. See approved() for exact signed fields; BOTH phase children
use the same authorization hash. Include hard_unix=1797688800. Keep
no Test1000 labels, no fitting, no automatic submission.

1. CPU/CUDA off, SAM environment: append_s0.py anchor PERMIT SHA.
2. One GPU child, original ECDet environment .r45-envs/ltdetr/bin/python:
   ord_export.py PERMIT SHA. Bind actual original MMD_GPU_LOCK_FD, parent
   PID in MMD_E4_APPEND_PARENT_PID, E4 detector monotonic deadline ≤180 s
   and before 22:00. Parent monitors true cgroup/driver release and time.
3. CPU/CUDA off: append_s0.py append PERMIT SHA (original prodenv or
   compatible proven SAM Python). Then append_s0.py plan PERMIT SHA
   (original SAM env). Parse unique keys after full exact pair scan.
4. append_s0.py sam PERMIT SHA in original SAM env. CUDA='' if zero
   misses, otherwise original lock and K_SAM_DEADLINE ≤540 s and before 22:00,
   under original cgroup/budget/watch. Preserve the input bank and stop
   without producing an incomplete ZIP if beyond cap.
5. CPU/CUDA off, original SAM env: append_s0.py emit PERMIT SHA.
   Read append-e4-receipt.json, package.json, and ZIP for exact identity.
   Return one locally readable ZIP to owner, never auto-submit.

CPU resource accounting includes GPU-child host CPU. Previous task failures
or fresh signatures cannot reset this candidate's 720/1080/1560 limits.
If an essential provenance, lease or output invariant fails, hard stop;
do not try a different end point/parameter/historical recipe.

## #213 pre-forward engineering stop / narrowly prepared correction

The original strict identity predicate compared each official relative path to
its basename. All 1,000 official visible paths originally contain the
`visible/` prefix. The signed manifests agree exactly on 1,000 unique stems
and positive integer dimensions; the official visible set is 845 PNG and
155 JPEG, with several stem shapes. The historic LB final 1,000-TXT anchor
already reproduced under #213. No ORD model forward, new raw bank, SAM, or ZIP
was produced. Conservatively account for 1.551163 s GPU-lock, 10.141573 CPU s,
and 20.281578 wall s already consumed; reuse the signed byte-identical anchor
if a separately authorized recovery is registered, never rerun it.

The correction validates unchanged full canonical POSIX paths, exact stem-set
and dimensions, and every manifest byte count and SHA format. The official
hashed manifest is still authoritative; there are no filename guesses or
substitutes. Original per-image observed size and byte SHA comparisons remain
unchanged. The actual native dataset inherits the torchvision COCO loader,
which joins dataset root and the supplied relative filename and opens RGB;
the original 1024 evaluation configuration and `orig_size=[w,h]` are unchanged.

On Mac CPU the corrected function consumed both actual SHA-pinned metadata
files (no Test image pixels) and returned all 1,000 exact ordered official
identities. Nine negative copies were rejected: basename-only, other modality,
absolute path, traversal, doubled separator, duplicate, missing certificate,
malformed SHA, and noninteger dimension. This is a metadata regression, not an
end-to-end production result. It does not authorize retry or modify the
historical result or run directory.
