# W: scoped native release

One RTX 5050 package authorized by the 17:17 owner decision, conditional on
the current B task and its exact manual barrier truly releasing and a
complete safe window before 22:00 Beijing. Owner's clarification: do not
require B E20, H600, or a positive B assessment. Use the original pinned
native release comparator for both receipts and verify the hold points to
this B execution, including true safe failed-execution receipts. Only sole
operator may deploy/select. No generic resume, retry, earlier GOP change,
replacement of an old task, or scheduling implied by this file.

- ID and staged folder: `astra-dense1400-wide-960x1728-7569-20261219a`.
  Stage metadata never includes another task or a production path.
- After verified B and #206, idle driver/lock and true protected CPU6
  window, deploy the six source files listed by `native.FILES`. Run
  `native.py cpu-qualify` using the existing TX env, CUDA hidden, original
  sidecar guard reservation, CPU affinity 6, no swap, memory at most 2.5 GiB,
  real service `mmd-astra-dense1400-wide-960x1728-7569-20261219a-qualify.service`
  with 45 seconds RuntimeMaxSec and original low priority. This stage loads
  the actual pinned Dense1400 E50 EMA, one official Train1400 image through
  the real forward at 960×1728, and proves exact native original W/H decode.
  It never reads H600 GT; detached export's images-only manifest is checked.
  If unavailable/timeout/OOM/guard denies: no READY and no GPU attempt.
- `native.py plan <source commit>` binds the actual CPU receipt
  `whole-image-cpu-preflight.json` and exact native B release into
  `ready.json`; `native.py bind-spec <ready SHA256>` then seals the one exact
  `fifo-spec.json` without changing the queue. Independent Astra signs
  `independent-review.json` binding source commit, ready, spec, and
  `whole_image_cpu_preflight_sha256`. Do not sign cold fixtures as a real
  image qualification. Sole only can conditionally enroll/release W + hold.
- GPU lease 3,900 s cumulative including actual reservation, qualification
  at start (native waits/first32), both physical leaf services, failures and
  verified release; absolute stop 22:00 UTC+08, with ≥28 s to drain and ≥65
  minutes available at first lease start. Distinct fit/export Linux
  systemd services under the inherited original GPU authority/cgroup
  (9 GiB host, 0 swap; 6.8 GiB CUDA reserved; 2 GiB new disk). No queue
  worker changes, no CPU tail, no scoring in the GPU lease. The first 32
  measured actual update times plus conservative p90 ratio must fit the
  remainder, independent checkpoint time and H600 export; no extra GPU
  prefix, no reduced training dose or second run. Actual boundary/asset
  safety takes precedence over filling the window.
- `gpu-terminal.json` separates COMPLETE, voluntarily preserved boundary,
  and sealed 7,569-step fit with unavailable export. An engineering
  exit may still report a prior independently verified checkpoint, without
  calling it completed. Device and service release is explicitly recorded.
  No H600 AP or Test1000. Any detached CPU scoring approval/resource
  reservation is separate and must not delay or restart this task.

Mac dispatcher cold fixture verified single exact task/after relationship,
hard window edges, clean B-failure admissibility through the legacy comparator
boundary, hold/label mismatch rejection, and fail-closed undeployed READY.
Original real CPU encoder and rolling receipts are in README. There is no
true TX CPU qualification, GPU task, or production outcome in this archive.

## #207 engineering correction (no automatic retry)

The actual native fit subprocess exited before its first update because
`importlib.util` had not been explicitly loaded by its clean Python process.
The earlier full-image CPU check took a different path. Both real children
now share the explicitly imported, byte-pinned existing host guard loader.
In the original TX interpreter, independently run `fit.py
--cpu-import-check` and `export.py --cpu-import-check` with CUDA hidden,
PYTHONNOUSERSITE=1, without a native queue token or any model/image inputs.
These exercise the actual CLI and same loader plus real first-stage
dependency interfaces; they do not start training, export or GPU. A successful
isolated Mac `python -S` guard-load probe is not a TX receipt. Preserve #207
and its 11.809 leased seconds; this change creates neither a native recovery
release nor an authorization to retry.
