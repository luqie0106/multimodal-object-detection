# HSE original IRX1400 Real: one-shot runner; BLOCKED, not deployed

Authorized by owner on Dec 16 (one local candidate, no submission). This commit adds a static CPU runner only. No Test1000 prediction content was opened; archived provenance and file metadata confirm that the immutable inputs exist. The RF/IRX FIFO is untouched.

Source SHA-256: `0c56ea78c7fefe81a460032c4e3a53b0eb99678f735dedf75bc5e6e42e9795eb`.

## Eligibility facts and blocker

- [Participant course project](https://aistudio.baidu.com/projectdetail/10900305): "最近提交" shows 0.614, leaderboard headers are best-score/best-submission-time, total submissions shown 127. No daily or total cap was visible. The organizer course PDF SHA is `d55bef9b7906fdd002cdfcd3dcfe71cceb7388f83f22d9fea1e30538d4cc84f2`, p. 1 and pp. 7–8. It stipulates the official input, offline automated inference, valid six-column output, 100 boxes max and 12/27 23:59 deadline. The UI is authoritative for the exact filename `results.zip`. It does not explicitly adjudicate multiple genuine hypotheses for one object.
- [AI Studio official education student manual, section 比赛](https://ai.baidu.com/ai-doc/AISTUDIO/Mk3bbl5xb) explicitly documents historical best-score ranking and excludes failed results from the count. A past 61.7 score can remain the best while latest is lower; the rank can still move as other scores change.
- [AI Studio teacher manual](https://ai.baidu.com/ai-doc/AISTUDIO/Qk3e3izbc)'s 1–10 / unlimited switch is documented under homework, not as an event-specific competition quota. 127 cumulative attempts alone proves neither an unlimited quota nor availability for the next submission. The similar AIC national track rules and two-per-day semifinal limit are not this AI Studio cross-campus course event and are not applicable.
- **Do not schedule** until the applicable quota and eligibility are verified, or the owner explicitly changes the specific condition. No login step was performed and no submission or quota-consuming probe was used. A separate consent would be needed before contacting an organizer or reopening an account session against a later direction.

## Immutable inputs and execution contract

`produce.py` is pinned to original Train1400 IRX Real SAM33+Agree20 ZIP `21de318e…`, its preserved 61.7% HS ZIP `4c40c712…`, source candidate bank `b78ef0b7…`, exact original SAM and Agree20 cache digest `a82f46e5…`, and the offline historical same-class ECDet Full50 filtered backup `e5dd5f77…` (checkpoint `1fbfbf7f…`). Its source is the unchanged original HG1 `cda16af1a8ad5303604d8e600bb62c87a5d12373`. It will replay HS, verify all original 1,000 TXT bytes with 5,426 hedges and 5,406 displaced primaries, destroy temporary replay artifacts, then call the original HSE emitter once and validate legal rows, IDs, stable Top100, bit-identical surviving primary TXT rows, CRC and ZIP SHA. No scene or test tuning, no repeated inference, no alternative arm, no pair-IRX composition. The research STOP stands.

- Planned TX run root: `~/projects/mmd/runs/production/hse-original-anchor-20261216a/`, `source/produce.py`; working directory `~/projects/mmd`. Original runtime: `runs/ops/r45-production-20261207/prodenv/bin/python -Bu <run>/source/produce.py`.
- Existing FIFO only, after the IRX paired production item is terminal and releases resources, and before any pending long RF Full. No preemption and no modification of RF admission logic; HSE does not decide RF eligibility.
- Dedicated planned unit `mmd-hse-original-anchor-20261216a.service`, bind one logical CPU of a quiet physical core, `CPUQuota=100%`, `MemoryMax=2G`, `MemorySwapMax=0`, `RuntimeMaxSec=240`, `Nice=19`, `IOSchedulingClass=idle`, single numeric threads, `CUDA_VISIBLE_DEVICES=`, `HF_HUB_OFFLINE=1`, `PYTHONDONTWRITEBYTECODE=1`, no GPU lock wanted. Runner enforces per-run limits and writes compatible `complete.json` only after checks; the cgroup / supervisor supplies the actual timeout, exit code and persistent logs. Failure may retain diagnostic output but no archive is deliverable without the complete receipt.
- Admission manifest `source/eligibility.json` is intentionally absent. The eventual supervisor pins its SHA in `MMD_HSE_RULES_SHA256`. It must document the exact project id 10900305, course PDF fingerprint, authoritative approval/eligibility, quota evidence, and historical best ranking. No placeholder or inferred waiver.
- Output location if successful: `delivery/P13-swap3-IRX-real-SAM33-Agree20-HSE/results.zip` on TX. No automated submission or prior package overwrite.

Static Python compilation passed. TX inspected via file metadata only demonstrated the immutable source artifacts exist. No eligibility certificate, package, real replay, service, queue append, output hashes or result is claimed.
