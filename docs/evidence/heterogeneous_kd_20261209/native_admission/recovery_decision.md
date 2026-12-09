# KD native resume recovery decision

**State restore: complete. Original bitwise replay gate: not passed. Full-data production training: not admitted or authorized.**

The saved step-1 checkpoint from native-admission-07 was restored byte-exact for the student model, EMA, AdamW state, and Python/NumPy/Torch CPU/Torch CUDA RNG. Using the same two Train1400 views, cached LT/C4 targets, and logical step 2, all 80 model output tensors (1,686,529 elements) and every loss component replayed byte-exact. Replay losses also exactly match the uninterrupted logical step 2 recorded by attempt-07.

The first difference appears after backward. Post-clip gradient relative RMS is **0.0026564** with maximum finite absolute difference **1.9301e-5**. After AdamW, model parameters differ by max **1.3605e-5**, RMS **3.2468e-8**, relative RMS **1.7672e-8**; EMA differences are similar (max **1.3471e-5**, relative RMS **1.7500e-8**). Optimizer-state relative RMS is **6.0248e-7**, max finite difference **1.9301e-6**. The optimizer step counts match.

Numerical RMS uses only tensor positions finite in both replays; immutable nonfinite supports are counted separately. Model and EMA each contain the same 3,040 nonfinite support values in both replays with no category mismatch. This localizes the observed non-bitwise behavior to backward/update arithmetic after an exact state/RNG/input/forward/loss restore. Pinned DEIM code includes CUDA `grid_sample` paths, but this diagnostic does not identify one kernel as the unique source.

The original `native-admission-07` receipt remains `partial_resume_mismatch` with `admission_passed=false`; it is not rewritten as a pass. This result establishes the checkpoint state restoration boundary, not bitwise continuation, full-data trainer admission, export/scoring continuity, KD efficacy, or AP gain.

The check reused only the two-image Train1400 LT/C4 caches. Full Train1400 response-cache coverage remains unestablished (the scoped inventory found no complete cache; global absence is not proven). No full-data trainer, export, inference, scoring, archive handoff, H600/Test supervision, or formal training ran.

Actual cost: attempt-07 used **4.9895 GPU seconds**, 13.0452 seconds wall, and peaked at 2,939/3,248 MiB allocated/reserved. The recovery diagnostic used **3.1817 GPU seconds**, 19.7667 seconds wall, and peaked at **5,263,372 KiB (5.02 GiB) process RSS**. Shared GPU lock was released.

Evidence: [attempt-07 receipt](attempt-07-receipt.json), [attempt ledger](attempt_ledger.json), [recovery JSON](recovery_decision.json), [raw diagnostic receipt](traces/diagnostic-02-raw/attempt-08-diagnostic-02/diagnostic_receipt.json), and [step-1 exact restore report](step1_restore_exact_from_diagnostic02.json).
