# Frozen Swin-L Co-DINO transfer: CPU preparation only

The prior full-unfreeze engineering run #134 did not pass: two GPU OOMs, then host pressure under full CPU activation spill. This is a different transfer regime, not a rerun of full finetune. The backbone remains the same official Swin-L at the same native resolution. Freezing cuts backward/optimizer exposure and preserves pretrained representation parameters; trainability is intentionally transferred to the neck and complete Co-DINO encoder/decoder/heads. There is no AP claim.

## Precision, memory, and input contract

- **Parameter storage:** official FP32 Swin-L parameter storage; BF16 autocast is a separate forward-compute choice, under no-grad. We do not keep a second GPU master/weight object or a frozen weight cache. [PyTorch 2.7.1 cast caching](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/autocast_mode.cpp#L110-L130) requires a trainable leaf in this case; cache is explicitly disabled in Swin. Bare `.bfloat16()` would change frozen parameters and introduces separate precision risk.
- **True model pathways:** exact Swin source and official checkpoint, four configured stage tensors feeding the original ChannelMapper/five levels, full encoder/decoder and complete losses. No unused stage outputs, retained side copies, feature cache or detached trainable branch. Real forward/assignment precision is checked rather than asserted from parameter dtype; some valid tensors are FP32, BF16 AMP is not an all-tensor cast.
- **Activation recompute:** the same six encoder layers are checkpointed on-device with torch 2.7.1 non-reentrant checkpointing. Native dropout and input execution order stay intact. Unlike the legacy FairScale replay that captures an enabled flag and enters legacy CUDA AMP with default dtype, this preserves forward CPU/CUDA autocast configuration and RNG at recompute. Decoder is unchanged; no CPU activation spill. [PyTorch implementation](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/utils/checkpoint.py).
- **Sensitivity:** existing FP32 local loss boundaries and original Hungarian assigner geometry, plus explicit autocast-off for the custom deform/RoI/NMS numeric cores and original focal analytic implementation. In deformable attention, the required FP32 level buffer is converted directly into its intended layout instead of retaining an earlier FP32 layout too. No extra full-model FP32 clone; official checkpoint staging tensors are discarded immediately after the existing strict load.
- **Input/optimizer:** the two-worker `spawn` loader, prefetch one sample per worker, is compared row-for-row with serial decode/resize/flip. Only current consumed sample (≤4 MiB image/box/label tensors) is pinned; one device microbatch; no GPU double buffer. All 356 non-Swin parameter tensors remain eligible for gradient and lazy AdamW state. FP32 AdamW, fused CUDA only in the proposed admission, no GradScaler. Gradients are cleared with `set_to_none=True`.

| Memory ledger item | Quantity | Evidence |
|---|---:|---|
| Frozen Swin parameters | 195,201,204 (780,804,816 B FP32) | Actual loaded parameter count |
| Swin buffers | 3,981,312 B | Actual loaded buffer storage |
| Trainable Co-DINO non-Swin parameters | 39,625,585 (158,502,340 B FP32) | Actual loaded parameter count |
| Trainable gradients | ≤158,502,340 B, + transient workspaces | Analytical FP32 gradient tensor bound, not GPU allocated total |
| Trainable AdamW moments | ≤317,004,680 B + per-param counters | Analytical if all slots populated; actual CPU fixture separately records lazily materialized slots |
| Removed Swin grads + two GPU FP32 moments | 2,342,414,448 B | Analytical compared to fully trainable GPU AdamW, **not** a measured peak-memory reduction |
| Four native Swin outputs (1×3×768×1365 input) | 47,333,376 B BF16, zero Swin saved autograd tensors | Real CPU native-size forward |
| Full graph live activations, workspaces, allocator reserved and RTX peak | Unknown | Proposed admission logs post-load/forward/backward/update allocations and reservation; a static sum does not establish fit |

The BF16 frozen-storage comparison rounds one parameter tensor at a time on CPU without replacing model tensors, testing or retaining a second model. It observed 195,198,235 changed parameter values out of 195,201,204, relative L2 rounding drift 0.001668 and maximum absolute change 0.07310. FP32→BF16 storage alone would save 390,402,408 B (372.32 MiB). The released design uses only official FP32 storage. This optional calculation is not a second GPU variant.

## Evidence boundary

[Actual CPU receipt](frozen-cpu.json) covers the native-size Swin pass and a reduced **CPU-only** real-parent, real-label fixture through the actual complete Co-DINO loss, backward and one optimizer update. The latter is not and cannot substitute for admission at original GPU resolution. The inherited focal CPU bridge parity and the ordinary MMDet CPU focal fallback are different paths; the real CUDA run, if approved, must see actual focal bridge forward/backward calls. No evaluation or production data was accessed.

[Fixed admission plan](PROTOCOL.md) · [CPU and historical budget](prep-budget.json) · [Inactive queue proposal](queue.hold.json). The GPU lock remainder is 504.499631 s; maximum RAM/swap 10/4 GiB with the common recovery policy. Actual trial swap request is the default ≤1 GiB, not 4 GiB. Startup reserves 3 GiB plus other sidecar promises; the live guard uses 5-second PSI/paging samples, 4-sample sustained-stop criteria, and the 2 GiB emergency floor. [Guard-only CPU regression](host-policy-regression.json) preserves the prior actual model-path receipt. **No real GPU run or enqueue here.**

The deployed identity manifest is ce1f2f18bb91c33b8004f9180bdd17f242562d9ea9f2ec17d1c4b3f5ebce4bd2 (SHA256 of [SHA256SUMS](SHA256SUMS)). It pins the reused v3 identity receipt, RPN and focal test evidence, operative RPN source, and [shared host admission identity](shared-policy.json) for the existing v4-frozen workspace; no weights are bundled. The original CPU model-path receipt remains byte-identical: c4870676fb09b154f0f1793e59aafd5251d1395130c91dbe251803e5cde9794c. Only the resource wrapper was revalidated.

## Approved dispatch, December 18

The owner separately approved the exact one-run admission. [Original FIFO registration](admission/queue-registration.json) proves entry #140 was appended after running V2 #139. The sealed preparation stayed unchanged and started no independent competing GPU work. This is only a dispatch receipt, not an admission result.

[True GPU terminal result](admission/RESULT.md): passed two-update engineering admission and stopped. The frozen recipe is not recommended for full training at the measured throughput. This authorized run took place after the HOLD preparation documented above.
