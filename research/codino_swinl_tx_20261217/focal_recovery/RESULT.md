# Co-DINO Swin-L #134: engineering admission did not pass

The one authorized recovery ran on RTX 5050 using FIFO row **#134** and `mmd-astra-codino-focal-recovery-20261218a.service` (invocation `30232a7e6c864b4f87d228830183ab63`). No model scale, input contract, official weight, or dataset was changed. A constructor warning about the absence of a standalone Swin checkpoint precedes `fit.init`'s explicit strict loading of the complete official Co-DINO model; it does not mean the probe switched to a scratch backbone.

- **Focal compatibility:** the original `Unvalidated MMCV op in actual graph: sigmoid_focal_loss_forward` did not recur on the real CUDA entry; the actual runtime reached the subsequent resource limits. Independent CPU parity is recorded separately. There is no complete CUDA update/call-count receipt, so this is not proof of end-to-end CUDA numerical equivalence.
- **GPU fused Adam and CPU Adam:** both exhausted CUDA memory at a 66 MiB allocation. Recorded peak reserved was 7,946,108,928 and 7,967,080,448 bytes, respectively. Moving optimizer state off GPU alone did not remove the peak.
- **CPU Adam with saved activations on CPU:** the existing host memory guard stopped the unit under sustained pressure (available 131,440,640 bytes, free swap 1,932,500,992 bytes, memory PSI full avg10 31.43%). This was a controlled resource stop, not a successful probe or a recorded kernel OOM. No completed-update history, proof checkpoint, formal training, scoring, or production output was emitted.

Authoritative `ENGINEERING_FAILURE / SUSTAINED_HOST_MEMORY_PRESSURE`, experiment exit **1**. The FIFO dispatcher exited 0 after recording failure and safely draining the unit; it is not the experiment's exit code. The pre-release sample verified 12 MiB GPU use, no CUDA process, and clearance for independent work. No H600, Test1000, or production access. No further retry or cap uplift.

## Accounting

| Readout | This recovery | Cumulative where known |
|---|---:|---:|
| GPU lock | 64.419273 s | 95.500369 / 600 s |
| Service CPU | 42.661 s | 234.206887 s accounted including prior tests/runs, excluding the unmetered outer dispatcher |
| Service wall clock | 62.524 s | — |
| FIFO-stage wall clock | 64.466792 s | — |
| systemd rounded peaks | 8 G memory; 8 G swap | — |

The active limits remained MemoryHigh 8 GiB, MemoryMax 9.048 GiB, SwapMax 8 GiB, with the existing 2 GiB host reserve; there were no dynamic changes. This validates neither full fine-tuning on TX nor a scientific result. Do not rerun this recipe under the same envelope just because the operator now imports; the proven resource bottleneck must change first, with real GPU backward evidence required before considering training.

[Machine receipt](run-complete.json) SHA256 `dc29fcbe6726fff5857a176a550a92626fa59c8c7aa5c21bd38357492bfda7fb` · [FIFO receipt](run-admission.result.json) · [cgroup limits](run-worker-cgroup.json).
