# Actual Swin-B E10 double-restore: PASS, diagnostic only

Native FIFO #164, after corrected P2 and scopes #162/#163. Original #147 fit was complete at 7,000 updates; the actual formal resume and inference PTH remained independently SHA-verified and unchanged before/after. **No H600, Test1000, AP, production, or formal training.**

| Actual CUDA process | Verified start → diagnostic end | Update wall seconds | Fused MSDA F/B | Shutdown |
|---|---|---|---|---|
| First (invocation 53cc7faa440146c88939df52345f0870) | 7000 → 7002; offset 0 → 4 | 4.29754, 0.86792 | 96/96, CPU fallback 0 | exit 0, child cgroup drained and GPU 12 MiB / no compute apps before process 2 |
| Second (invocation 743c66c0c10247c5994f3015e9747c05) | fresh restore 7002 → 7003; offset 4 → 6 | 3.66169 | 48/48, CPU fallback 0 | exit 0, child cgroup drained and GPU 12 MiB / no compute apps |

Each restored 386 AdamW states, original six groups, Python/NumPy/Torch CPU/actual CUDA RNG, exact epoch-11 image/flip order, original freeze scope and saved group LRs (paired 1e−6, 2.5e−6, 1e−5). Each real update had finite FP32 loss, finite positive gradient and actual differing trainable weights in every group at the original 1024-area/full-native auxiliary path. First and second used independent CUDA processes against the same SM120 cubin. An exclusive scheduler reservation remained held for the bounded pair; the driver and first actual process released all physical CUDA resources between them. Real diagnostics did not change the original 7,000-update formal clock; the later authorized formal schedule must restart from original E10, not the temporary diagnostic checkpoint.

**Actual resources:** 41.7816 s cumulative GPU lease/wall, 27.8211 CPU s upper bound, peak 4,462,739,456 bytes CUDA reserved and 4,011,643,904 bytes allocated, host cgroup peak 4,594,302,976 bytes; swap 0. Temporary compact sidecar 765,328,372 bytes; remains isolated, not a formal learned model. Original #147 remains the comparison/model artifact.

Immutable evidence under TX runs/research/astra-codetr-swinb-b10-gpu-double-restore-20261218a-v4/:

| Artifact | SHA-256 |
|---|---|
| Scope/manifest | 2e047a211abb8678dc7a140533245be975d659e6d79c9d24f66c65ed1d765f2a |
| Exact native FIFO spec | 186ddf1a565758e88045e1d3330d9231d3244e531ca3f7dc6b7c4cd9e98fed5d |
| Terminal | 622ded8349cd43e5c5fec67863357ff385ab7df0897c68fd8fb2b2e5e162ad53 |
| First phase | cc3726e8f2d83d7fd4ceff81b4d70da22f87687d8e8fc831a973ffe2be3b41a4 |
| Empty-driver boundary | 91652b2d3b8a004f38770760ed6c1c4caee1dbbcc6720699409984e9df992c31 |
| Second phase | fee68bb74bceebf3bfeb50423aa1856ec24f6136e03a35efd09950ea87274b26 |
| Temporary restart | 97a33c75ac28dd9883d6609d4ee4a4e81f371f5c46c9766be86944429cd3ff89 |

Separate L E7 diagnostic follows under its own authority. This B report is proof of real recoverability, not a promotion decision or a claim of deterministic bitwise loss trajectories after restart.
