# Swin-B #147: actual E10 checkpoint restored on CPU

**PASS, read-only CPU restore.** The formal E10 checkpoint at exactly 7,000 optimizer updates is usable for reconstructing the actual model and optimizer on CPU. This is not approval for continuation, not a real GPU restart, not an additional optimizer update, and not a new evaluation.

- [Measured receipt](REAL_B10_CPU_RESTORE_RECEIPT.json): actual original detached systemd run `astra-swinb-e10-cpu-restore-f43e105-r1.service`, exit 0. Main run 10.36 s wall, 7.45 CPU core-seconds, 2,601,964 KiB peak RSS (2.48 GiB), zero swap. Restricted to one CPU, nice 19, idle I/O, 4 GiB memory, GPU hidden; after the dual-pool scorer finished. Original assets, service, FIFO and GPU training unchanged.
- Sealed originals under the TX project `runs/research/astra-codetr-swinb-last-stage-10e-dual-20261218a/fit/`:

| File | Bytes | Independently recomputed SHA256 |
| --- | ---: | --- |
| `final-native.pth` | 504,441,400 | `8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc` |
| `final-resume.pth` | 765,323,445 | `e9d4e5d0e67c7fa5710a42e438696abe5dbf9229d83270cfc5f4c6ddeafb89d5` |

- Loaded the actual pinned full model identity and restored the compact checkpoint, combining official frozen tensors, actual trainable state and buffers. All **713** reconstructed tensors matched the sealed standalone inference PTH byte for byte. The actual optimizer accepted all **6** AdamW groups; all **386** step/moment states matched byte for byte and all ages equal **7,000**. Group LRs are paired at **1e-6, 2.5e-6, 1e-5**.
- Verified unchanged original epoch-11 ordering and flip hash, next microbatch 0, accumulated microbatches 2, per-epoch 1,400 source images and scheduler cursor 7,000. Restored Torch CPU, Python and NumPy state into real isolated generator objects, not into the active serving process. CUDA UInt8[16] fully matches restore-format size and Philox offset divisibility; no CUDA generator was created or restored. See [official PyTorch 2.7.1 state contract](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/cuda/CUDAGeneratorImpl.cpp#L297-L344).
- Prior validation failed because the independent verifier required at least 100 bytes for both RNG engines. The patch distinguishes actual native formats without skipping state validation. A first follow-up launcher expansion sent no source bytes and performed 0 filesystem reads/updates; logged separately. Only one invocation ran the corrected real verification.

The 10→50 continuation entry remains separate, prepared but not started. This result clears the real **CPU** state acceptance, not the need for a separately authorized resumed GPU update and verification in a future continuation. No weights, candidate or training/image content have been committed.
