# Recovery GPU stage sealed; no scientific outcome yet

TX task #133 finished the whole official B700 frozen feature extraction: 700 images, 280,000 candidate rows, GPU lock 103.064 seconds, CUDA reserved peak 1,029,701,632 bytes, RAM peak 3,761,127,424 bytes, zero swap. Both arrays and the image/geometry binding have independently recorded SHA256 values. The first-32 admission and all 700 were inside the original budget. All large assets stay on TX.

The CPU scoring subprocess then exited 1 before training or scoring. The root cause is that the existing `assess.py` uses a sibling `decode.py`, while the dynamic loader did not add its directory. This is ordinary launch integration, not a scientific negative. No AP was produced. The unchanged historical invocation used the scorer's sibling directory on `sys.path`; restoring that single import-path setting with the same command needs no model forward, new weights, parameter changes or cross-fold changes.

Conservative cumulative charged CPU time 67.233461 core-s, wall 113.422819 s, GPU 103.064413 s, disk 107,530,536 bytes. CPU-only continuation can reuse all four exact hashed extraction receipts and original frozen score entry while debiting all of the above. Do not overwrite this terminal receipt, re-extract the GPU asset, count a score from this exit, or gate V2 on it.
