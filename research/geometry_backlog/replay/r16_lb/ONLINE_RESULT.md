# R16 S11 production closeout

- **Leaderboard (owner’s manual submission, reported): 61.7%.** The original LB anchor displays **61.8%** and remains unchanged. R16 did not improve on the displayed production anchor. No additional leaderboard precision or current rank was reported.
- **Production #169 completed, exit 0**, for the sole frozen R16 S11 package. The original LB text anchor check, fixed late-tail append, SAM prompt planning, SAM, and final packaging each exited 0. The package has 1,000 TXT files, 100,000 rows, at most 100 rows/image, 12 classes, and passed ZIP CRC. The final package on the Mac also passed CRC and matched the sealed TX SHA256. The runner did not submit to the competition.
- Package SHA256: `fb537cb2aec1932ed7bde5381bd713b67261446d199b40caa123849605a1cfe4` (2,497,246 bytes). Terminal receipt SHA256: `d9a6ff24e93fdfe0c7a957346725c7c0100d96359c5e524637e99d1b6667d54d`. Actual execution source: `57e4013ebe812abb4e9daaaa0341bc693cc01147`. The stage and resource receipt reports 219.363 GPU-lock seconds (SAM only), 250.248 CPU core-seconds and 261.972 wall seconds including preparation debit, peak host memory 5,529,821,184 bytes and zero swap.
- The FIFO later marked its orchestration record interrupted because the release check saw a changed read-only monitoring service. The row itself recorded exit 0 and no CUDA compute processes; this does not change the successful production or the valid artifact. No rerun was performed.

The earlier H600 research results are unchanged. No production output or source bank is included in this archive.
