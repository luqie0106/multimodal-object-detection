# First services: host admission stopped all three before real work

Owner-approved #152 L, #153 B and #154 LB were appended to the original FIFO without changing preceding tasks. Each actual service exited 1 at the same host startup gate after a bounded 15-second lease attempt. FIFO displayed wrapper done because each delivered a true terminal receipt after releasing resources; it was not a package success. No GPU lease/forward, Test1000 row or pixel read, reference replay, scoring, package, continuation, submission or changes to original assets. The independent scientific four-arm CPU sidecar continued.

| Arm / FIFO | CPU core-s | Service s | Disk bytes | GPU lock | Terminal SHA256 |
|---|---:|---:|---:|---:|---|
| L / #152 | 0.009559 | 15.006341 | 98,304 | 0 | 1b5d4d8d9a788d708baf94f127e8bab0036a89decccee58565b0b806e1679c3b |
| B / #153 | 0.009660 | 15.005873 | 98,304 | 0 | f430f7d2c141b31743b0fb3c58bb32b8e5781337015495cfa4a646ebe0e986c8 |
| LB / #154 | 0.009519 | 15.006315 | 98,304 | 0 | c6bd733341b7806d0643af49b7f6c2e35b11cdbd23b481b7b759df648bfaa59e |

Follow-up observed **9.942 GiB MemAvailable**, **2.729 GiB** sidecar promised memory tail and **0.0 PSI**. After retaining the original **3 GiB** host floor, **4.214 GiB** was safely assignable, below the 7.5 GiB minimum. These live inputs came from the original shared guard while the scientific service was active, not from a revised guard or asserted GPU runtime profile. First attempts do not persist their per-sample list in the original implementation, so their exact original PSI series is not reconstructed. LB itself stopped before the bank check; independently, neither predecessor had a native report or bank.

## One schedule-only recovery proposal

After the scientific CPU sidecar is actually terminal and no longer holds its reservation, validate four original host-snapshot samples at 3-second intervals (three stable original transitions), no competitor and same floor; only append once in original FIFO L → B → LB using distinct recovery IDs and unchanged operators/parameters. Do not start prematurely, remove active sidecar safeguards, restart an original row, overwrite a receipt, bypass a phase, or repeat an eligible bank. Original startup gate remains in every service. LB has no detector branch, verifies both full sibling banks, and stops if either cannot be sealed.

Actual debit: CPU 0.028738 core-s, wall 45.018529 s, disk 294,912 bytes, GPU 0 total. Reserve stricter per-arm debit of 1 core-s, 16 service-s and 1 MiB inclusive of launch/receipt overhead (3 s, 48 s and 3 MiB group). Remaining GPU caps 21/16/10 min; CPU seconds 2159/1919/1679; wall seconds 2384/2084/1784; disk cap each reduced by 1 MiB; unchanged RAM/CUDA/swap. Later attempts must bind to the original terminal SHAs and verify preceding recovery accounting. The common scientific evaluation remains independent, not a performance gate.
