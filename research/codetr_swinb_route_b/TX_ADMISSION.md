# TX conditional B admission handoff

The scope is one frozen native-size Co-Deformable-DETR Swin-B engineering
admission, not scientific training, 2 updates / 2 microbatches per update.
No last-stage route, longer timing run, AP, H600, Test1000, or package. The
existing serial FIFO retains its shared physical GPU lock. No other duty is
paused or reordered.

Owner message `Sentinel_f6f84dffc7088191a5074f0ba501a7d0` authorizes B only
after A's real SM120 operator parity. A #142 native numerical proof was checked
independently on TX: SHA256
`d15322b2658a984e9f5a67e498955ab132fe6373c6f9d91ad3ce5edc16bceab8`,
systemd invocation `b80ea28304544407a5eafb32191f87bd`, forward/value-grad/
location-grad/attention-grad tested in four cases with four true forward and
four true backward dispatches, no CPU fallback. A's terminal receipt
`ef28fec7f628859ffa85ddc2207ff666573afab8903480dee7ffb6836b3917e1`
binds the parity hash under the service result and confirms safe release.
The A benchmark itself is not a prerequisite. Both releases check the exact
SM120 cubin SHA256, build receipt and Python shim pinned in [dispatch](dispatch_tx.py).

The original exact official 507,000,751-byte checkpoint is staged through a
private Mac→TX SSH transfer limited to 4 MiB/s. TX gave a timeout to the direct
official Drive endpoint rather than a usable alternate. We do not claim
the transfer is done before its atomic rename and SHA256/size check.
No weight, image, labels, fitted parameters or raw predictions go into Git.

CPU prep service `mmd-codetr-swinb-private-prepare-20261218a.service`
was active with systemd invocation `777fe34616d1420c863381ae268338da`, one core,
3.5 GiB max, swap 0, nice 19, idle IO. It holds no GPU lease and no FIFO slot
while waiting for the sealed weight. After avoiding active V2 scoring tails,
it checks the old-model actual Linux CPU imports, exact strict checkpoint and
legal Train1400 input through the real legacy detector, without optimizer
updates. It seals a receipt and registers one authorized job using the
existing queue's normal `q add`; checks that the preceding actual A task has
a lower sequence number, and records the actual new sequence/state. A CPU
failure does not start CUDA. These are dependency checks, not performance
criteria.

The GPU task once released gets ≤360 s lock / ≤540 core-s / ≤540 s service
wall, ≤9 GiB RAM, ≤7.35 GiB CUDA reserved, ≤1.2 GiB cumulative added TX disk
including the checkpoint and isolated source, shared guard with ≤1 GiB
own swap. A bounded one-core child prevents CPU leakage while open GPU
lock timing includes launch and cleanup. The signed task does two real AdamW
updates from the official parent with no saved model. Preserve the four
native output levels (strides 8–64), 300 queries/12 classes, both positive
query auxiliaries, original RPN/RoI/ATSS, BF16 with FP32 sensitive islands,
and exact frozen backbone. Match the same first four legal 1920×1080 Train1400
sample identities and alternating flip policy used for the #140 admission;
resize ours to 768×1365 at 1024² area. Report both individual steps and
microbatch times, allocated/reserved peaks, cubin module load and actual CUDA
launch counts, and a plainly labeled per-epoch rough extrapolation. No CPU
or unfused fallback is permitted inside the signed GPU job. A failure leaves
a terminal receipt plus any valid partial logs without retry or new work.
