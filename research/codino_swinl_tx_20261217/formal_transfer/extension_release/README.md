# Swin-L approved exact E6 → E24 continued fit

Release Sentinel_faae7e33562c81919f29956a51318a60 puts this one Swin-L
job behind B E20 (#166) and Medoid (#167). Neither predecessor changes.
No new B epochs, E6 rerun, Test1000, or production package.

Source: independently preserved #145 E6 475921413 B, inode 10498050,
SHA-256 7dc2828e49b02b8b8f5b84956855b2d6fa438336fb0aee130a0dfd3054986b09.
#165 verified real update 4201 with original fused AdamW; its temporary
output is not the parent. E6 has Python/Torch CPU/CUDA RNG but no NumPy RNG,
EMA or scaler. Saved RNG states are restored, NumPy initialized only
on entering this approved extension, then saved/restored. No bitwise claim.

Single phase: 4201 at 1e-6, 4400 at 5e-6 (200 steps, j/199), one
continuous cosine to 1e-6 at update 16800. Each epoch has 700 updates,
two unchanged one-image microbatches per update, frozen Swin-L, unchanged Train1400
order/augmentation, BF16 AMP and FP32 losses, true native fused MSDA, all
auxiliary paths, no optimizer-group/state reset. No rewarming upon
milestone or retry. Every new epoch saves sampler/cursor and real moment
groups, CPU/CUDA/NumPy/Python RNG, and pinned original frozen backbone.
CPU materialization saves exclusive full ckpt and separate pth at E10/20/24.
Internal rolling state is separate; original E6 and milestone copies stay.

One H600 forward per image per E10/20/24 yields native Top100 and raw
Top300 with original positional decode/ranks. Identical official 12-class
E05 score and exact C3 replays only if both frozen references match.
Distinct bounded CPU scoring is not a training or selection gate.
H600 locked assessment only; E6 historical native result reused, missing
old raw bank not guessed. Any CPU pressure can transparently defer score.

Inherited FIFO GPU descriptor, per-phase named systemd cgroups with real
InvocationID/PIDs/exit and emptiness, system reserve/PSI/paging, released
real driver. The 7.35 GiB peak reserved reading is telemetry, not an
artificial OutOfMemoryError. True CUDA/driver/cgroup/host failures remain
terminal. One typed genuine CUDA OOM retry at most for the full approved
job, only from the last sealed NEW epoch with clean GPU/host, sufficient
remaining budget, and verified matching live restore before another update.
Not on fatal CUDA/driver, host OOM, timeout, kill, missing state or budget.
No actual CUDA fault was induced in CPU validation.

Caps: train/publication 675 GPU-lock min, three H600 exports 12 GPU
min each, total 711 GPU-lock min, CPU840 core-min, wall780 min, RAM10GiB,
swap1GiB, new disk14GiB. Based on verified #145 median 2.66 s/step,
planning estimates after L starts: E10 ~2h10, E20 ~7h25, E24 ~9h35–10h.
#145 H600 native export took 4.59 min; dual capture incremental cost unmeasured.
