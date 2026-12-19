# One authorized E10 → E20 rerun with verified checkpoint readback

This release does not touch #166, original E10, L, Medoid or the queue worker.
One new task is for the existing FIFO tail. The root thread owns any actual
queue insertion. E21+, Test1000, production and additional pool variants
are excluded. No command in this source tree changes queue state.

The new owner grant is 125 GPU-lock minutes and 135 CPU core/wall minutes
for fit, plus separate 12 GPU-lock minutes, 20 CPU core-minutes and
30 service-wall minutes for the fixed H600 job. Host/reserved/disk limits
are the agreed 9 GiB / 7.35 GiB / 2 GiB at fit and 8 GiB / 7.35 GiB /
0.35 GiB at H600, no swap. Prior/independent CPU stages are charged within
the fit phase's original shared lease, and exact native official CPU
scoring shares the separate H600 evaluation envelope. No old GPU time
is silently reused. The fit deadline reserves space for the independent
reader and the H600 GPU child reserves space for official CPU scoring
inside its 12-minute shared lease; old H600 dual export observed ~2m8s.

1. Native prior CPU unit independently hashes and loads the actual E10
   resume/native files on CPU, verifies original training/sampler plan,
   AdamW, RNG and clock, and emits a pinned readback before GPU training.
2. Train exactly updates 7001–14000, using the unchanged absolute B
   schedule and true rolling atomic write at every completed epoch. Do
   not use the smoke block, old failed #166 staging, new weights, or a new
   LR plan. E20 native and full resume are separate from historical output.
3. A new, separate CUDA-hidden systemd unit actually deserializes the new
   E20 pair. It binds an independently frozen verifier source SHA, the
   actual fit terminal and original E10 release. It checks exact model
   dtype/shape/keys, native and full-resume tensors bytewise, unchanged
   frozen model parameters vs E10, movement in actual live parameters,
   optimizer moments/options/ages, six group LRs, clock, sampler and RNG.
   Independently verified artifacts are required by GPU inference.
4. The exact one-pass H600 archive exports native Top100 and FP32 raw300
   together. GPU release is independently read back before the isolated
   official CPU native score. The final queue outcome requires the score,
   not a file-name match or an inference-only checkpoint. CPU/engineering
   failure preserves qualifying sealed files and never reruns GPU itself.

No current materialized E20 exists. The actual new isolated reader cannot
verify E20 before authorized training produces it. E10 metadata-only
admission uses real file/type/CPU loads; the previously measured actual
E10 full CPU restore and double GPU restoration remain independently
sealed. No new GPU or real fit is done by preparation.
