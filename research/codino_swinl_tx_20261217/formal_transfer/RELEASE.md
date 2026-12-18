# Actual staged and enrolled release

Owner approval: `Sentinel_410363bb54f8819181842a1457caf227`. Formal
single-arm six-epoch Swin-L training plus locked final-endpoint H600 export
and CPU evaluation. B #144 really released the GPU and outer B safe-for-next
was true; its scientific result was not a gating condition. The existing
FIFO appended L #145, showback in `queue-registered.json`. No prior task
was paused, restarted, preempted, or modified. The original #142 admission
and public draft were not changed.

The exact release is `release.json`; deployment ran the already-accepted
08bb0ffc asset-preflight CLI outside GPU ownership. Report:
`asset-preflight.txt`, 13 files / 948,892,317 bytes. The original #142
Torch/CUDA/full-aux/frozen-backbone path is reused without running new
parity. The same sealed `formal.py` and `plan.json` from the approved
preparation are run under the independent `-train.service`. Receipt at
first live verification: systemd active, runtime 3h59m38s, memory high
8 GiB, dynamic memory cap 9.16 GiB under 10 GiB, swap cap 1 GiB.

After final train step 4200, the supervised phase identity-seals the
compact endpoint; the export service gets only the `images` section of
the authoritative H600 object, after training is complete. Optional
camera views and alternate checkpoints are not run. The GPU result is
sealed and its clean handoff verified before dispatching the CPU-only
systemd tail. Labels are decoded only in the scorer with GPU invisible.
The mature comparison loads the existing mature core, proves original
REF rows match on every image in both fixed pools and replaces only
the original single-view C3 source at its historical weight/ingress.
Standalone scoring remains separately recorded if that replay fails.
No Test1000, no retraining of any other model, no production action.

This is a release receipt, not a training or scoring result. The genuine
final receipts remain on TX, rather than writing over this handoff.
