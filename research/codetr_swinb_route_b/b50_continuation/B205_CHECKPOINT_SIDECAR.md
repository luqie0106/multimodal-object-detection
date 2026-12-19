# Swin-B #205: checkpoint sidecar collision, isolated repair

**Historical incident, read-only.** The deployed SHA was
`2c7719e7f3126a79f1bb07becb96d3862ebaa53189307f2ff1b86e8db7f64cca`,
exact source `3505a16`. At E11 / 7,700, the existing runner's real
`save_rolling` rejected its own `first-epoch-admission.json` **before**
creating a checkpoint temporary file. Last reported throughput was
0.860285 s/update; 33,600 real fused forwards and backwards each.
The fit directory in that actual invocation held these three regular
files (not even a pending/latest file):

| Name | Bytes | SHA256 |
|---|---:|---|
| first-epoch-admission.json | 449 | `37c4125a791b487c0d68167c2206fad8147b4d6907ac4a2eb4b416097f922fa3` |
| progress.json | 362 | `4b872229d47b511a0c2b9fcba4a5927dcfad051bd4764d05ed6f4ca9751361a4` |
| restored.json | 591 | `d82914721bcfd83edbf9079e7c8325832c26864817718f3e9aa2242f768e507b` |

Native fit-release SHA `868f3a2a650d286c5ef9ae62390a82772898f5e9cb8082be934c569cea8c98d4`:
exit 1, 621.8792 GPU-lock seconds, 607.4737 CPU core-seconds,
GPU safely released, no verified E11. Outer complete SHA
`4b2e8e66a54ff308a01aac44813b7a11b86de1b11f4f0a69ff9427a2708814a4`.
This is not a recovered E11. E10 and the old run remain immutable. Any
recovery of an external artifact is a separate read-only inventory;
this fix does not generate or attest one.

**Change.** Only two clock-sidecar forms can enter the existing namespace
otherwise reserved for checkpoint writes: the one first-epoch record and
the corresponding `epoch-11…19-next-admission.json` emitted by the same
driver. Simply allowing the first filename would fail at the next epoch;
allowing filenames globally could weaken conflict detection. The driver
keeps an in-process registry of exact artifacts it itself wrote with the
existing exclusive durable writer, matching the inode that writer
created, single-link regular type, content SHA and stat stamp. A foreign
file of the same name/type/bytes, symlink, unexpected complete or partial
checkpoint, disappearance or change still fails. The check is now also
executed before the first and any subsequent epoch's updates, and
rechecked after actual independent readback before publication. Existing
NOREPLACE/EXCHANGE, immutable milestone archive, prior inode, readback and
fit/output authorization protections stay intact. Model, dose, scheduler
function, budgets, clock window and proposal are unchanged. No source is
changed in the historical deployment; the next authorized release must
pin the new source. No cross-version rolling state migration is proposed.

**CPU verification.** The actual production writer and
`b_epoch_readback.verify_checkpoint` ran on small local PyTorch states,
with the observed three startup filenames and the real next-admission
writer. Two independent process reads sealed E11 then E12 in the fixture.
An unexpected file injected during independent readback preserved E11;
a separate fresh process restored model/AdamW/RNG/sampler and ran the
fixture's next update at 7,701 with continuous LR. Also exercised
immutable E20 archive, same-byte different-inode denial, occupied path and
symlink denial, bad disk/reader writes, SIGKILL, exact owner-held resume,
and existing time controls. On Mac the fixture alone uses the OS's real
`renameatx_np(RENAME_EXCL/RENAME_SWAP)` for the production Linux
`renameat2` operation; the production implementation is unchanged.
28 tests passed (4.735 s in unittest). No real E10 tensors were loaded;
no TX execution/write, GPU, queue, production or automatic retry.

See `B205_CHECKPOINT_CPU_RECEIPT.json` for the exact source and test logs
fingerprints. This is a cold repair for independent review, not
permission to start B, consume the failed-run debit again or change
the W admission order.
