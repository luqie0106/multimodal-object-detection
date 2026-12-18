# Staged independent continuation entry status

The separate proposed entry `continue_entry.py` now binds source
e6/4200 or exact same-extension e10/e20, validates older optimizer
state and absolute counters, reconstructs frozen weights plus trained
delta, and uses a one-time extension LR phase. The unchanged #145
entry did not acquire a resume option. The staged entry has no
independent owner release, GPU lease, queue or systemd registration.
CPU-only plan and rejection checks ran without CUDA. The real GPU
restore and long runner have not been executed.

The optional `materialize_milestone.py` can, with its separately bound
CPU release, produce physically self-contained `.ckpt` and `.pth`
from the compact end-of-epoch winner and the exact official Swin image.
Neither this entry nor the training script is started here. E6 records
missing historical NumPy explicitly; the future train process records
a new known NumPy state and checkpoints thereafter preserve it.
Archive full snapshots are for transport and analysis; the training
entry reads the small compact state to avoid reloading redundant
backbone bytes.

Separate **already authorized CPU verification only** service on TX,
`mmd-astra-codino-l-e6-source-check-20261218a.service`, has no queue
entry and runs with low priority/idle I/O, ≤2 GiB/no swap and
CUDA masked. It waits for a real complete e6 result and old training
service stop, preserves the published inode through an owner-only
same-volume hardlink, then waits for the original H600 chain and a
safe host slot before streaming the checkpoint SHA and loading metadata
with `torch.load(weights_only=True,mmap=True)` from the same Linux FD.
A TX tiny fixture verified FD mmap works and did not initialize CUDA.
No source cleanup/overwrite, label read, or 0.48-GB duplicate file.
The original e5 inode was protected separately with only a cheap
metadata check while the old training was active, not a priority SHA
stream. Watcher outcome fields distinguish training, checkpoint,
evaluation and readiness. Existence of a checkpoint or of these
prepared scripts is not proof of real continuation.

The future release must still verify runtime limits for
independent isolation under the actually approved **extension
budget**, bind the real e6 checkpoint/coverage, implement the
milestone export selector to reuse the frozen H600 contract, and account
all attempts. This staged branch intentionally does not emit or modify
any queue entry, bypass the ownership gate or touch #145.
