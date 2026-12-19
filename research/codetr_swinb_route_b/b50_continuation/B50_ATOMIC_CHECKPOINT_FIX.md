# Swin-B checkpoint publication fix (unreleased)

## What failed in #166

Actual deployed runner SHA256
 `6f162e5c64f450bf9bc34dd18c6e486921d8941fd41436cd95dcec6ad4f4ba69`.
The E20 epoch receipt records 14,000 global updates. The old `save_pair`
guard treated every `epoch-*` path as a checkpoint, including its own
`epoch-11-log.json` through `epoch-20-log.json`. This raised before making the
pending directory. The historical block contains only those logs plus its
existing restore/progress records, not E20 weights or any pending E20 pair.
Systemd records exit 1, 99m21.998s CPU, 99m26.076s wall, and 6.6G reported peak
host memory. H600 export did not start. E10 and the failed-run files were
preserved; this patch cannot recover E20.

## What changed

- Accept only ordinary regular files for the actual diagnostic filenames.
  Refuse any other existing object: earlier/target checkpoint, pending directory,
  files, receipts, symlinks or an ambiguous log path. An exclusive nonblocking
  flock on the output directory prevents two saver processes in the same block.
- Stage Torch resume/native files with exclusive creates in a private directory;
  flush and fsync both, hash both and write/fsync the manifest. Publish the
  entire directory with Linux `renameat2(RENAME_NOREPLACE)`, then fsync its
  parent. There is no replace-capable fallback. Check disk/deadline before
  publishing; a partial or failed staged write is never eligible and a later
  save cannot reuse it. An already published milestone is never overwritten.
- Immutable JSON receipts use exclusive hard-link publication. Only rolling
  `progress.json` uses replacement. Original optimizer, model, training
  inputs, sampler, LR, epoch clock and milestone file names are unchanged.
  The helper still requests the original CUDA RNG in its actual GPU entry;
  the CPU fixture substitutes an explicitly no-CUDA pack only for tests.
- Outer completion is still required. If publication fsync itself fails, the
  call fails even if a fully populated directory is visible; no success
  receipt is emitted by this entry. No automatic retry has been added.

The new runner SHA needs its own frozen manifest and separately authorized
release. Do not edit the #166 deployment, the owner-pinned historical E10,
the worker or FIFO to install it retroactively.

## Isolated Linux CPU regressions

Tested on the same host's ext4 and original Python/Torch environment, in a
distinct scratch directory with CUDA hidden, one CPU, nice 19 and idle I/O.
13 tests executed (9 B + 4 L) in 1.74 s wall, 1.73 CPU-core s, 697.3 MiB peak
process RSS. They cover real CPU Torch serialization/load of the two B
files with all original diagnostics present, matching hashes/shapes/optimizer
cursor, all existing-path collisions, an inserted empty final directory at
publish time, an incomplete second save, budget failure, missing no-replace
support, concurrent lock, and immutable receipt collision. This is not a
CUDA continuation or real E20 checkpoint. The first isolated test invocation
also passed all nine B cases; its L AST wrapper missed the production os
global and expected False instead of the real rejection exception. Both
harness issues were corrected; no L source changed. See the CPU receipt.

## Swin-L #168 read-only comparison

The four checked L sources matched the deployed hashes. L performs each
rolling exact-update seal and end-of-segment hard link before its per-epoch
log write. A same-epoch log does not block its real saver. The actual nested
saver accepted a pre-existing log in CPU isolation and rejected both a
duplicate seal and a pre-occupied final checkpoint without overwriting.
The actual materializer's per-file exclusive hard link also rejected an
occupied destination; normal half-publication with a nonzero original child
status, no completion record, or a malformed/non-complete record was
rejected by the dispatch checker.

L has a separate, narrower hardening opportunity: its two public materialized
files are individually atomic, not a directory transaction. Readiness is
gated on actual systemd child exit 0 and a marker the approved publisher writes
after both files and their digests. The current readiness predicate checks
marker identity and nonempty hash fields, not those hashes against both files.
An intentionally fabricated marker in the isolated CPU test passes that
predicate even without files; this did not happen to #168. For future
hardening, verify regular files and size/SHA against the same genuine marker,
or adopt an independently sealed pair. This is not the B log-prefix bug.
No L changes, deployment, GPU, queues, or user files were made.
