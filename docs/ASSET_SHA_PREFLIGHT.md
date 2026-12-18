# Check pinned assets before requesting a GPU slot

Use `tools/asset_sha_preflight.py` in the **CPU-only preparation shell**, before enrolling a future GPU task or taking its GPU lock. It needs Python 3 standard library on macOS/Linux and, only for Git mode, a local Git repository. It does not own a service or change any dispatcher.

Record an **independently approved immutable pin** in the run authorization: either the full SHA256 of the released manifest or the full Git commit that already contains it. Take that pin from a trusted review/release receipt or a previously verified approved commit. Do not use `sha256sum current-manifest.json` or `git rev-parse HEAD` on an unapproved checkout to supply your trust pin. The command cannot tell if the caller received a pin from a legitimate authority.

Manifest format (the row below is a three-byte example, not a production pin):

```json
{
  "version": 1,
  "files": [
    {
      "path": "inputs/example.bin",
      "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
      "size": 3,
      "type": "file"
    }
  ]
}
```

- Paths are canonical relative paths under `--root`; each appears once. All files must be regular files. `size` (bytes) and `type` (only `file`) are optional but checked when present. Symlink paths below the asset root are not resolved implicitly; pass the correct immutable asset root instead.
- Expected asset hashes are read **only** from the verified manifest. Every SHA256 must be exactly 64 lowercase hex characters. In Git mode the manifest is read from that commit's blob, not the edited working copy; Git replacement objects are disabled. No fetching, manifest generation, rewriting, or auto-repair.
- Missing/duplicate paths, short/invalid/mismatched digests, invalid metadata, and I/O errors exit nonzero. `PASS` and exit 0 mean all selected manifest entries were streamed and verified. No option declares success from metadata alone.

Release SHA mode (the input variable must come from the independently approved receipt):

```sh
python3 -B tools/asset_sha_preflight.py \
  --root "$FROZEN_ASSET_ROOT" \
  --manifest "$APPROVED_MANIFEST" \
  --manifest-sha256 "$APPROVED_MANIFEST_SHA256" || exit $?
# Existing enrollment command only after this succeeds.
```

Pinned Git mode, using the already-approved full commit recorded by the owner:

```sh
python3 -B tools/asset_sha_preflight.py \
  --root "$FROZEN_ASSET_ROOT" \
  --git-repo "$VERIFIED_REPO" \
  --git-commit "$APPROVED_COMMIT" \
  --manifest research/your_run/inputs.json || exit $?
```

Use `--max-total-bytes` to bound a light preflight's disk read. Above the cap it returns **unverified**, without streaming the files; time it separately at low I/O priority and **outside** the GPU lease. Reuse an earlier approved hash receipt only if it pins the same manifest and every asset and you can prove the actual run still reads those exact immutable objects (e.g. verified content-addressed/artifact-store files and no mutable alias). A shared filename, mtime, size, path alias, or a receipt next to mutable bytes is not this proof: rehash. Keep consuming the verified immutable assets after the check; this CLI does not lock them between verification and training. Retain existing provenance and runtime checks.

Check the implementation with:

```sh
python3 -B -m unittest discover -s tests -p test_asset_sha_preflight.py
```

No GPU queue, existing task, or existing admission entry is retroactively changed.
