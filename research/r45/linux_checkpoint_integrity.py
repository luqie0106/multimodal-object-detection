"""Fail closed if a saved Linux checkpoint/export disagrees across read paths."""
import functools
import os
from pathlib import Path
import time

from research.r45.runtime import append
from research.r45.storage_recopy import digest


def verify_saved_file(path):
    path = Path(path)
    started = time.monotonic()
    stat = path.stat()
    before = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    row = {"path": str(path), "bytes": stat.st_size, "started_at": time.time(), "passed": False}
    receipt = path.parent.parent / "storage-integrity.jsonl"
    try:
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        row["buffered_sha256"] = digest(path)
        row["direct_sha256"] = digest(path, direct=True)
        stat = path.stat()
        after = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        row["identity_unchanged"] = before == after
        if row["buffered_sha256"] != row["direct_sha256"] or before != after:
            raise RuntimeError(f"Saved file integrity failed: {path}; stop without retry")
        row["passed"] = True
    except BaseException as exc:
        row["error"] = str(exc)
        raise
    finally:
        row["seconds"] = time.monotonic() - started
        append(receipt, row)
    return row


def install():
    from lightly_train._commands import train_task_helpers as helpers
    if getattr(helpers, "_r45_storage_integrity_installed", False):
        return
    native_checkpoint = helpers.save_checkpoint
    native_export = helpers.export_model

    @functools.wraps(native_checkpoint)
    def checkpoint(fabric, out_dir, state, best_or_last):
        result = native_checkpoint(fabric=fabric, out_dir=out_dir, state=state, best_or_last=best_or_last)
        verify_saved_file(helpers.get_checkpoint_path(out_dir, best_or_last))
        return result

    @functools.wraps(native_export)
    def export(out_dir, model_dict, best_or_last):
        result = native_export(out_dir=out_dir, model_dict=model_dict, best_or_last=best_or_last)
        verify_saved_file(helpers.get_exported_model_path(out_dir, best_or_last))
        return result

    helpers.save_checkpoint = checkpoint
    helpers.export_model = export
    helpers._r45_storage_integrity_installed = True
