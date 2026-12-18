#!/usr/bin/env python3
"""Read-only check of a separately pinned manifest and its regular-file assets."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

MAX_MANIFEST = 1 << 20
BLOCK = 1 << 20
SHA = re.compile(r"[0-9a-f]{64}")
OID = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")


class Invalid(ValueError):
    pass


def digest(value, what):
    if not isinstance(value, str) or not SHA.fullmatch(value):
        length = len(value) if isinstance(value, str) else "not a string"
        raise Invalid(f"{what}: expected 64 lowercase hexadecimal SHA256 characters, got {length}")
    return value


def relative(value, what):
    if (not isinstance(value, str) or not value or value.startswith("/")
            or any(c in value for c in ("\\", ":")) or any(ord(c) < 32 for c in value)
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise Invalid(f"{what}: expected a canonical relative path, got {value!r}")
    return value


def no_duplicate_keys(pairs):
    record = {}
    for key, value in pairs:
        if key in record:
            raise Invalid(f"duplicate JSON key: {key!r}")
        record[key] = value
    return record


def manifest_rows(raw):
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=no_duplicate_keys)
    if (not isinstance(doc, dict) or set(doc) != {"version", "files"}
            or type(doc["version"]) is not int or doc["version"] != 1
            or not isinstance(doc["files"], list) or not doc["files"]):
        raise Invalid("expected manifest version 1 and a nonempty files list")
    seen = set()
    for entry in doc["files"]:
        if (not isinstance(entry, dict) or not {"path", "sha256"} <= set(entry)
                or not set(entry) <= {"path", "sha256", "size", "type"}):
            raise Invalid("file entry needs path and sha256 (optional size and type)")
        name = relative(entry["path"], "asset path")
        if name in seen:
            raise Invalid(f"{name!r}: duplicate asset path")
        seen.add(name)
        digest(entry["sha256"], f"{name!r} expected digest")
        if "size" in entry and (type(entry["size"]) is not int or entry["size"] < 0):
            raise Invalid(f"{name!r}: size must be a nonnegative byte count")
        if "type" in entry and entry["type"] != "file":
            raise Invalid(f"{name!r}: type must be 'file'")
    return doc["files"]


@contextmanager
def regular_file(path, name, directory=None):
    # On macOS fdopen rejects directories itself, so check type before calling it.
    # NONBLOCK also prevents waiting on a FIFO simply to reject it.
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise Invalid(f"{name!r}: not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            yield stream
    finally:
        os.close(fd)


def pinned_manifest(path, expected):
    expected = digest(expected, "trusted manifest SHA")
    with regular_file(path, path) as stream:
        raw = stream.read(MAX_MANIFEST + 1)
    if len(raw) > MAX_MANIFEST:
        raise Invalid("manifest exceeds 1 MiB; no assets checked")
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        raise Invalid(f"manifest SHA256 mismatch: expected {expected}, got {actual}")
    return raw, f"manifest_sha256={actual}"


def git_manifest(repo, commit, name):
    if not isinstance(commit, str) or not OID.fullmatch(commit):
        raise Invalid("Git pin must be a full lowercase commit ID; no branch, tag, or abbreviation")
    name = relative(name, "Git manifest path")

    def git(*args):
        # Do not let a local replace ref redirect an approved object identity.
        p = subprocess.run(["git", "--no-replace-objects", "--literal-pathspecs",
                            "-C", str(repo), *args], capture_output=True, check=False,
                           env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""})
        if p.returncode:
            raise Invalid(f"Git {args[0]} failed: {p.stderr.decode(errors='replace').strip()}")
        return p.stdout

    if git("rev-parse", "--verify", commit + "^{commit}").decode().strip() != commit:
        raise Invalid("Git pin does not identify the exact approved commit object")
    tree = git("ls-tree", "--full-tree", "-z", commit, "--", name)
    fields = tree.rstrip(b"\0").split(b"\t", 1)
    if (len(fields) != 2 or fields[1] != os.fsencode(name)
            or fields[0].split()[:2] not in ([b"100644", b"blob"], [b"100755", b"blob"])):
        raise Invalid(f"{name!r}: not a regular manifest blob at the approved commit")
    blob = commit + ":" + name
    if int(git("cat-file", "-s", blob)) > MAX_MANIFEST:
        raise Invalid("manifest exceeds 1 MiB; no assets checked")
    raw = git("cat-file", "blob", blob)
    return raw, f"git_commit={commit} manifest_sha256={hashlib.sha256(raw).hexdigest()}"


@contextmanager
def open_asset(root_fd, name):
    dirs = []
    try:
        directory = root_fd
        for part in name.split("/")[:-1]:
            directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                dir_fd=directory)
            dirs.append(directory)
        with regular_file(name.split("/")[-1], name, directory) as stream:
            yield stream
    except OSError as exc:
        raise Invalid(f"{name!r}: missing or not accessible as a plain asset ({exc.strerror}); symlinks not accepted") from exc
    finally:
        for fd in reversed(dirs):
            os.close(fd)


def file_stamp(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def verify_assets(root, rows, ceiling):
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        total = 0
        metadata = {}
        for record in rows:
            name = record["path"]
            with open_asset(fd, name) as stream:
                s = os.fstat(stream.fileno())
                if "size" in record and s.st_size != record["size"]:
                    raise Invalid(f"{name!r}: size mismatch: expected {record['size']} bytes, got {s.st_size}")
                metadata[name] = file_stamp(s)
                total += s.st_size
        if ceiling is not None and total > ceiling:
            raise Invalid(f"{total} bytes exceeds preflight cap {ceiling}; assets were not hashed")
        for record in rows:
            name = record["path"]
            with open_asset(fd, name) as stream:
                mark = metadata[name]
                if file_stamp(os.fstat(stream.fileno())) != mark:
                    raise Invalid(f"{name!r}: asset changed between preflight and hashing")
                hasher = hashlib.sha256()
                remaining = mark[2]
                while remaining:
                    block = stream.read(min(BLOCK, remaining))
                    if not block:
                        raise Invalid(f"{name!r}: asset truncated during hashing")
                    hasher.update(block)
                    remaining -= len(block)
                if file_stamp(os.fstat(stream.fileno())) != mark:
                    raise Invalid(f"{name!r}: asset changed during hashing")
                actual = hasher.hexdigest()
                if actual != record["sha256"]:
                    raise Invalid(f"{name!r}: SHA256 mismatch: expected {record['sha256']}, got {actual}")
        return total
    finally:
        os.close(fd)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="root of the pinned assets")
    p.add_argument("--manifest", required=True,
                   help="local manifest file in SHA mode; relative path at pinned commit in Git mode")
    trust = p.add_mutually_exclusive_group(required=True)
    trust.add_argument("--manifest-sha256", help="full manifest digest from an independently approved receipt")
    trust.add_argument("--git-commit", help="independently approved full Git commit ID")
    p.add_argument("--git-repo", type=Path, help="local Git repository (Git mode only; no fetch)")
    p.add_argument("--max-total-bytes", type=int, help="return unverified without hashing above this byte cap")
    a = p.parse_args(argv)
    if (a.git_repo is None) != (a.git_commit is None):
        p.error("--git-repo is required with --git-commit and not used in SHA mode")
    if a.max_total_bytes is not None and a.max_total_bytes < 0:
        p.error("--max-total-bytes must be nonnegative")
    try:
        raw, trust_label = (git_manifest(a.git_repo, a.git_commit, a.manifest) if a.git_commit is not None
                            else pinned_manifest(a.manifest, a.manifest_sha256))
        rows = manifest_rows(raw)
        total = verify_assets(a.root, rows, a.max_total_bytes)
    except (ValueError, OSError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"PASS: {len(rows)} file(s), {total} bytes, {trust_label}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
