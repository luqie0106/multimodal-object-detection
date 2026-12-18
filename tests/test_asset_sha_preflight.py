"""Tiny synthetic fixtures; no real research assets or GPU."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "asset_sha_preflight.py"


class AssetPreflightTest(unittest.TestCase):
    def setUp(self):
        stack = tempfile.TemporaryDirectory()
        self.addCleanup(stack.cleanup)
        self.root = Path(stack.name)
        (self.root / "original").mkdir()
        self.data = self.root / "original" / "weights.bin"
        self.data.write_bytes(b"abc")
        self.manifest = self.root / "manifest.json"
        self.row = {"path": "original/weights.bin", "sha256": hashlib.sha256(b"abc").hexdigest(),
                    "size": 3, "type": "file"}

    def write(self, rows=None):
        self.manifest.write_text(json.dumps({"version": 1, "files": [self.row] if rows is None else rows}))
        return self.pin()

    def pin(self):
        # Test fixtures can explicitly approve their own synthetic contents.
        return hashlib.sha256(self.manifest.read_bytes()).hexdigest()

    def preflight(self, *extras):
        return subprocess.run([sys.executable, str(TOOL), "--root", str(self.root),
                               "--manifest", str(self.manifest), *extras],
                              text=True, capture_output=True, check=False)

    def result_is(self, expected, *extras):
        r = self.preflight(*extras)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn(expected, r.stderr)
        self.assertNotIn("PASS", r.stdout)

    def test_release_pin_and_exact_bytes(self):
        pin = self.write()
        r = self.preflight("--manifest-sha256", pin)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("PASS: 1 file(s), 3 bytes", r.stdout)
        self.assertIn(pin, r.stdout)

    def test_malformed_pin_and_changed_manifest(self):
        pin = self.write()
        self.result_is("trusted manifest SHA", "--manifest-sha256", pin[:-1])
        self.manifest.write_text("not JSON anymore")
        self.result_is("manifest SHA256 mismatch", "--manifest-sha256", pin)

    def test_short_long_uppercase_and_nonhex_expected_asset_hash(self):
        for bad in (self.row["sha256"][:-1], self.row["sha256"] + "0",
                    self.row["sha256"].upper(), "g" * 64):
            with self.subTest(expected=bad):
                pin = self.write([{**self.row, "sha256": bad}])
                self.result_is("expected 64 lowercase hexadecimal SHA256", "--manifest-sha256", pin)

    def test_changed_asset_and_missing_asset(self):
        pin = self.write()
        self.data.write_bytes(b"xyz")
        self.result_is("'original/weights.bin': SHA256 mismatch", "--manifest-sha256", pin)
        self.data.unlink()
        self.result_is("'original/weights.bin': missing", "--manifest-sha256", pin)

    def test_duplicate_rows_and_unsafe_paths(self):
        pin = self.write([self.row, self.row])
        self.result_is("duplicate asset path", "--manifest-sha256", pin)
        for name in ("../weights.bin", "original/../weights.bin", "./x", "a//b", "/tmp/x"):
            with self.subTest(name=name):
                pin = self.write([{**self.row, "path": name}])
                self.result_is("canonical relative path", "--manifest-sha256", pin)

    def test_duplicate_keys_and_wrong_type_or_size(self):
        self.manifest.write_text('{"version":1,"version":1,"files":[]}')
        self.result_is("duplicate JSON key", "--manifest-sha256", self.pin())
        pin = self.write([{**self.row, "type": "directory"}])
        self.result_is("type must be 'file'", "--manifest-sha256", pin)
        pin = self.write([{**self.row, "size": 4}])
        self.result_is("size mismatch", "--manifest-sha256", pin)

    def test_reject_symlink_directory_and_size_budget(self):
        pin = self.write()
        self.result_is("assets were not hashed", "--manifest-sha256", pin, "--max-total-bytes", "2")
        self.data.unlink()
        self.data.mkdir()
        self.result_is("not a regular file", "--manifest-sha256", pin)
        self.data.rmdir()
        (self.root / "other").write_bytes(b"abc")
        self.data.symlink_to(self.root / "other")
        self.result_is("symlinks not accepted", "--manifest-sha256", pin)

    def test_exact_git_blob_ignores_edited_working_tree_but_rejects_short_pin(self):
        self.write()

        def git(*args):
            return subprocess.check_output(["git", "-C", str(self.root), *args],
                                           stderr=subprocess.STDOUT, text=True).strip()

        git("init", "-q")
        git("add", "manifest.json")
        git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
            "-c", "commit.gpgsign=false", "commit", "-qm", "Approve test manifest")
        commit = git("rev-parse", "HEAD")
        self.manifest.write_text("worktree copy is not authoritative")
        base = [sys.executable, str(TOOL), "--root", str(self.root), "--manifest", "manifest.json",
                "--git-repo", str(self.root), "--git-commit"]
        r = subprocess.run(base + [commit], text=True, capture_output=True, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"git_commit={commit}", r.stdout)
        r = subprocess.run(base + [commit[:12]], text=True, capture_output=True, check=False)
        self.assertEqual(r.returncode, 1)
        self.assertIn("full lowercase commit", r.stderr)


if __name__ == "__main__":
    unittest.main()
