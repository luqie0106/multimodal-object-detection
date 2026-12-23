from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from zipfile import ZIP_DEFLATED, ZipFile

import verify_submission_delivery as gate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sub = self.root / "submission"
        self.sub.mkdir()
        self.ids = self.root / "fixture-identity.json"
        self.ids.write_text(json.dumps({"official_visible_ids": [f"{i:04d}.png" for i in range(1000)]}))
        self.opts = dict(identity=self.ids, expected_identity_sha=digest(self.ids))
        self.job = "229-E4-plus-W-All-E4-Geometry-Restored-20261220"

    def archive(self, source, *, style="normal", bad_name=False):
        source.parent.mkdir(exist_ok=True, parents=True)
        with ZipFile(source, "w", ZIP_DEFLATED) as z:
            for i in range(1000):
                n = f"{i:04d}.txt"
                content = b""
                if i == 0:
                    content = b"6 0.50000000 0.50000000 0.10000000 0.20000000 0.90000000\n"
                    if style == "rounding":
                        content = b"6 0.10000000 0.50000000 0.20000001 0.20000000 0.90000000\n"
                    if style == "nan":
                        content = b"6 NaN 0.50000000 0.10000000 0.20000000 0.90000000\n"
                    if style == "loose":
                        content = b"6 0.5 0.5 0.1 0.2 0.9"
                    if style == "unsorted":
                        content += b"6 0.50000000 0.50000000 0.10000000 0.20000000 0.95000000\n"
                z.writestr("nested/"+n if bad_name and i==0 else n, content)
        return source

    def good(self):
        return self.archive(self.sub/self.job/"results.zip")

    def verify(self, p, sha=None, **kw):
        return gate.verify_delivery(p, expected_sha=sha or digest(p), **self.opts, **kw)

    def publish(self,p,sha=None,**kw):
        return gate.publish_delivery(p,submission_root=self.sub,directory=self.job,
                                     expected_sha=sha or digest(p),**self.opts,**kw)

    def test_basename_gate_precedes_io(self):
        for name in (".results.zip.part", "result.zip", "Results.zip", "results.ZIP", "renamed.zip"):
            with self.assertRaisesRegex(gate.VerificationError, "basename"):
                gate.verify_delivery(self.sub/self.job/name, identity=Path("/never-needed"), expected_sha="0"*64)

    def test_forward_layout_and_example_names(self):
        for n in ("225-A-only-20261220", "229-W-only-20261220", "229-E4-plus-W-20261220",
                  self.job, "R44-复核方案-V2-20240229"):
            self.assertTrue(gate.directory_parts(n))
        for n in ("229-A-20260229", "229-A-20261301", "229-A-2026122", "A-A-20261220",
                  "229--20261220", "229-非法 路径-20261220", "229-..x-20261220"):
            with self.assertRaises(gate.VerificationError):
                gate.directory_parts(n)

    def test_verify_and_no_derived_rounding_false_reject(self):
        p=self.archive(self.sub/self.job/"results.zip",style="rounding")
        r=self.verify(p,strict_wire=True,expected_directory=self.job)
        self.assertEqual((r["rows"],r["empty_images"],r["derived_corner_flags"]),(1,999,1))
        self.assertTrue(r["basename_ok"] and r["crc_ok"] and not r["submitted"])

    def test_wrong_sha_target_and_ids(self):
        p=self.good()
        with self.assertRaisesRegex(gate.VerificationError,"传输后 SHA256"):
            self.verify(p,sha="0"*64)
        with self.assertRaisesRegex(gate.VerificationError,"预定目标"):
            self.verify(p,expected_directory="229-W-only-20261220")
        with self.assertRaisesRegex(gate.VerificationError,"身份名单 SHA"):
            gate.verify_delivery(p,identity=self.ids,expected_sha=digest(p))
        with self.assertRaisesRegex(gate.VerificationError,"名字与官方"):
            self.verify(self.archive(p,bad_name=True))

    def test_content_reject_and_explicit_strictness(self):
        p=self.sub/self.job/"results.zip"
        with self.assertRaisesRegex(gate.VerificationError,"非有限"):
            self.verify(self.archive(p,style="nan"))
        p=self.archive(p,style="loose")
        self.assertEqual(self.verify(p)["rows"],1)
        with self.assertRaisesRegex(gate.VerificationError,"非标准 LF"):
            self.verify(p,strict_wire=True)
        p=self.archive(p,style="unsorted")
        self.assertEqual(self.verify(p)["unsorted_score_rows"],1)
        with self.assertRaisesRegex(gate.VerificationError,"不是降序"):
            self.verify(p,strict_wire=True)

    def test_crc_reject_even_when_whole_file_hash_agrees(self):
        p=self.good()
        raw=bytearray(p.read_bytes())
        ii=struct.unpack_from("<IHHHHHIIIHH",raw,0)
        offset=30+ii[-2]+ii[-1]
        raw[offset+2]^=0x40
        p.write_bytes(raw)
        with self.assertRaisesRegex(gate.VerificationError,"CRC"):
            self.verify(p)

    def test_publish_exact_bytes_no_clobber_no_mutation(self):
        p=self.archive(self.root/"old-evidence.zip")
        b=p.read_bytes()
        name=self.sub/self.job/"results.zip"
        rec=self.publish(p,strict_wire=True)
        before=name.stat()
        self.assertEqual(b,name.read_bytes())
        self.assertEqual(b,p.read_bytes())
        self.assertEqual(rec["outcome"],"MMD_RESULTS_DELIVERY_PUBLISHED_AND_VERIFIED")
        with self.assertRaisesRegex(gate.VerificationError,"已存在"):
            self.publish(p)
        self.assertEqual(before.st_ino,name.stat().st_ino)
        self.assertEqual([x.name for x in name.parent.iterdir()],["results.zip"])

    def test_bad_source_never_publishes_and_temp_removed(self):
        p=self.archive(self.root/"old-evidence.zip",style="nan")
        with self.assertRaisesRegex(gate.VerificationError,"非有限"):
            self.publish(p)
        parent=self.sub/self.job
        self.assertFalse((parent/"results.zip").exists())
        self.assertFalse(list(parent.iterdir()))

    def test_racing_no_clobber(self):
        p=self.archive(self.root/"native-pinned.zip")
        def contender(_):
            try:return self.publish(p)["outcome"]
            except gate.VerificationError as e:return str(e)
        with ThreadPoolExecutor(2) as pool:
            x=list(pool.map(contender,range(2)))
        self.assertEqual(x.count("MMD_RESULTS_DELIVERY_PUBLISHED_AND_VERIFIED"),1)
        self.assertEqual((self.sub/self.job/"results.zip").read_bytes(),p.read_bytes())

    def test_symlink_refusals_even_if_bytes_valid(self):
        src=self.archive(self.root/"previous.zip")
        (self.sub/self.job).symlink_to(self.root,target_is_directory=True)
        with self.assertRaises(OSError):
            self.publish(src)
        (self.sub/self.job).unlink()
        (self.sub/self.job).mkdir()
        link=self.sub/self.job/"results.zip"
        link.symlink_to(src)
        with self.assertRaises(gate.VerificationError):
            self.verify(link)
        with self.assertRaisesRegex(gate.VerificationError,"已存在"):
            self.publish(src)

    @unittest.skipUnless(gate.DEFAULT_IDENTITY.is_file(), "authorized Test1000 identity manifest is intentionally not bundled")
    def test_actual_pinned_compact_manifest(self):
        names,h=gate.official_members(gate.DEFAULT_IDENTITY)
        self.assertEqual((len(names),h),(1000,gate.OFFICIAL_STEMS_SHA256))
        self.assertTrue(all(n.endswith(".txt") for n in names))


if __name__ == "__main__":
    unittest.main()
