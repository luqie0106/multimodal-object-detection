"""Historical Windows receipt relocation must retain byte-identity checks."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research.r45.evaluate import checked, frozen_assets


class AssetRelocationTest(unittest.TestCase):
    def test_receipt_is_immutable_and_hash_is_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            relative = Path("runs/ops/r44-production/adaptation/models/V30-fold-0.joblib")
            asset = root / relative
            asset.parent.mkdir(parents=True)
            asset.write_bytes(b"frozen-head")
            record = {"path": "C:\\Users\\96451\\projects\\mmd\\" + str(relative).replace("/", "\\"),
                      "sha256": hashlib.sha256(b"frozen-head").hexdigest()}
            original = dict(record)
            with patch("research.r45.evaluate.os.name", "posix"):
                self.assertEqual(checked(root, record), asset)
                self.assertEqual(record, original)
                asset.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    checked(root, record)

    def test_rejects_unknown_root_and_traversal(self):
        with patch("research.r45.evaluate.os.name", "posix"):
            for raw in (r"C:\other\V30-fold-0.joblib",
                        r"C:\projects\mmd\runs\..\outside.joblib"):
                with self.assertRaisesRegex(ValueError, "Cannot relocate"):
                    checked(Path("."), {"path": raw, "sha256": "0" * 64})

    def test_relative_and_native_absolute_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            asset = root / "model.joblib"
            asset.write_bytes(b"head")
            sha = hashlib.sha256(b"head").hexdigest()
            for path in (str(asset), asset.name):
                self.assertEqual(checked(root, {"path": path, "sha256": sha}), asset)

    def test_windows_relative_seal_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "research/r44_production/adapt.py"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"sealed-source")
            self.assertEqual(checked(root, {"path": r"research\r44_production\adapt.py",
                             "sha256": hashlib.sha256(b"sealed-source").hexdigest()}), path)

    def test_frozen_sources_and_original_receipt_remain_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            production = root / "research/r44_production"
            production.mkdir(parents=True)
            for name, text in {"adapt.py":"adapt", "fusion.py":"fusion", "recipes.json":'{"contexts":{}}'}.items():
                (production / name).write_text(text)
            sha = lambda name: hashlib.sha256((production / name).read_bytes()).hexdigest()
            ops = root / "runs/ops/r44-production"
            (ops / "adaptation").mkdir(parents=True)
            seal = {"recipe_sha256":sha("recipes.json"), "sources": {
                "research\\r44_production\\adapt.py":sha("adapt.py"),
                "research\\r44_production\\fusion.py":sha("fusion.py")}}
            (ops / "freeze.json").write_text(json.dumps(seal))
            receipt = ops / "adaptation/report.json"
            receipt.write_text(json.dumps({"exit_code":0,"recipe_sha256":sha("recipes.json"),
                "source_sha256":sha("adapt.py"),"feature_source_sha256":sha("fusion.py")}))
            original = receipt.read_bytes()
            self.assertEqual(frozen_assets(root), ({"contexts":{}}, seal))
            self.assertEqual(receipt.read_bytes(), original)
            (production / "fusion.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                frozen_assets(root)


if __name__ == "__main__":
    unittest.main()
