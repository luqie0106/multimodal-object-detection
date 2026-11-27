import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import r10_rtdetr_full as r10
import r7_rtdetr as r7


class FullRecipeTests(unittest.TestCase):
    def test_recipe_is_fixed_and_r7_remains_untouched(self):
        before_fit = dict(r7.FIT)
        before_provenance = r7.provenance
        before_prepare = r7.prepare_data
        module = r10.configure(SimpleNamespace(**{
            "__name__": "test-module", "FIT": dict(r7.FIT), "EPOCHS": r7.EPOCHS,
            "SIZE": r7.SIZE, "PREDICT": dict(r7.PREDICT), "provenance": r7.provenance,
            "TRAIN_PROJECT": r7.TRAIN_PROJECT, "inspect_checkpoint": r7.inspect_checkpoint,
            "digest": r7.digest, "verify_split": r7.verify_split, "SPLIT": r7.SPLIT,
        }))
        self.assertEqual(module.FIT["batch"], 2)
        self.assertEqual(module.FIT["imgsz"], 1024)
        self.assertEqual(module.FIT["epochs"], 100)
        self.assertTrue(module.FIT["amp"])
        self.assertEqual(r7.FIT, before_fit)
        self.assertIs(r7.provenance, before_provenance)
        self.assertIs(r7.prepare_data, before_prepare)

    def test_identity_requires_exact_unique_2000_with_diagnostic_overlap(self):
        with tempfile_dir() as directory:
            run = Path(directory)
            (run / "data").mkdir()
            train = [f"C:/repo/datasets/Train2000/visible/im{i:04}.png" for i in range(2000)]
            val = train[1400:]
            (run / "data/train.txt").write_text("\n".join(train), encoding="utf-8")
            (run / "data/val.txt").write_text("\n".join(val), encoding="utf-8")
            identity = r10._image_identity(run)
            self.assertEqual(identity["train_images"], 2000)
            self.assertEqual(identity["union_images"], 2000)
            self.assertEqual(identity["h600_overlap_images"], 600)
            self.assertIn("diagnostic-only", identity["h600_role"])
            (run / "data/train.txt").write_text("\n".join(train[:-1] + [train[0]]), encoding="utf-8")
            with self.assertRaises(ValueError):
                r10._image_identity(run)


from contextlib import contextmanager
import tempfile


@contextmanager
def tempfile_dir():
    with tempfile.TemporaryDirectory() as value:
        yield value


if __name__ == "__main__":
    unittest.main()
