"""Synthetic-data tests for tools/teammate (no real dataset, GPU or checkpoint needed)."""

import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "teammate"
sys.path.insert(0, str(TOOLS))

import make_balanced_list as mbl  # noqa: E402
import summarize_scales as ss  # noqa: E402


def make_dataset(root, labels):
    """labels: {stem: [class ids]} -> root/labels/<stem>.txt (None = no file at all)."""
    (root / "labels").mkdir(parents=True)
    for stem, classes in labels.items():
        if classes is not None:
            (root / "labels" / f"{stem}.txt").write_text("".join(f"{c} 0.5 0.5 0.1 0.1\n" for c in classes))


def counts_of(spec):
    return [Counter(classes) for classes in spec]


class BalancedListTests(unittest.TestCase):
    def test_empty_label_file_is_kept_once(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_dataset(root, {"a": [], "b": [0, 0]})
            counts = [mbl.image_counts(root, "a"), mbl.image_counts(root, "b")]
        self.assertEqual(counts[0], Counter())
        self.assertEqual(mbl.repeat_counts(counts, target=2)[0], 1)

    def test_all_images_empty(self):
        self.assertEqual(mbl.repeat_counts(counts_of([[], [], []])), [1, 1, 1])
        self.assertEqual(mbl.repeat_counts([]), [])

    def test_missing_label_file_raises(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_dataset(root, {"a": None})
            with self.assertRaises(FileNotFoundError):
                mbl.image_counts(root, "a")

    def test_single_class_is_unchanged(self):
        repeats = mbl.repeat_counts(counts_of([[0], [0, 0], [0] * 5]))
        self.assertEqual(repeats, [1, 1, 1])

    def test_default_never_drops_rows(self):
        spec = [[0]] * 400 + [[1]] * 4 + [[2]] * 1 + [[]] * 3 + [[0, 1]] * 7
        for seed in range(5):
            repeats = mbl.repeat_counts(counts_of(spec), seed=seed)
            self.assertGreaterEqual(min(repeats), 1)
            self.assertGreaterEqual(sum(repeats), len(spec))     # total rows >= original list rows

    def test_extreme_long_tail_hits_cap_and_head_is_downsampled_only_on_request(self):
        spec = [[0]] * 400 + [[1]] * 4 + [[2]] * 1
        default = mbl.repeat_counts(counts_of(spec), target=40, max_repeat=5)
        self.assertEqual(default[:400], [1] * 400)               # head untouched by default
        thinned = mbl.repeat_counts(counts_of(spec), target=40, max_repeat=5, downsample=True)
        self.assertTrue(all(r == 5 for r in thinned[400:404]))   # 40/4=10 -> capped at 5
        self.assertEqual(thinned[404], 5)                        # 40/1=40 -> capped
        self.assertAlmostEqual(sum(thinned[:400]), 40, delta=20)  # 400 images thinned to about target

    def test_class_with_single_instance_is_repeated_not_dropped(self):
        spec = [[0]] * 50 + [[1]]
        for seed in range(5):
            self.assertGreaterEqual(mbl.repeat_counts(counts_of(spec), target=10, max_repeat=3, seed=seed)[-1], 3)

    def test_rare_class_image_overrides_head_class(self):
        repeats = mbl.repeat_counts(counts_of([[0]] * 100 + [[0, 1]]), target=10, max_repeat=4)
        self.assertEqual(repeats[-1], 4)

    def test_deterministic_for_seed_and_varies_with_it(self):
        counts = counts_of([[0]] * 200 + [[1]] * 20)
        kwargs = {"downsample": True}
        self.assertEqual(mbl.repeat_counts(counts, seed=3, **kwargs), mbl.repeat_counts(counts, seed=3, **kwargs))
        self.assertNotEqual(mbl.repeat_counts(counts, seed=1, **kwargs), mbl.repeat_counts(counts, seed=2, **kwargs))

    def test_balancing_narrows_the_class_ratio(self):
        counts = counts_of([[0]] * 300 + [[1]] * 30 + [[2]] * 6)
        before = mbl.class_totals(counts)
        after = mbl.resulting_totals(counts, mbl.repeat_counts(counts, max_repeat=10))
        self.assertLess(max(after.values()) / min(after.values()), max(before.values()) / min(before.values()))

    def test_invalid_max_repeat(self):
        with self.assertRaises(ValueError):
            mbl.repeat_counts(counts_of([[0]]), max_repeat=0)

    def test_cli_output_matches_make_rfs_list_row_format(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_dataset(root, {"a": [0] * 3, "b": [1], "c": []})
            train = root / "train.txt"
            train.write_text("D:\\datasets\\Train2000\\visible\\a.png\nD:\\datasets\\Train2000\\visible\\b.png\n"
                             "D:\\datasets\\Train2000\\visible\\c.png\n", encoding="utf-8")
            out = root / "out.txt"
            done = subprocess.run([sys.executable, "-I", str(TOOLS / "make_balanced_list.py"), "--dataset", str(root),
                                   "--train-list", str(train), "--target", "3", "--max-repeat", "2",
                                   "--output", str(out)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            rows = out.read_text(encoding="utf-8").splitlines()
        self.assertEqual(rows.count("D:\\datasets\\Train2000\\visible\\b.png"), 2)
        self.assertEqual(rows.count("D:\\datasets\\Train2000\\visible\\c.png"), 1)  # empty -> once


def fake_score(m, ap50, ap75, ap90, ap95):
    return {"mAP50-95": m, "mAP50": ap50, "AP75": ap75, "by_iou": {"0.90": ap90, "0.95": ap95}}


class SummarizeTests(unittest.TestCase):
    def build(self, root):
        (root / "logs").mkdir()
        for scale, m, sec, vram in [(1024, 0.42, 100.0, 9000), (1152, 0.43, 130.0, 11000)]:
            (root / f"imgsz_{scale}").mkdir()
            (root / f"imgsz_{scale}" / "score.json").write_text(json.dumps(fake_score(m, 0.68, 0.44, 0.12, 0.03)))
            (root / f"imgsz_{scale}" / "comparison.json").write_text(json.dumps({"inference_seconds": sec}))
            (root / "logs" / f"imgsz_{scale}.exit_code").write_text("0\n")
            (root / "logs" / f"imgsz_{scale}.vram_peak_mib").write_text(f"{vram}\n")
        (root / "logs" / "imgsz_1536.exit_code").write_text("1\n")   # failed scale: no score, no vram

    def test_table_with_failed_scale_and_sorted_numerically(self):
        with TemporaryDirectory() as tmp:
            self.build(Path(tmp))
            rows = ss.collect(Path(tmp))
            text = ss.table(rows)
        self.assertEqual([r["scale"] for r in rows], [1024, 1152, 1536])
        lines = text.splitlines()
        self.assertIn("| 1024 | 0 | 42.0000 | +0.0000 |", lines[2])
        self.assertIn("| 1152 | 0 | 43.0000 | +1.0000 |", lines[3])
        self.assertIn("| 1536 | 1 | - | - | - | - | - | - | - | - |", lines[4])
        self.assertTrue(lines[3].endswith("| 130.0 | 11000 |"))

    def test_missing_vram_shows_dash(self):
        with TemporaryDirectory() as tmp:
            self.build(Path(tmp))
            (Path(tmp) / "logs" / "imgsz_1024.vram_peak_mib").unlink()
            self.assertTrue(ss.table(ss.collect(Path(tmp))).splitlines()[2].endswith("| 100.0 | - |"))


@unittest.skipUnless(shutil.which("bash"), "bash required")
class SweepScriptTests(unittest.TestCase):
    STUB = """#!/usr/bin/env bash
while [ $# -gt 0 ]; do case "$1" in --output) out="$2";; --model) model="$2";; esac; shift; done
scale="${model##*:}"
echo "stub $model"
[ "$scale" = "1536" ] && { echo "CUDA out of memory" >&2; exit 3; }
mkdir -p "$out"
echo '{"mAP50-95": 0.4, "mAP50": 0.6, "AP75": 0.4, "by_iou": {"0.90": 0.1, "0.95": 0.02}}' > "$out/score.json"
echo '{"inference_seconds": 12.5}' > "$out/comparison.json"
"""

    def run_script(self, root, *extra_env_args, scales="1024 1536"):
        stub = root / "stub.sh"
        stub.write_text(self.STUB, newline="\n")
        ckpt = root / "best.pt"
        ckpt.write_bytes(b"x")
        env = {**__import__("os").environ, "PYTHON": stub.as_posix(), "BASELINE_RESULTS": str(root), "SCALES": scales,
               "DEVICE": "cpu"}
        return subprocess.run(["bash", str(TOOLS / "e05_scale_sweep.sh"), ckpt.as_posix(), (root / "out").as_posix()],
                              capture_output=True, text=True, env=env)

    def test_sweep_continues_after_failure_and_records_exit_codes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            done = self.run_script(root)
            logs = root / "out" / "logs"
            self.assertEqual(done.returncode, 3, done.stdout + done.stderr)   # worst exit code
            self.assertEqual((logs / "imgsz_1024.exit_code").read_text().strip(), "0")
            self.assertEqual((logs / "imgsz_1536.exit_code").read_text().strip(), "3")
            self.assertEqual((logs / "sweep_exit_code.txt").read_text().strip(), "3")
            self.assertIn("CUDA out of memory", (logs / "imgsz_1536.stderr.log").read_text())
            self.assertIn("stub", (logs / "imgsz_1024.stdout.log").read_text())
            self.assertNotIn("CUDA out of memory", done.stdout + done.stderr)   # workload output stays in the logs
            table = ss.table(ss.collect(root / "out"))
        self.assertIn("| 1024 | 0 | 40.0000 |", table)

    def test_refuses_to_overwrite_existing_scale_dir(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "out" / "imgsz_1024").mkdir(parents=True)
            done = self.run_script(root)
            self.assertEqual(done.returncode, 1)
            self.assertIn("refusing to overwrite", done.stderr)


if __name__ == "__main__":
    unittest.main()
