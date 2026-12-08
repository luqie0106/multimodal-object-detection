import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import r8_e1


class R8E1EntrypointTests(unittest.TestCase):
    def run_candidate(self, candidate, seed):
        original_argv = sys.argv
        captured = {}
        def observe(*args, **kwargs):
            captured["argv"] = list(sys.argv)
            captured["kwargs"] = kwargs
        with patch.object(r8_e1.runpy, "run_path", side_effect=observe):
            r8_e1.main(["--experiment", candidate, "--run-name", "run-x", "--stop-file", "stop", "--resume"])
        self.assertIs(sys.argv, original_argv)
        self.assertEqual(captured["kwargs"]["run_name"], "__main__")
        argv = captured["argv"]
        self.assertIn("--seed", argv)
        self.assertEqual(argv[argv.index("--seed") + 1], str(seed))
        self.assertIn("--imgsz", argv)
        self.assertEqual(argv[argv.index("--imgsz") + 1], "1024")
        self.assertIn("--batch", argv)
        self.assertEqual(argv[argv.index("--batch") + 1], "4")
        self.assertIn("--resume", argv)
        self.assertIn("--fixed-adamw", argv)
        self.assertIn("--full", argv)

    def test_r0_identity(self):
        self.run_candidate("R0-full", 0)

    def test_b2long_identity(self):
        self.run_candidate("B2Long-full", 1)

    def test_rejects_unknown_candidate(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            r8_e1.main(["--experiment", "other", "--run-name", "x", "--stop-file", "s"])

    def test_rejects_recipe_overrides(self):
        for option in ("--seed", "--imgsz", "--batch", "--epochs", "--weights", "--anything", "--int"):
            with self.subTest(option=option), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                r8_e1.main(["--experiment", "R0-full", "--run-name", "x", "--stop-file", "s", option, "99"])

    def test_only_smoke_epoch_interrupts_are_valid(self):
        for epoch in ("0", "3", "150"):
            with self.subTest(epoch=epoch), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                r8_e1.main(["--experiment", "R0-full", "--run-name", "x", "--stop-file", "s",
                            "--interrupt-after-epoch", epoch])

    def test_allows_inspection_and_forwards_only_control_flags(self):
        original_argv = sys.argv
        captured = {}
        def observe(*args, **kwargs):
            captured["argv"] = list(sys.argv)
        with patch.object(r8_e1.runpy, "run_path", side_effect=observe):
            r8_e1.main(["--experiment", "R0-full", "--run-name", "x", "--stop-file", "s", "--inspect-checkpoint"])
        self.assertIn("--inspect-checkpoint", captured["argv"])
        self.assertNotIn("--resume", captured["argv"])
        self.assertIs(sys.argv, original_argv)

    def test_smoke_phase_two_cli_resumes_and_interrupts_after_epoch_two(self):
        original_argv = sys.argv
        cli_argv = ["r8_e1.py", "--experiment", "R0-full", "--run-name", "smoke-run",
                    "--stop-file", "stop", "--resume", "--interrupt-after-epoch", "2"]
        captured = {}
        def observe(*args, **kwargs):
            captured["argv"] = list(sys.argv)
        try:
            sys.argv = cli_argv
            with patch.object(r8_e1.runpy, "run_path", side_effect=observe):
                r8_e1.main()
            self.assertIs(sys.argv, cli_argv)
        finally:
            sys.argv = original_argv
        self.assertIn("--resume", captured["argv"])
        self.assertEqual(captured["argv"][captured["argv"].index("--interrupt-after-epoch") + 1], "2")


if __name__ == "__main__":
    unittest.main()
