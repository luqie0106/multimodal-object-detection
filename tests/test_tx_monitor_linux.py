import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("tx_monitor_linux", Path(__file__).parents[1] / "tools/tx_monitor/linux.py")
monitor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)


class LinuxTelemetryTest(unittest.TestCase):
    def runner(self, command, **kwargs):
        if command[0] == "nvidia-smi":
            return "98, 70, 7120, 8151, 98.5\n"
        return "LoadState=loaded\nActiveState=" + self.active + "\nExecMainStatus=0\n"

    def test_unit_manager_and_lookup_failures(self):
        import subprocess
        with tempfile.TemporaryDirectory() as directory:
            for scope, prefix in (("user", ["systemctl", "--user"]), ("system", ["systemctl"])):
                calls = []
                def runner(command, **kwargs):
                    calls.append(command)
                    return "" if command[0] == "nvidia-smi" else "LoadState=not-found\nActiveState=inactive\n"
                sample = monitor.collect({"run_dir": directory, "unit_scope": scope}, runner)
                self.assertEqual(calls[-1][:len(prefix)], prefix)
                self.assertEqual(calls[-1][len(prefix)], "show")
                self.assertEqual(sample["status"], "unknown")
                self.assertEqual(sample["reason"], "unit_not_loaded")
            def failed(command, **kwargs):
                raise subprocess.CalledProcessError(1, command)
            self.assertEqual(monitor.collect({"run_dir": directory}, failed)["reason"], "unit_query_failed")
            with self.assertRaisesRegex(ValueError, "unit_scope"):
                monitor.collect({"run_dir": directory, "unit_scope": "invalid"}, runner)

    def test_paused_is_not_training_and_no_private_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "large-1024-04"
            formal = run / "formal"
            formal.mkdir(parents=True)
            (formal / "request.json").write_text(json.dumps({"steps": 6300, "gradient_accumulation_steps": 16}))
            (formal / "pause_complete.json").write_text('{"optimizer_steps":1614}')
            (formal / "updates.jsonl").write_text(json.dumps({"step":1614,"consumed_samples":25824,
                "adam_steps":[1614],"ema_updates":1614,"scheduler_step":1614,"loss":1.5})+'\n')
            self.active = "inactive"
            sample = monitor.collect({"run_dir":str(run)}, self.runner)
            self.assertEqual(sample["status"], "idle")
            self.assertEqual(sample["optimizer_steps"], 1614)
            self.assertNotIn("loss", sample)
            self.assertNotIn(directory, json.dumps(sample))
            self.assertLess(len(json.dumps(sample).encode()), 8192)
            self.active = "active"
            (run / "logs").mkdir()
            (run / "logs/current_stage.txt").write_text("export-final\n")
            sample = monitor.collect({"run_dir":str(run)}, self.runner)
            self.assertEqual(sample["status"], "inference")
            self.assertNotIn("eta_minutes", sample)

    def test_partial_and_bounded_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "updates.jsonl"
            path.write_text('x'*40000+'\n{"step":1615}\n{"step":')
            self.assertEqual(monitor.tail_rows(path), [{"step":1615}])


if __name__ == "__main__":
    unittest.main()
