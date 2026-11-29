"""Delivery manifests must remain independently verifiable after terminal state writes."""
import json
from pathlib import Path, PureWindowsPath
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import r15_artifacts
from r15_verify_bundle import verify


class WindowsRelativePath(type(Path())):
    """Use real local files but emulate Windows manifest-relative path objects."""
    def relative_to(self, other):
        return PureWindowsPath(super().relative_to(other).as_posix())


class DeliveryTest(unittest.TestCase):
    def test_windows_producer_writes_portable_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); stage = WindowsRelativePath(root / 'stage'); stage.mkdir()
            (stage / 'best').mkdir(); (stage / 'best/acceptance.json').write_text('{}')
            run = root / 'runs/rgbdt/example'; run.mkdir(parents=True)
            cfg = root / 'config.json'; cfg.write_text('{"id":"rf-large-1400"}')
            with patch.object(r15_artifacts, 'Path', return_value=root / 'runs/rgbdt'):
                r15_artifacts.deliver(SimpleNamespace(config=cfg, name='example', output=stage))
            index = json.loads((stage / 'artifact_index.json').read_bytes())
            self.assertEqual(set(index['files']), {'best/acceptance.json'})
            (stage / 'exit_code.txt').write_text('0')
            self.assertTrue(verify(stage)['verified'])

    def test_stage_delivery_contains_source_logs_and_stable_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); job = root / 'job'; stage = job / 'rf-large-1400'
            run = root / 'runs/rgbdt/example'; run.mkdir(parents=True)
            (run / 'last.ckpt').write_bytes(b'checkpoint-fixture')
            (run / 'metrics.csv').write_text('epoch,loss\n99,1\n')
            stage.mkdir(parents=True)
            (job / 'source').mkdir(); (job / 'source/runtime.py').write_text('pass\n')
            log = job / 'logs/rf-large-1400-train-01'; log.mkdir(parents=True)
            (log / 'stdout.log').write_text('complete\n'); (log / 'stderr.log').write_text('')
            (log / 'exit_code.txt').write_text('0')
            (stage / 'status.json').write_text('{"state":"failed"}')
            cfg = root / 'config.json'; cfg.write_text(json.dumps({'id':'rf-large-1400', 'training_images':1400}))
            real_path = Path
            def local_path(value):
                return root / value if value == 'runs/rgbdt' else real_path(value)
            with patch.object(r15_artifacts, 'Path', side_effect=local_path):
                r15_artifacts.deliver(SimpleNamespace(config=cfg, name='example', output=stage))
            index = json.loads((stage / 'artifact_index.json').read_bytes())
            (stage / 'status.json').write_text('{"state":"completed"}')
            self.assertIn('evidence/source/runtime.py', index['files'])
            self.assertIn('evidence/logs/rf-large-1400-train-01/exit_code.txt', index['files'])
            self.assertNotIn('status.json', index['files'])
            for name, rec in index['files'].items():
                self.assertEqual(r15_artifacts.digest(stage / name), rec['sha256'])
            self.assertTrue((stage / 'checkpoints/last.ckpt').samefile(run / 'last.ckpt'))


if __name__ == '__main__': unittest.main()
