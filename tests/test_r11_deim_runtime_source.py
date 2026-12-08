from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace, ModuleType
import sys
import unittest
from unittest.mock import patch

import r11_deim as runtime
import r11_deim_setup as setup


class RuntimeSourceTests(unittest.TestCase):
    def test_runtime_reuses_zip_validator_before_engine_import(self):
        with TemporaryDirectory() as directory:
            upstream = Path(directory)
            engine = ModuleType('engine')
            engine.__file__ = str(upstream / 'engine/__init__.py')
            args = SimpleNamespace(profile='L-1024-b2', upstream=upstream)
            with patch.object(runtime, 'UPSTREAM', upstream), patch.object(setup, 'prepare_source') as validate, patch.dict(sys.modules, engine=engine), patch('r12_deim_transforms.install') as install:
                original = list(sys.path)
                try:
                    plan, profile = runtime.runtime(args)
                    validate.assert_called_once_with(plan)
                    install.assert_called_once_with()
                    self.assertEqual(profile['scale'], 'L')
                finally:
                    sys.path[:] = original

    def test_integrity_failure_stops_before_import(self):
        with TemporaryDirectory() as directory:
            upstream = Path(directory)
            args = SimpleNamespace(profile='L-1024-b2', upstream=upstream)
            with patch.object(runtime, 'UPSTREAM', upstream), patch.object(setup, 'prepare_source', side_effect=ValueError('Existing DEIM source differs')):
                before = list(sys.path)
                with self.assertRaisesRegex(ValueError, 'source differs'):
                    runtime.runtime(args)
                self.assertEqual(sys.path, before)

    def test_missing_source_is_not_extracted_by_runtime(self):
        with TemporaryDirectory() as directory:
            upstream = Path(directory) / 'absent'
            with patch.object(runtime, 'UPSTREAM', upstream), patch.object(setup, 'prepare_source') as validate:
                with self.assertRaisesRegex(ValueError, 'from Setup'):
                    runtime.runtime(SimpleNamespace(profile='L-1024-b2', upstream=upstream))
                validate.assert_not_called()


if __name__ == '__main__': unittest.main()
