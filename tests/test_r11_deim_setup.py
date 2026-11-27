import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import r11_deim_setup as setup


class SourceZipTests(unittest.TestCase):
    def fixture(self, root):
        archive = root / f'DEIM-{setup.SOURCE_COMMIT}.zip'
        with ZipFile(archive, 'w') as z:
            z.writestr(f'DEIM-{setup.SOURCE_COMMIT}/requirements.txt', 'torch>=2.0.1\n')
            z.writestr(f'DEIM-{setup.SOURCE_COMMIT}/engine/__init__.py', '# official fixture\n')
        return hashlib.sha256(archive.read_bytes()).hexdigest()

    def test_extract_reuse_and_reject_modified_source_without_git(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sha = self.fixture(root)
            upstream = root / 'external/DEIM'
            with patch.multiple(setup, ROOT=root, UPSTREAM=upstream, SOURCE_SHA256=sha), patch.object(setup.subprocess, 'run', side_effect=AssertionError('Git must not run')):
                record = setup.prepare_source({'commit': setup.SOURCE_COMMIT})
                self.assertEqual(record['sha256'], sha)
                self.assertEqual((upstream / 'requirements.txt').read_text(), 'torch>=2.0.1\n')
                self.assertEqual(setup.prepare_source({'commit': setup.SOURCE_COMMIT}), record)
                (upstream / 'requirements.txt').write_text('changed')
                with self.assertRaisesRegex(ValueError, 'Existing DEIM source differs'):
                    setup.prepare_source({'commit': setup.SOURCE_COMMIT})
                self.assertEqual((upstream / 'requirements.txt').read_text(), 'changed')

    def test_hash_mismatch_never_extracts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            upstream = root / 'external/DEIM'
            with patch.multiple(setup, ROOT=root, UPSTREAM=upstream, SOURCE_SHA256='0'*64):
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    setup.prepare_source({'commit': setup.SOURCE_COMMIT})
            self.assertFalse(upstream.exists())

    def test_changed_recipe_commit_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Recipe commit'):
            setup.prepare_source({'commit': 'different'})


if __name__ == '__main__':
    unittest.main()
