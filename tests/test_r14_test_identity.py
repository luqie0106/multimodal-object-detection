"""CPU-only official-ID and historical-provenance rejection regression."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import r14_test_identity as identity


class TestIdentity(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / 'Test1000'
        self.ids = [f'visible/{i:06}.png' for i in range(1000)]
        files = {}
        for folder in ('visible', 'infrared', 'depth'):
            (self.dataset / folder).mkdir(parents=True)
            for name in self.ids:
                path = folder + '/' + Path(name).name
                (self.dataset / path).write_bytes(b'original')
                files[path] = {'bytes': 8, 'sha256': sha256(b'original').hexdigest()}
        self.record = {'schema': 'mmd-test1000-identity-v1', 'images_per_modality': 1000,
                       'official_visible_ids': self.ids, 'files': files,
                       'image_list_sha256': sha256(''.join(n+'\n' for n in self.ids).encode()).hexdigest()}
        self.path = self.root / 'identity.json'
        self.raw = json.dumps(self.record).encode()
        self.path.write_bytes(self.raw)
        self.pin = patch.object(identity, 'IDENTITY_SHA256', sha256(self.raw).hexdigest())
        self.pin.start()
        self.addCleanup(self.pin.stop)

    def test_zip_and_identity_ids_equal_without_zip_dependency(self):
        archive = self.root / 'official.zip'
        with ZipFile(archive, 'w') as z:
            for name in self.ids: z.writestr(name, b'original')
        with ZipFile(archive) as z: old = sorted(z.namelist())
        archive.unlink()
        record = identity.load(self.path, self.dataset)
        self.assertEqual(old, record['official_visible_ids'])
        self.assertEqual(identity.verify_payloads(record, self.dataset), 3000)

    def test_missing_and_extra_image_rejected(self):
        path = self.dataset / 'depth/000000.png'
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'file set'): identity.load(self.path, self.dataset)
        path.write_bytes(b'original')
        (self.dataset / 'depth/extra.png').write_bytes(b'original')
        with self.assertRaisesRegex(ValueError, 'file set'): identity.load(self.path, self.dataset)

    def test_identity_tamper_and_wrong_pin_rejected(self):
        self.path.write_bytes(self.raw + b' ')
        with self.assertRaisesRegex(ValueError, 'SHA256'): identity.load(self.path, self.dataset)
        self.path.write_bytes(self.raw)
        with patch.object(identity, 'IDENTITY_SHA256', '0'*64):
            with self.assertRaisesRegex(ValueError, 'SHA256'): identity.load(self.path, self.dataset)

    def test_duplicate_ids_rejected_even_if_record_pin_matches(self):
        self.record['official_visible_ids'][1] = self.record['official_visible_ids'][0]
        raw = json.dumps(self.record).encode(); self.path.write_bytes(raw)
        with patch.object(identity, 'IDENTITY_SHA256', sha256(raw).hexdigest()):
            with self.assertRaises(ValueError): identity.load(self.path, self.dataset)

    def test_same_size_payload_replacement_rejected(self):
        record = identity.load(self.path, self.dataset)
        (self.dataset / 'infrared/000000.png').write_bytes(b'replaced')
        with self.assertRaisesRegex(ValueError, 'payload SHA256'):
            identity.verify_payloads(record, self.dataset)

    def test_historical_package_tamper_rejected(self):
        package = self.root / identity.V08 / 'project_version.zip'
        package.parent.mkdir(parents=True)
        package.write_bytes(b'not the accepted archive')
        with patch.object(identity, 'ROOT', self.root):
            with self.assertRaisesRegex(ValueError, 'package SHA256'):
                identity.historical_f3_sha({'historical': {'v08_project_sha256': '0'*64}})

    def test_inference_and_fusion_functions_unchanged_from_sealed_source(self):
        root = Path(__file__).resolve().parents[1]
        package = root / 'runs/val/mmd-r14-v09-jobs/job-20261128-224548/V09/project_version.zip'
        if not package.exists(): self.skipTest('Sealed V09 package not present')
        with ZipFile(package) as z:
            prefix = z.namelist()[0].split('/')[0]
            old = ast.parse(z.read(prefix + '/r14_v09_submission.py'))
        new = ast.parse((root/'r14_v09_submission.py').read_bytes())
        for name in ('fused', 'rf_cache', 'rf_reference', 'recipe'):
            before = next(n for n in old.body if isinstance(n, ast.FunctionDef) and n.name == name)
            after = next(n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == name)
            self.assertEqual(ast.dump(before), ast.dump(after), name)


if __name__ == '__main__':
    unittest.main()
