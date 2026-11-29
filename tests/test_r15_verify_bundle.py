"""Portable bundle acceptance keeps all file and legacy snapshot hashes strict."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from r15_verify_bundle import verify


def record(data):
    return {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


class BundleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'best').mkdir()
        self.payload = b'acceptance fixture'
        (self.root / 'best/acceptance.json').write_bytes(self.payload)
        (self.root / 'exit_code.txt').write_text('0')

    def manifest(self, files, state='completed'):
        data = json.dumps({'state': state, 'config': {'id': 'rf-large-1400'}, 'files': files}).encode('utf-8-sig')
        (self.root / 'artifact_index.json').write_bytes(data)
        return data

    def test_posix_windows_mixed_and_duplicate_paths(self):
        for names in [('best/acceptance.json',), ('best\\acceptance.json',),
                      ('best/acceptance.json', 'best\\acceptance.json')]:
            with self.subTest(names=names):
                original = self.manifest({name: record(self.payload) for name in names})
                result = verify(self.root)
                self.assertTrue(result['verified'])
                self.assertEqual(result['files'], 1)
                self.assertEqual(result['manifest_entries'], len(names))
                self.assertEqual(result['bytes'], len(self.payload))
                self.assertEqual((self.root / 'artifact_index.json').read_bytes(), original)

    def test_missing_file_is_rejected(self):
        self.manifest({'best\\missing.json': record(self.payload)})
        with self.assertRaises(FileNotFoundError): verify(self.root)

    def test_size_and_same_size_hash_corruption_are_rejected(self):
        self.manifest({'best\\acceptance.json': record(self.payload)})
        for corrupt, message in [(b'short', 'Size differs'), (b'X' * len(self.payload), 'SHA256 differs')]:
            with self.subTest(message=message):
                (self.root / 'best/acceptance.json').write_bytes(corrupt)
                with self.assertRaisesRegex(ValueError, message): verify(self.root)

    def test_conflicting_aliases_are_not_silently_overwritten(self):
        for names in [('best/acceptance.json', 'best\\acceptance.json'),
                      ('best\\acceptance.json', 'best/acceptance.json')]:
            self.manifest({names[0]: record(self.payload), names[1]: record(b'X' * len(self.payload))})
            with self.assertRaisesRegex(ValueError, 'SHA256 differs'): verify(self.root)

    def test_nonrelative_and_escaping_paths_are_rejected(self):
        for name in ['../outside', '..\\outside', '/outside', '\\outside', 'C:\\outside',
                     'C:outside', '\\\\host\\share\\outside', 'best/../../outside']:
            with self.subTest(name=name):
                self.manifest({name: record(self.payload)})
                with self.assertRaisesRegex(ValueError, 'not bundle-relative'): verify(self.root)

    def test_symlink_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as other:
            outside = Path(other) / 'outside'; outside.write_bytes(self.payload)
            (self.root / 'link').symlink_to(outside)
            self.manifest({'link': record(self.payload)})
            with self.assertRaisesRegex(ValueError, 'escapes bundle'): verify(self.root)

    def test_unsuccessful_stage_is_rejected(self):
        self.manifest({}, state='running')
        with self.assertRaisesRegex(ValueError, 'not successfully completed'): verify(self.root)
        self.manifest({})
        (self.root / 'exit_code.txt').write_text('1')
        with self.assertRaisesRegex(ValueError, 'not successfully completed'): verify(self.root)

    def test_old_and_final_stages_hashes_are_both_verified(self):
        (self.root / 'evidence').mkdir()
        stage = {'success': True, 'code': 0, 'logs': 'logs/example', 'cleanup': True}
        label = 'rf-large-1400-deliver'
        def encode(value):
            return (json.dumps(value, indent=2) + '\n').replace('\n', '\r\n').encode()
        for keys in [(label, 'train', 'score'), ('train', label, 'score'), ('train', 'score', label)]:
            with self.subTest(keys=keys):
                final = encode({key: stage for key in keys})
                previous = encode({key: stage for key in keys if key != label})
                (self.root / 'evidence/stages.json').write_bytes(final)
                original = self.manifest({'evidence\\stages.json': record(previous),
                                          'evidence/stages.json': record(final)})
                result = verify(self.root)
                self.assertEqual(result['files'], 1)
                self.assertEqual(result['manifest_entries'], 2)
                self.assertEqual(result['legacy_snapshots_verified'][0]['previous'], record(previous))
                self.assertEqual((self.root / 'artifact_index.json').read_bytes(), original)
                # Neither a false old hash nor a false final hash may be accepted.
                for files in [
                    {'evidence\\stages.json': record(b'bad old'), 'evidence/stages.json': record(final)},
                    {'evidence\\stages.json': record(previous), 'evidence/stages.json': record(b'bad final')},
                    {'evidence\\stages.json': record(previous)},
                ]:
                    self.manifest(files)
                    with self.assertRaises(ValueError): verify(self.root)


if __name__ == '__main__': unittest.main()
