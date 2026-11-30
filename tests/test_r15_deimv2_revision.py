"""The authorized r15_deimv2.py revision keeps the training-time run identity, and nothing else."""
import hashlib
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import r15_deimv2 as m

SCHEMA = 'mmd-r15-deimv2-revision-v1'


def sha(data):
    return hashlib.sha256(data).hexdigest()


class RunSourceDigest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.revision = self.root / 'revision.json'
        for name, patcher in (('ROOT', self.root), ('REVISION', self.revision)):
            p = patch.object(m, name, patcher)
            p.start()
            self.addCleanup(p.stop)
        (self.root / 'r15_deimv2.py').write_bytes(b'revised')
        (self.root / 'r11_deim.py').write_bytes(b'other')

    def write(self, **changes):
        record = {'schema': SCHEMA, 'files': {'r15_deimv2.py': {'old_sha256': 'a' * 64, 'new_sha256': sha(b'revised')}}}
        record.update(changes)
        self.revision.write_text(json.dumps(record))

    def test_revised_file_reports_training_time_hash(self):
        self.write()
        self.assertEqual(m.run_source_digest('r15_deimv2.py'), 'a' * 64)

    def test_any_other_content_is_its_own_identity(self):
        self.write()
        (self.root / 'r15_deimv2.py').write_bytes(b'tampered')
        self.assertEqual(m.run_source_digest('r15_deimv2.py'), sha(b'tampered'))

    def test_only_the_named_file_is_mapped(self):
        self.write()
        self.assertEqual(m.run_source_digest('r11_deim.py'), sha(b'other'))

    def test_no_record_or_wrong_schema_is_no_exemption(self):
        self.assertEqual(m.run_source_digest('r15_deimv2.py'), sha(b'revised'))
        self.write(schema='other')
        self.assertEqual(m.run_source_digest('r15_deimv2.py'), sha(b'revised'))


if __name__ == '__main__':
    unittest.main()
