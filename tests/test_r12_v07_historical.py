"""Regression against the actual V06 production material, not synthetic manifests."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import r10_joint_submission as base
import r12_v07_submission as app
from make_results_zip import check_archive

V06=Path('runs/val/mmd-r10-rtdetr-full-jobs/job-20261127-082551/F3-RTfull')


class HistoricalProductionTests(unittest.TestCase):
    def test_actual_v06_sources_ids_and_all1000_archive_entries(self):
        actual=base.historical_sources(V06,app.V06_PROJECT_SHA256)
        record=json.loads((V06/'submission_manifest.json').read_bytes())
        self.assertEqual(actual,record['code_sha256'])
        self.assertEqual(len(actual),6)
        self.assertEqual(record['rt_kind'],'full');self.assertEqual(record['policy'],base.POLICY)
        ids=json.loads((V06/'test_ids.json').read_bytes());stems=[Path(n).stem for n in ids]
        self.assertEqual(len(stems),1000);self.assertEqual(len(set(stems)),1000)
        self.assertEqual(base.digest(V06/'test_ids.json'),record['test_ids_sha256'])
        self.assertEqual(base.digest(V06/'results.zip'),record['archive_sha256'])
        rows=check_archive(V06/'results.zip',stems)
        self.assertEqual(sum(map(len,rows.values())),record['boxes'])
        # Development code differs, while the real historical source set remains valid.
        self.assertNotEqual(actual['r10_joint_submission.py'],base.digest(Path('r10_joint_submission.py')))

    def test_changed_external_history_manifest_is_rejected(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('project_version.zip','submission_manifest.json','test_ids.json'):
                shutil.copy2(V06/name,root/name)
            record=json.loads((root/'submission_manifest.json').read_bytes());record['policy']['rt_weight']=2
            (root/'submission_manifest.json').write_text(json.dumps(record),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'packaged/external submission manifests differ'):
                base.historical_sources(root,app.V06_PROJECT_SHA256)

    def test_changed_history_package_is_rejected_even_with_original_manifest(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);shutil.copy2(V06/'project_version.zip',root/'project_version.zip')
            with (root/'project_version.zip').open('ab') as out:out.write(b'changed')
            with self.assertRaisesRegex(ValueError,'package SHA256 differs'):
                base.historical_sources(root,app.V06_PROJECT_SHA256)


if __name__=='__main__':unittest.main()
