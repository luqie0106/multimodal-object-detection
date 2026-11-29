import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import r18_control as control


class ApprovalAndSeal(unittest.TestCase):
    def test_unapproved_and_changed_source_rejected(self):
        with tempfile.TemporaryDirectory() as d, patch.object(control,'fingerprint',return_value={'x':'abc'}):
            path=Path(d)/'approval.json';control.template(path)
            with self.assertRaises(PermissionError):control.check_approval(path,'cascade_smoke')
            value=control.read(path);value.update(approved=True,approved_by_user='fixture',operations=['cascade_smoke'])
            control.write(path,value);control.check_approval(path,'cascade_smoke')
            with self.assertRaises(PermissionError):control.check_approval(path,'cascade_train')
            value['files']['x']='changed';control.write(path,value)
            with self.assertRaises(PermissionError):control.check_approval(path,'cascade_smoke')

    def test_post_seal_status_does_not_invalidate_snapshot_but_payload_does(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);control.write(folder/'stages.json',{'train':{'success':True}})
            (folder/'weight.bin').write_bytes(b'valid')
            control.seal(folder)
            control.write(folder/'stages.json',{'train':{'success':True},'seal':{'success':True}})
            control.write(folder/'status.json',{'state':'completed'})
            self.assertTrue(control.verify(folder)['verified'])
            (folder/'weight.bin').write_bytes(b'bad!!')
            with self.assertRaises(ValueError):control.verify(folder)

    def test_job_name_containing_seal_does_not_hide_payload(self):
        with tempfile.TemporaryDirectory(prefix='r18-seal-') as d:
            folder=Path(d);control.write(folder/'stages.json',{'train':{'success':True}})
            (folder/'payload').write_bytes(b'keep')
            control.seal(folder)
            self.assertIn('payload',control.read(folder/'artifact_index.json')['files'])

    def test_full_schedule_cannot_be_requested_with_smoke_endpoint(self):
        from types import SimpleNamespace
        from r18_cascade import fit
        with self.assertRaisesRegex(ValueError,'Smoke endpoints'):
            fit(SimpleNamespace(until_epoch=24))


if __name__=='__main__':unittest.main()
