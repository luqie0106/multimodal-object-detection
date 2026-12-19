from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json,unittest

import atomic_banks as a

def rows():
    return {'a':[SimpleNamespace(category=0,xywh=(.5,.4,.3,.2),confidence=.75)],'b':[]}

class SealedDeliveries(unittest.TestCase):
 def test_three_banks_and_independent_readback_then_tamper(self):
  with TemporaryDirectory() as f:
   d=Path(f)
   z={i:a.save_prediction(d/f's0-{i}.json.gz',rows(),('a','b')) for i in ('25','50','100')}
   proof=a.atomic_json(d/'prediction-seal.json',dict(outcome='C4_ALL_PREDICTION_BANKS_VERIFIED_BEFORE_SCORING',
     native_gpu_receipt_sha256='a'*64,ref_prediction_sha256='b'*64,banks=z))
   self.assertEqual(a.check_sealed_dir(d,native_gpu_sha='a'*64,ref_sha='b'*64,stems_count=2),proof['sha256'])
   q=d/'s0-50.json.gz';b=q.read_bytes();q.write_bytes(b[:-1]+bytes([b[-1]^1]))
   self.assertRaises(ValueError,a.check_sealed_dir,d,native_gpu_sha='a'*64,ref_sha='b'*64,stems_count=2)
 def test_never_overwrites_existing_and_refuses_missing_arms(self):
  with TemporaryDirectory() as f:
   d=Path(f);p=d/'s0-25.json.gz'
   a.save_prediction(p,rows(),('a','b'));sealed=p.read_bytes()
   self.assertRaises(FileExistsError,a.save_prediction,p,rows(),('a','b'))
   self.assertEqual(p.read_bytes(),sealed)
   self.assertFalse((d/'prediction-seal.json').exists())
   self.assertRaises(FileNotFoundError,a.check_sealed_dir,d,native_gpu_sha='a'*64,ref_sha='b'*64,stems_count=2)
 def test_prepublication_interrupt_preserves_private_pending_only(self):
  with TemporaryDirectory() as f:
   d=Path(f);p=d/'s0-25.json.gz'
   with patch.object(a,'_seal',side_effect=OSError('synthetic prepublication stop')):
    self.assertRaises(OSError,a.save_prediction,p,rows(),('a','b'))
   self.assertFalse(p.exists());self.assertTrue(a.temp_path(p).exists())
   self.assertFalse((d/'prediction-seal.json').exists())
 def test_reject_wrong_shape_before_writing(self):
  with TemporaryDirectory() as f:
   d=Path(f);p=d/'s0-25.json.gz'
   self.assertRaises(ValueError,a.save_prediction,p,rows(),('b','a'))
   self.assertFalse(p.exists());self.assertFalse(a.temp_path(p).exists())
if __name__=='__main__':unittest.main()
