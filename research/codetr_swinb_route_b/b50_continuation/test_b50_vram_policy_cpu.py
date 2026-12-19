import contextlib
from io import StringIO
import json
from types import SimpleNamespace
import unittest

from b50_vram_policy import HARD, SOFT, MemoryPolicy

LIMIT=7892002406
G=1<<30

class FakeCuda:
    def __init__(self):
        self.calls=[];self.peak=LIMIT-1;self.error=None
    def get_device_properties(self,idx):return SimpleNamespace(total_memory=8*G)
    def set_per_process_memory_fraction(self,x):self.calls.append(x)
    def max_memory_reserved(self):
        if self.error is not None:raise self.error
        return self.peak
    def memory_allocated(self):return 5*G
    def memory_reserved(self):return self.peak
    def mem_get_info(self,idx):return 100*1024**2,8*G

class PolicyTests(unittest.TestCase):
    def test_legacy_default_keeps_hard_ceiling(self):
        c=FakeCuda(); x=MemoryPolicy(c,'fit',LIMIT,{})
        self.assertEqual(c.calls,[LIMIT/(8*G)])
        self.assertEqual(x.check(),LIMIT-1)
        c.peak=LIMIT+4096
        with self.assertRaisesRegex(TimeoutError,'segment resource stop'):x.check()

    def test_optional_needs_new_confirmation_and_no_implicit_hard_change(self):
        for permit in ({'reserved_mode':SOFT},
              {'reserved_mode':SOFT,'owner_approval':'Sentinel_'+'1'*32,'reserved_mode_owner_confirmation':'Sentinel_'+'1'*32},
              {'reserved_mode':HARD,'reserved_mode_owner_confirmation':'Sentinel_'+'2'*32}):
            with self.assertRaises((ValueError,PermissionError)):MemoryPolicy(FakeCuda(),'fit',LIMIT,permit)

    def test_soft_logs_one_with_driver_and_pytorch_separate_and_does_not_cap(self):
        c=FakeCuda();p=dict(reserved_mode=SOFT,owner_approval='Sentinel_'+'1'*32,
                            reserved_mode_owner_confirmation='Sentinel_'+'2'*32)
        x=MemoryPolicy(c,'H600_forward',LIMIT,p)
        self.assertEqual(c.calls,[])
        c.peak=LIMIT+1048576
        o=StringIO()
        with contextlib.redirect_stdout(o):
            self.assertEqual(x.check(),c.peak)
            self.assertEqual(x.check(),c.peak)
        d=json.loads(o.getvalue())
        self.assertEqual(d['allocated'],5*G)
        self.assertEqual(d['device_driver_used'],8*G-100*1024**2)
        self.assertEqual(d['reserved_peak'],c.peak)
        self.assertIn('NOT_OOM',d['event'])

    def test_real_runtime_failure_never_swallowed(self):
        c=FakeCuda();p=dict(reserved_mode=SOFT,reserved_mode_owner_confirmation='Sentinel_'+'2'*32)
        x=MemoryPolicy(c,'H600_forward',LIMIT,p)
        c.error=RuntimeError('real-runtime failure injected at caller boundary')
        with self.assertRaisesRegex(RuntimeError,'real-runtime'):x.check()

if __name__=='__main__':unittest.main()
