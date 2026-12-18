"""CPU-only fake device: warnings do not suppress real fault classes."""
from memory_evidence import THRESHOLD,classification,snapshot

class FakeOOM(RuntimeError): pass
class Normal:
    def memory_allocated(self):return 6<<30
    def memory_reserved(self): return 7<<30
    def max_memory_allocated(self):return 7<<30
    def max_memory_reserved(self):return THRESHOLD-1
class Warn(Normal):
    def max_memory_reserved(self):return THRESHOLD+1
class Broken(Normal):
    def max_memory_reserved(self):raise FakeOOM('true driver/allocator failure injected into CPU mock')
assert not snapshot(Normal())['reserved_warning']
assert snapshot(Warn())['reserved_warning']
try:snapshot(Broken())
except FakeOOM as e:assert classification(e,FakeOOM)=='CUDA_ALLOCATOR_OOM'
else:raise AssertionError('telemetry swallowed an allocator exception')
assert classification(RuntimeError('CUDA error: an illegal memory access was encountered'),FakeOOM)=='CUDA_OR_DRIVER_FATAL'
assert classification(ValueError('old checkpoint mismatched'),FakeOOM)=='ENGINEERING_STOP'
print('PASS_TELEMETRY_WARN_ONLY_AND_OOM_FATAL_PROPAGATES; CPU ONLY')
