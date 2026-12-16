"""Mock FIFO ordering and safe-lock contracts; no detectors, datasets or CUDA."""
import fcntl
import os
from pathlib import Path
import tempfile
import unittest
import queue_ph as g

def row(ident,status,pid=None,marker=None):
    return dict(spec=dict(id=ident,marker=marker),status=status,pid=pid)

class FIFOContract(unittest.TestCase):
    def setUp(self):
        self.previous=row('preceding','done')
        self.ours=row(g.ID,'running',123,marker='agreed-wrapper')
        self.successors=[row(g.DENSE,'queued'),row(g.RF,'queued')]

    def allowed(self, rows,expected=None):
        return g.ordered_guard(rows,expected_pid=123,
                               expected_spec=self.ours['spec'] if expected is None else expected)

    def test_predecessor_incomplete_rejected(self):
        with self.assertRaisesRegex(AssertionError,'earlier task'):
            self.allowed([row('preceding','queued'),self.ours,*self.successors])

    def test_wrong_or_missing_self_rejected(self):
        with self.assertRaisesRegex(AssertionError,'missing'):
            self.allowed([self.previous,*self.successors])
        with self.assertRaisesRegex(AssertionError,'state/PID'):
            self.allowed([self.previous,row(g.ID,'running',124),*self.successors])
        with self.assertRaisesRegex(AssertionError,'launch identity'):
            self.allowed([self.previous,self.ours,*self.successors],expected={'id':g.ID,'marker':'wrong'})

    def test_queued_successors_allowed_in_frozen_order(self):
        self.allowed([self.previous,self.ours,*self.successors])
        with self.assertRaisesRegex(AssertionError,'RF must follow'):
            self.allowed([self.previous,self.ours,*reversed(self.successors)])

    def test_other_running_rejected(self):
        with self.assertRaisesRegex(AssertionError,'another FIFO task'):
            self.allowed([self.previous,self.ours,row('other','running',124)])

    def test_lock_free_and_held(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'test-gpu.lock'
            p.touch()
            g.gpu_lock_free(p)
            with p.open('r+b') as owner:
                fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError,'shared GPU lock is held'):
                    g.gpu_lock_free(p)
            g.gpu_lock_free(p)

if __name__=='__main__':
    unittest.main(verbosity=2)
