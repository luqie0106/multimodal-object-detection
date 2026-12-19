"""No model, deployment, GPU or queue writes."""
import unittest
from unittest.mock import patch
import native as n

class Cases(unittest.TestCase):
    def test_clock(self):
        t=n.ABS_STOP-n.REMAINING_GPU_S-n.DRAIN
        self.assertTrue(n.enough_wall(t-0.01))
        self.assertFalse(n.enough_wall(t+0.01))
        self.assertAlmostEqual(n.REMAINING_GPU_S+n.PARENT_GPU_S,3900)
    def test_wrong_approval(self):
        with patch.object(n,'bind',return_value=dict(authorization=n.OLD_APPROVAL,scope='ONE_W_IMPORT_RETRY',
              task_id=n.TASK,queue208_sha256=n.Q208_SHA,prior_gpu_lock_s=n.PARENT_GPU_S)):
            with self.assertRaises(RuntimeError):
                n.approval('0'*64)
    def test_stale_retry_id(self):
        q={'tasks':[{'spec':{'id':n.OLD_TASK}},{'spec':{'id':n.OLD_HOLD}}]}
        with patch.object(n,'native_comparator',return_value=(None,None)):
            with self.assertRaises(RuntimeError):
                n.prior_w(q)

if __name__=='__main__':unittest.main()
