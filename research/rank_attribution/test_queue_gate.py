import unittest
from queue_gate import available

def q(*states,manual=False,paused=None,system=None,fence=None):
    return dict(tasks=[dict(status=x,spec={'gpu':True}) for x in states],
        pause_policy=dict(manual=manual,system=system),paused=manual if paused is None else paused,release_fence=fence)

class Gate(unittest.TestCase):
    def test_quiet_gap_not_a_window(self):
        self.assertIsNone(available(q('done','queued')))
        self.assertIsNone(available(q('done','running')))
        self.assertIsNone(available(q('done','pending')))
    def test_true_owner_hold_or_drained_only(self):
        self.assertEqual(available(q('done','failed')),'native_queue_drained')
        self.assertEqual(available(q('done','queued',manual=True)),'existing_owner_manual_hold')
        self.assertIsNone(available(q('done','queued',manual=True,system='fence')))
        self.assertIsNone(available(q('done',fence={'id':'proof'})))
        self.assertIsNone(available(q('running',manual=True)))

if __name__=='__main__':unittest.main()
