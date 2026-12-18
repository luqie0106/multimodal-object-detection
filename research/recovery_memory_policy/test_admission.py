from admission import *
import unittest
class Policy(unittest.TestCase):
    def setUp(self):
        self.s=dict(available=13*G,swap_total=11*G,swap_free=10*G,some=0,full=0,
                    sidecar_memory_tail=0,sidecar_swap_tail=0)
        self.l=dict(memory_limit=10*G,swap_limit=4*G,minimum_memory=8*G)
    def test_unchanged_safety(self):
        p=plan(self.s,**self.l)
        self.assertEqual(p,dict(memory_max=10*G,memory_high=9*G,swap_max=G))
        self.assertEqual(plan(self.s,**self.l,requested_swap=4*G)['swap_max'],4*G)
        self.assertIsNone(plan(dict(self.s,available=10*G),**self.l))
        self.assertIsNone(plan(dict(self.s,some=1.01),**self.l))
        self.assertIsNone(plan(dict(self.s,full=1.0),**self.l))
        self.assertIsNone(plan(dict(self.s,sidecar_memory_tail=3*G),**self.l))
    def test_do_not_inflate_signed_contract(self):
        self.assertEqual(plan(self.s,**dict(self.l,memory_limit=9*G,swap_limit=0))['swap_max'],0)
        self.assertEqual(plan(self.s,**dict(self.l,memory_limit=9*G))['memory_max'],9*G)
        with self.assertRaises(ValueError):plan(self.s,**dict(self.l,swap_limit=5*G))
    def test_physical_and_aggregate_swap(self):
        self.assertEqual(plan(dict(self.s,swap_free=3*G),**self.l)['swap_max'],G)
        self.assertEqual(plan(dict(self.s,swap_total=2*G,swap_free=2*G),**self.l)['swap_max'],0)
        self.assertEqual(plan(dict(self.s,sidecar_swap_tail=3*G),**self.l)['swap_max'],G)
    def test_rate(self):
        self.assertFalse(thrash((0,0)))
        self.assertTrue(thrash((12,0)))
        self.assertTrue(thrash((4,12)))
        self.assertTrue(thrash((0,24)))
    def test_runtime_precedes_cuda_verdict(self):
        import admission
        from unittest.mock import patch
        events=[]
        pressure=dict(available=2*G+M,full=1.2,pswpin=0,pswpout=0)
        with patch.object(admission,'snapshot',side_effect=[dict(pressure,t=i*5.) for i in range(1,5)]):
            g=RuntimeGuard(events.append,interval=0)
            for _ in range(3):g.check()
            with self.assertRaises(HostPressure):g.check()
        self.assertEqual(events[-1]['event'],'ENGINEERING_STOP_HOST_RUNTIME_PRESSURE')
    def test_exclusive_lease(self):
        with one_recovery_lease():
            with self.assertRaises(HostPressure):
                with one_recovery_lease(): pass
if __name__=='__main__': unittest.main(verbosity=2)
