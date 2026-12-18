"""Only guard semantics, using the exact TX generic helper; no GPU/queue/services."""
import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import isolate as spec
import launch
g=spec.GIB
shared=spec.shared

class Clock:
    value=0.
    def monotonic(self):return self.value
    def sleep(self,n):self.value+=n

def sample(t=0.,**kw):
    s=dict(t=t,available=13*g,swap_total=11*g,swap_free=10*g,some=0.,full=0.,
           pswpin=0,pswpout=0,sidecar_memory_tail=0,sidecar_swap_tail=0)
    return dict(s,**kw)

class Contract(unittest.TestCase):
    def synthetic_startup(self,s):
        t=Clock()
        checks=[]; receipts=[]
        with patch.object(shared.time,'monotonic',t.monotonic),patch.object(shared.time,'sleep',t.sleep),patch.object(
             shared,'snapshot',side_effect=lambda:dict(s,t=t.value)):
            p=spec.startup_plan(lambda:checks.append(t.value),receipts.append)
        return p,checks,receipts

    def test_1_guard_identity_and_bounds(self):
        self.assertEqual(spec.sha(spec.SHARED_POLICY),spec.SHARED_POLICY_SHA)
        self.assertEqual((shared.FLOOR,shared.EMERGENCY,spec.HARD_RAM,spec.HARD_SWAP,spec.SWAP_REQUEST),
                         (3*g,2*g,10*g,4*g,g))
        self.assertAlmostEqual(spec.GPU_SECONDS+spec.PRIOR_GPU_SECONDS,600)
        self.assertFalse(launch.spec(False)['authorized'])
        with self.assertRaisesRegex(RuntimeError,'HOLD'):launch.spec(True)

    def test_2_startup_requires_stable_samples_and_reserves_promises(self):
        p,checks,receipts=self.synthetic_startup(sample(sidecar_memory_tail=4*g,sidecar_swap_tail=3*g))
        self.assertEqual(p,dict(memory_max=6*g,memory_high=5*g,swap_max=g))
        self.assertEqual(checks,[0,3,6,9])
        self.assertEqual([x['stable'] for x in receipts],[0,1,2,3])
        # Even a 4 GiB hard ceiling does not allocate beyond the 1 GiB default.
        p,_,_=self.synthetic_startup(sample())
        self.assertEqual(p,dict(memory_max=10*g,memory_high=8*g,swap_max=g))
        p,_,_=self.synthetic_startup(sample(swap_free=5*g,sidecar_swap_tail=3*g))
        self.assertEqual(p['swap_max'],0)

    def test_3_fail_closed_on_startup_pressure_or_promised_tail(self):
        for unavailable in (sample(some=1.05),sample(full=1.),sample(sidecar_memory_tail=6*g)):
            with self.subTest(unavailable=unavailable):
                with self.assertRaises(shared.HostPressure):self.synthetic_startup(unavailable)

    def test_4_runtime_immediate_emergency(self):
        t=Clock()
        events=[]
        with patch.object(shared.time,'monotonic',t.monotonic),patch.object(
             shared,'snapshot',return_value=sample(0.,available=2*g-2048)):
            with self.assertRaises(shared.HostPressure):spec.RuntimeMemory(events.append).check()
        self.assertEqual(events[-1]['event'],'ENGINEERING_STOP_HOST_RUNTIME_PRESSURE')

    def test_5_runtime_sustained_psi_or_paging(self):
        for case in ('psi','swap'):
            with self.subTest(case=case):
                events=[];t=Clock()
                def emit():
                    if case=='psi':return sample(t.value,full=1.01)
                    pages_per_second=12*(1<<20)//4096
                    return sample(t.value,pswpin=round(t.value*pages_per_second))
                t.value=0.5
                with patch.object(shared.time,'monotonic',t.monotonic),patch.object(shared,'snapshot',side_effect=emit):
                    watch=spec.RuntimeMemory(events.append)
                    watch.check()  # no paging rate until two samples exist
                    for _ in range(2 if case=='psi' else 3):t.value+=5;watch.check()
                    t.value+=5
                    with self.assertRaises(shared.HostPressure):watch.check()
                self.assertEqual(events[-1]['event'],'ENGINEERING_STOP_HOST_RUNTIME_PRESSURE')
                self.assertEqual(events[-2]['bad_samples'],4)

    def test_6_dynamic_ram_respects_total_promises_and_pressure(self):
        q=8*g; cur=15*g//2
        self.assertEqual(spec.large_after(q,cur,sample(available=4*g),[0,0]),17*g//2)
        self.assertEqual(spec.large_after(q,cur,sample(available=4*g,sidecar_memory_tail=g),[0,0]),q)
        self.assertEqual(spec.large_after(q,cur,sample(full=.25),[0,0]),q)
        self.assertEqual(spec.large_after(q,cur,sample(),[4,12]),q)
        self.assertEqual(spec.large_after(q,cur,sample(swap_free=3*g,sidecar_swap_tail=2*g),[0,0]),q)
        self.assertEqual(spec.large_after(10*g,10*g,sample(),[0,0]),10*g)

    def test_7_legacy_stricter_low_swap_is_retained(self):
        t=Clock();events=[]
        with patch.object(shared.time,'monotonic',t.monotonic),patch.object(shared,'snapshot',
             side_effect=lambda:sample(t.value,full=.7,swap_free=2*g,sidecar_swap_tail=g)):
            mon=spec.RuntimeMemory(events.append)
            for _ in range(3):mon.check();t.value+=5
            with self.assertRaises(shared.HostPressure):mon.check()
        self.assertEqual(events[-1]['event'],'ENGINEERING_STOP_HOST_LEGACY_LOW_SWAP')

    def test_8_exclusive_recovery_lease_uses_helper_and_own_property_gate(self):
        with tempfile.TemporaryDirectory() as d,patch.object(shared,'ROOT',Path(d)):
            with shared.one_recovery_lease():
                with self.assertRaises(shared.HostPressure):
                    with shared.one_recovery_lease():pass
        plan=dict(memory_max=10*g,memory_high=8*g,swap_max=g)
        argv=spec.child_args(plan,0,0,{})
        for k in shared.property_args(plan):self.assertIn(k,argv)
        self.assertIn('RuntimeMaxSec=477',argv)
        self.assertNotIn('torch',sys.modules)

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Contract)
    r=unittest.TextTestRunner(verbosity=2).run(suite)
    if r.wasSuccessful():
        spec.save(Path(spec.HERE)/'host-policy-regression.json',dict(status='PASS_CPU_ONLY',
            tests_run=r.testsRun,shared_policy_sha256=spec.SHARED_POLICY_SHA,gpu_launched=False,queue_modified=False,
            torch_imported=False,normal_floor_bytes=shared.FLOOR,emergency_floor_bytes=shared.EMERGENCY,
            limits=[spec.HARD_RAM,spec.HARD_SWAP,spec.SWAP_REQUEST],startup_seconds=spec.STARTUP_SECONDS,
            runtime_sample_interval_s=5,bad_samples_hard_stop=4,
            no_changes_to_historical_frozen_cpu_receipt=True))
    raise SystemExit(not r.wasSuccessful())
