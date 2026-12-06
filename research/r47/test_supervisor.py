"""Finite guard policy checks. Run on Tianxuan; no models or datasets."""
import unittest
import json
from pathlib import Path
import tempfile
from research.r47.supervisor import resource_policy, h600_budget


class GuardTests(unittest.TestCase):
    def policy(self,**changes):
        values=dict(stopped=False,training=True,rss=1024**2,total_elapsed=10,max_wall=100,
                    stage_elapsed=10,stage_wall=100,available=9*1024**2,stale=False,
                    n_updates=8,median=30.07,base=30.07,stable_updates=8,load=1.,spare_idle=.95)
        values.update(changes)
        return resource_policy(**values)

    def test_expansion_requires_observed_capacity(self):
        self.assertEqual(self.policy()[0],'expand')
        for limits in [dict(stable_updates=7),dict(spare_idle=.80),dict(load=4),
                       dict(available=7*1024**2),dict(median=30.9)]:
            self.assertEqual(self.policy(**limits)[0],'hold')

    def test_training_handoff_always_stops(self):
        self.assertEqual(self.policy(training=False),('stop','r45_left_training'))

    def test_slow_training_pauses(self):
        self.assertEqual(self.policy(median=31.7)[0],'pause')

    def test_low_memory_or_stale_updates_pause(self):
        self.assertEqual(self.policy(available=3*1024**2)[0],'pause')
        self.assertEqual(self.policy(stale=True)[0],'pause')

    def test_stop_limits_override_expansion(self):
        for limits in [dict(stopped=True),dict(rss=6*1024**2),dict(total_elapsed=101),dict(stage_elapsed=101)]:
            self.assertEqual(self.policy(**limits)[0],'stop')

    def test_expansion_budget_uses_measured_throughput(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            for mode in ('actual','off8'):
                admission=out/('admission-final-'+mode)/'results'
                admission.mkdir(parents=True)
                (admission/'Final100-timings.json').write_text(json.dumps({
                    mode:[dict(seconds=2,backbone_seconds=5)]}))
            stages=[dict(name='h600-final-actual'),dict(name='h600-final-actual-score'),
                    dict(name='h600-final-off8'),dict(name='h600-final-off8-score')]
            results=[dict(stage='admission-final-actual-score',seconds=10),
                     dict(stage='admission-final-off8-score',seconds=10)]
            h600_budget(out,results,stages,10000)
            receipt=json.loads((out/'h600-budget-estimate.json').read_text())
            self.assertEqual(receipt['stage_seconds']['h600-final-actual'],4200)
            self.assertEqual(receipt['stage_seconds']['h600-final-off8'],1200)
            with self.assertRaisesRegex(RuntimeError,'finite_budget'):
                h600_budget(out,results,stages,100)


if __name__=='__main__':
    unittest.main()
