import unittest
from event_bridge import trigger
class Cases(unittest.TestCase):
    def test_only_task_end_and_wake(self):
        ids={'dot-night-1222-n3-reppoints-a'}
        unit={'_SYSTEMD_USER_UNIT':'mmd-training-queue.service'}
        for msg in ('dot-night-1222-n3-reppoints-a outcome=COMPLETED safe=True',
                    'dot-night-1222-n3-reppoints-a outcome=ENGINEERING_FAILURE safe=False'):
            self.assertTrue(trigger(dict(unit,MESSAGE=msg),ids))
        for msg in ('dot-night-1222-n3-reppoints-a stage=fit pid=55',
                    'other outcome=COMPLETED safe=True'):
            self.assertFalse(trigger(dict(unit,MESSAGE=msg),ids))
        self.assertTrue(trigger({'SYSLOG_IDENTIFIER':'mmd-n3-wake','MESSAGE':'analysis-sealed'},ids))
        self.assertFalse(trigger({'SYSLOG_IDENTIFIER':'mmd-n3-wake','MESSAGE':'accept everything'},ids))
