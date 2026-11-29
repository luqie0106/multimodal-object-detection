import csv
from pathlib import Path
import tempfile
import unittest
from r15_acceptance import history_row


class HistoryTest(unittest.TestCase):
    def test_best_before_resume_is_retained_and_conflicts_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = 'epoch,val/ema_mAP_50_95,val/ema_mAP_50,val/ema_mAP_75\n'
            (root / 'metrics.csv').write_text(header + '99,.51,.8,.55\n')
            (root / 'metrics.before-resume-001.csv').write_text(header + '49,.54,.82,.58\n')
            path, row = history_row(root, 50)
            self.assertEqual(path.name, 'metrics.before-resume-001.csv')
            self.assertEqual(row['val/ema_mAP_50_95'], '.54')
            (root / 'metrics.before-resume-002.csv').write_text(header + '49,.54,.82,.58\n')
            self.assertEqual(history_row(root, 50)[1], row)
            (root / 'metrics.before-resume-003.csv').write_text(header + '49,.53,.82,.58\n')
            with self.assertRaisesRegex(ValueError, 'Conflicting'):
                history_row(root, 50)


if __name__ == '__main__': unittest.main()
