"""Only the newly authorized OOM transitions, schedule migration and atomic-state boundaries."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from r28_recovery import canonical_iteration, migrate_schedule, oom_action


class RecoveryTests(unittest.TestCase):
    def test_oom_limits_persist_and_never_promote(self):
        s = {'batch': 2, 'b2_ooms': 0, 'stalled_recoveries': 0, 'permanently_b1': False}
        for i, progress in enumerate((3000, 2990, 2980)):
            s, action = oom_action(json.loads(json.dumps(s)), {'completed_images': progress}, 2)
            self.assertEqual(action, 'fallback_b1' if i == 2 else 'retry_b2')
        self.assertEqual(s['stalled_recoveries'], 2)
        self.assertTrue(s['permanently_b1'])
        s, action = oom_action(s, {'completed_images': 3200}, 2)
        self.assertEqual(action, 'retry_b1')
        s, action = oom_action(s, {'completed_images': 3500}, 2)
        self.assertEqual(action, 'stop')
        self.assertEqual(s['batch'], 1)

    def test_three_ooms_even_with_progress_downgrade(self):
        s = {'batch': 2, 'b2_ooms': 0}
        for epoch in (2, 4, 6):
            s, action = oom_action(s, {'completed_images': epoch*1400+100}, epoch)
        self.assertEqual(action, 'fallback_b1')

    def test_lr_index_at_every_optimizer_boundary_matches_b1(self):
        # The existing trainer steps scheduler AFTER each microbatch. Check applied LR indices.
        for epoch in (0, 2, 3, 49, 50, 82, 91, 92, 99):
            for images in list(range(16, 1400, 16)) + [1400]:
                b1 = epoch*1400 + images-2
                b2 = epoch*700 + images//2-2
                self.assertEqual(canonical_iteration(b2, 2), b1)
            self.assertEqual(canonical_iteration((epoch+1)*700-1, 2), (epoch+1)*1400-1)

    def test_clock_migration_preserves_moments_steps_and_lrs(self):
        old = {'batch_size': 1, 'accumulate': 16, 'warmup_epochs': 3, 'epochs': 100}
        new = {**old, 'batch_size': 2, 'accumulate': 8}
        ck = {'last_epoch': 1, 'ema': {'updates': 176},
              'lr_scheduler': {'spec': {'iter_per_epoch': 1400, 'warmup_iter': 4200}, 'last_iter': 2799},
              'optimizer': {'state': {0: {'step': 170, 'exp_avg': [1], 'exp_avg_sq': [2]}},
                            'param_groups': [{'lr': 2.220635204081633e-6}]}}
        optimizer = ck['optimizer']; saved = deepcopy(ck)
        migrate_schedule(ck, old, new)
        self.assertIs(ck['optimizer'], optimizer)
        self.assertEqual(ck['lr_scheduler']['last_iter'], 1399)
        migrate_schedule(ck, new, old)
        self.assertEqual(ck, saved)
        with self.assertRaises(ValueError): migrate_schedule(ck, old, {**new, 'epochs': 50})

    def test_failed_atomic_publish_keeps_previous_last(self):
        from train_bt import atomic_write
        with tempfile.TemporaryDirectory() as tmp:
            last = Path(tmp)/'last.pth'
            last.write_bytes(b'valid-old-checkpoint')
            with patch('train_bt.os.replace', side_effect=OSError('injected publish failure')):
                with self.assertRaises(OSError): atomic_write(last, b'new-checkpoint')
            self.assertEqual(last.read_bytes(), b'valid-old-checkpoint')
            self.assertEqual(list(Path(tmp).iterdir()), [last])


if __name__ == '__main__': unittest.main()
