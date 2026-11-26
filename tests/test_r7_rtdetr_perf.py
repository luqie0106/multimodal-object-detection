from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from r7_rtdetr_perf import summarize
from r7_rtdetr import write_record


class PerformanceResultTests(unittest.TestCase):
    def test_images_throughput_and_real_update_counts_survive_json_write(self):
        samples = [{'seconds': .25, 'images': 2, 'optimizer_updates': int(i % 8 == 7),
                    'loader_wait_seconds': .05, 'compute_seconds': .20} for i in range(64)]
        result = summarize(samples, 2, 8, 3 * 2**30, 4 * 2**30, {'imgsz': 960})
        self.assertEqual(result['images_per_second'], 8)
        self.assertEqual(result['optimizer_updates'], 8)
        self.assertEqual(result['effective_batch'], 16)
        self.assertEqual(result['peak_reserved_mib'], 4096)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'result.json'
            write_record(path, result)
            self.assertEqual(json.loads(path.read_bytes()), result)

    def test_amp_flag_is_recorded_in_summary(self):
        samples = [{'seconds': .25, 'images': 2, 'optimizer_updates': int(i % 8 == 7),
                    'loader_wait_seconds': .05, 'compute_seconds': .20} for i in range(64)]
        fp32 = summarize(samples, 2, 8, 2**30, 2**30, {})
        amp = summarize(samples, 2, 8, 2**30, 2**30, {}, amp=True)
        self.assertFalse(fp32['amp'])
        self.assertTrue(amp['amp'])
        self.assertTrue(amp['sampling_recipe'].startswith('AMP'))

    def test_window_without_optimizer_updates_is_rejected(self):
        with self.assertRaises(ValueError):
            summarize([{'seconds': 1, 'images': 1, 'optimizer_updates': 0}], 1, 16, 0, 0, {})

    def test_run_entry_excludes_cold_batches_and_finishes_only_after_real_optimizer_steps(self):
        import torch
        import r7_rtdetr_perf as perf
        from ultralytics.models.rtdetr.train import RTDETRTrainer

        callbacks = {}
        updates = []
        class TrainerFixture:
            def preprocess_batch(self, batch):
                return batch

            def optimizer_step(self):
                updates.append(1)

        class ModelFixture:
            def add_callback(self, event, callback):
                callbacks[event] = callback

            def train(self, trainer, **kwargs):
                self.recipe = kwargs
                active = trainer.__new__(trainer)
                active.device = 'cpu'
                active.accumulate = 8
                active.scaler = SimpleNamespace(is_enabled=lambda: False)
                active.loss = torch.tensor(1.0)
                active.epoch = active.start_epoch = 0
                for index in range(96):
                    callbacks['on_train_batch_start'](active)
                    active.preprocess_batch({'img': torch.ones(2, 3, 1, 1)})
                    if index % 8 == 7:
                        active.optimizer_step()
                    callbacks['on_train_batch_end'](active)
                raise AssertionError('Perf entry must stop itself at its completed window')

        model = ModelFixture()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / 'data'
            dataset.mkdir()
            args = SimpleNamespace(name='perf', dataset=dataset, batch=2, imgsz=960, workers=2,
                                   warmup_iterations=32, sample_iterations=64, output=root / 'result.json',
                                   weights=root / 'rtdetr.pt', stop_file=None, amp=False)
            with patch.object(perf, 'TRAIN_PROJECT', root / 'runs'), \
                 patch.object(perf, 'prepare_data', return_value=root / 'data.yaml'), \
                 patch.object(perf, 'initialize', return_value=model), \
                 patch.object(perf, 'nvidia_snapshot', return_value={'rows': []}), \
                 patch('psutil.Process.children', return_value=[]), \
                 patch('ultralytics.models.rtdetr.train.RTDETRTrainer', TrainerFixture), \
                 patch.object(torch.cuda, 'is_available', return_value=True), \
                 patch.object(torch.cuda, 'synchronize'), patch.object(torch.cuda, 'reset_peak_memory_stats'), \
                 patch.object(torch.cuda, 'max_memory_allocated', return_value=1024), \
                 patch.object(torch.cuda, 'max_memory_reserved', return_value=2048):
                perf.run(args)
            result = json.loads(args.output.read_bytes())
            self.assertEqual((result['sample_iterations'], result['images'], result['optimizer_updates']), (64, 128, 8))
            self.assertEqual(result['total_optimizer_updates'], 12)
            self.assertEqual(len(updates), 12)
            self.assertEqual(model.recipe['imgsz'], 960)
            self.assertEqual(model.recipe['warmup_epochs'], 0.0)
