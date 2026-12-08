from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from e05_competition_eval import Box, CLASSES
from r4b_collect_candidates import save_candidates
from r7_11m_complement import main, pool_complement


class ScoringEntryTests(unittest.TestCase):
    def test_cli_writes_actual_wbf_score_structure_and_recovers_partial_json_without_inference(self):
        # Real WBF returns NumPy coordinates. The comparisons below previously
        # propagated NumPy integer counts into post_fusion_top100_changed_coverage.
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'labels').mkdir()
            (root / 'labels/x.txt').write_text('0 0.5 0.5 0.2 0.2\n')
            cache = root / 'yolo11m_1024.json.gz'
            good = Box(0, (.5, .5, .2, .2), .9)
            save_candidates(cache, {'x': [good]})
            report = {
                'protocol': 'r7-11m-candidates-v1', 'candidate_name': 'yolo11m_1024',
                'candidate_sha256': sha256(cache.read_bytes()).hexdigest(),
                'image_stems_sha256': sha256(b'x\n').hexdigest(), 'image_stems': 1, 'classes': list(CLASSES),
            }
            cache.with_suffix('').with_suffix('.json').write_text(json.dumps(report))
            output = root / 'comparison.json'
            output.write_text('{"post_fusion_top100_changed_coverage":')
            channels = ['r0_1024', 'other']
            members = {name: {'x': [good]} for name in channels}
            arguments = ['r7_11m_complement.py', '--cache-dir', str(root), '--dataset', str(root), '--output', str(output)]
            with patch('sys.argv', arguments), \
                 patch('r7_11m_complement.f1_holdout', return_value=(['x'], channels, [np.int32(1), np.int32(1)], members)), \
                 patch('r7_11m_complement.collect', side_effect=AssertionError('GPU collection must not run')):
                main()
                first = output.read_bytes()
                main()
            parsed = json.loads(output.read_bytes())
            self.assertEqual(first, output.read_bytes())
            self.assertEqual(len(list(root.glob('comparison.json.*.incomplete'))), 1)
            self.assertEqual(parsed['post_fusion_top100_changed_coverage']['0.75']['gt_count'], 1)
            self.assertEqual(parsed['post_fusion_top100_changed_coverage']['0.75']['lost_gt'], 0)
            self.assertGreater(parsed['post_fusion_top100_competition_score']['F1']['mAP50-95'], .08)
            self.assertEqual(parsed['post_fusion_top100_competition_score']['F1'],
                             parsed['post_fusion_top100_competition_score']['F1-replace-yolo11m_1024'])
            self.assertEqual(set(parsed['post_fusion_top100_competition_score']['F1']['per_class']), set(CLASSES))

    def test_numpy_int32_comparison_counts_are_native_json_numbers(self):
        gt = Box(0, (.5, .5, .2, .2))
        prediction = Box(0, tuple(np.float32(v) for v in gt.xywh), .9)
        result = pool_complement({'x': [gt]}, {'x': []}, {'x': [prediction]})
        json.dumps(result, allow_nan=False)
        self.assertIs(type(result['0.75']['newly_covered_gt']), int)
