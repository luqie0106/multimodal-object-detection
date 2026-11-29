"""Windows production-gate tests: raw H600 parity and contract rejection."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import r14_v09_submission as v09
from r14_astra_research import load,read,unpack,metrics
from e05_competition_eval import Box
from r9_cpu.d2_rt_duplicates_lib import nms


class V09Tests(unittest.TestCase):
    def test_frozen_production_exact_h600_predictions(self):
        d=load();saved=unpack(read('runs/val/mmd-r14-claude/win/predictions/y3.5_224_rf_final.json.gz'))
        actual={s:v09.fused([d['banks'][c][s] for c in d['yolo']],d['f1_weights'],d['banks']['R'][s],d['banks']['D'][s],d['banks']['F'][s]) for s in d['stems']}
        self.assertEqual(actual,saved)
        self.assertAlmostEqual(metrics(d['truth'],actual)['mAP50-95'],.5685991135610517,places=12)

    def test_frozen_weight_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            plan=v09.recipe();plan['policy']['rf_weight']=2
            Path(td,'mmd_r14_v09.json').write_text(json.dumps(plan))
            with patch.object(v09,'ROOT',Path(td)):
                with self.assertRaises(ValueError):v09.recipe()

    def test_nms_preserves_different_class_and_no_early_top100(self):
        rows=[Box(0,(.5,.5,.2,.2),.8),Box(0,(.5,.5,.2,.2),.7),Box(1,(.5,.5,.2,.2),.6)]
        self.assertEqual(len(nms(rows,.7)),2)
        distinct=[Box(0,((i+.5)/110,.5,.003,.01),.1) for i in range(110)]
        self.assertEqual(len(nms(distinct,.7)),110)


if __name__=='__main__':unittest.main()
