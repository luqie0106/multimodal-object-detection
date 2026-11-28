from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from e05_competition_eval import Box
from make_results_zip import write_archive
import r12_v07_submission as app


class V07Tests(unittest.TestCase):
    def test_two_rt_banks_are_nmsed_separately_and_keep_f3_weights(self):
        low=[Box(0,(.5,.5,.1,.1),.8)]
        high=[Box(1,(.5,.5,.1,.1),.7)]
        yolo=[[Box(2,(.5,.5,.1,.1),.6)]]
        with patch.object(app,'nms',side_effect=lambda rows,t:rows) as clean,patch.object(app,'fuse',return_value=[]) as fuse:
            app.fused(yolo,[.5],low,high)
        self.assertEqual(clean.call_count,2)
        self.assertEqual([c.args for c in clean.call_args_list],[(low,.70),(high,.70)])
        self.assertEqual(fuse.call_args.args,([*yolo,low,high],.75,[.5,2,2]))

    def test_existing_high_cache_is_verified_without_importing_cuda(self):
        with TemporaryDirectory() as tmp:
            a=SimpleNamespace(high_cache=Path(tmp),dataset=Path('unused'))
            with patch.object(app,'preflight',return_value={}),patch.object(app,'inputs',return_value=([SimpleNamespace(stem='a')],'hash')),patch.object(app,'high_cache',return_value=({},{})) as check:
                app.collect(a)
            check.assert_called_once()

    def test_independent_audit_detects_wrong_rows_even_with_valid_archive_shape(self):
        with TemporaryDirectory() as tmp:
            a=SimpleNamespace(result_dir=Path(tmp),stop_file=None)
            good=Box(0,(.5,.5,.1,.1),.9);bad=Box(0,(.5,.5,.1,.1),.8)
            write_archive({'a':[bad]},a.result_dir/'results.zip')
            specs=[{'channel':'raw','weight':1}]
            with patch.object(app,'verify'),patch.object(app.base,'rt_checkpoint',return_value={}),patch.object(app.base,'baseline',return_value=({}, {'raw':{'a':[good]}},['a'],['a'],'hash')),patch.object(app.base,'candidates',return_value=({}, {'a':[good]})),patch.object(app,'high_cache',return_value=({}, {'a':[good]})),patch.object(app.base.f3,'registration',return_value={'variants':{'F3':{'members':specs}}}),patch.object(app.base,'candidate_id',side_effect=lambda row:row['channel']),patch.object(app,'fuse',return_value=[good]):
                with self.assertRaisesRegex(ValueError,'Independent V07 replay differs'):
                    app.audit(a)

    def test_v06_must_be_full_production_parent(self):
        a=SimpleNamespace(v06_result=Path('V06'))
        with patch.object(app.base,'verify',return_value={'rt_kind':'1400','policy':app.base.POLICY}):
            with self.assertRaisesRegex(ValueError,'V06'):
                app.production(a)


if __name__=='__main__':unittest.main()
