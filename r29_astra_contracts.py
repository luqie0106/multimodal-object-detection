"""CPU contracts target coordinate, seam, coverage, ranking, and authorization hazards."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import inspect
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path
import numpy as np
from PIL import Image
from r24_data import read,save
from r29_astra_core import windows,restore,accepted,box,nms,select_views,best_quality

CFG=read('r29_astra_protocol.json')


class Contracts(unittest.TestCase):
    def test_offset_and_scale(self):
        # Hand-derived expected full normalized corners, not a mirrored inverse function.
        np.testing.assert_allclose(restore([120,67.5,360,202.5],[720,405,1920,1080],[1920,1080]),[.4375,.4375,.5625,.5625])

    def test_full_cover_and_small_context(self):
        for size in ([1920,1080],[640,360],[1919,1079]):
            ws=windows(size,CFG)
            for x in np.linspace(0,size[0]-1,33):
                for y in np.linspace(0,size[1]-1,21):
                    self.assertTrue(any(a<=x<c and b<=y<d for a,b,c,d in ws))
            # An object spanning the central seams is fully inside at least one context view.
            xy=np.array([.47,.47,.53,.53])*np.tile(size,2)
            self.assertTrue(any(accepted(xy-np.array(w)[[0,1,0,1]],w,size,CFG) for w in ws))

    def test_natural_and_artificial_edges(self):
        self.assertTrue(accepted([0,0,100,100],[0,0,1200,675],[1920,1080],CFG))
        self.assertFalse(accepted([0,10,100,100],[720,0,1920,675],[1920,1080],CFG))
        self.assertFalse(accepted([10,10,1200,100],[0,0,1200,675],[1920,1080],CFG))
        self.assertFalse(accepted([10,10,900,500],[0,0,1200,675],[1920,1080],CFG))
        self.assertFalse(accepted([1,1,float('nan'),4],[0,0,1200,675],[1920,1080],CFG))

    def test_nms_class_and_exact_geometry(self):
        a=box(0,[.1,.1,.2,.2],.9); b=box(0,[.101,.1,.201,.2],.8); c=box(1,[.1,.1,.2,.2],.7)
        self.assertEqual(nms([b,c,a],.7),[a,c])
        self.assertEqual(nms([a,a],.7),[a])

    def test_selector_deterministic_and_label_free(self):
        im=Image.fromarray(np.random.default_rng(29).integers(0,256,(360,640,3),dtype=np.uint8))
        a=select_views(im,[],CFG); self.assertEqual(a,select_views(im,[],CFG))
        self.assertEqual(len(set(a['selected'])),2)
        self.assertEqual(list(inspect.signature(select_views).parameters),['image','candidates','cfg'])
        b=select_views(im,[box(0,[.1,.1,.12,.12],.9)],CFG)
        self.assertEqual(a['rgb_detail'],b['rgb_detail'])

    def test_new_candidate_quality(self):
        gt=[box(0,[.1,.1,.2,.2],1.)]
        self.assertEqual(best_quality([],gt)[0].tolist(),[0.])
        self.assertEqual(best_quality(gt,gt)[0].tolist(),[1.])
        self.assertEqual(best_quality([box(1,[.1,.1,.2,.2],1.)],gt)[0].tolist(),[0.])

    def test_gpu_entry_refused_before_runtime(self):
        r=subprocess.run([sys.executable,'r29_astra_infer.py','smoke'],capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0); self.assertIn('GPU is not authorized',r.stderr)

    def test_raw_export_boundary_counts_and_parity(self):
        from r29_astra_infer import encode,assert_parity
        post={'boxes':np.array([[100.,100.,200.,200.],[0.,10.,40.,60.],[50.,40.,80.,70.]]),
              'labels':np.array([0,1,2]),'scores':np.array([.8,.7,.0001])}
        out=encode(post,[720,405,1920,1080],[1920,1080],True)
        self.assertEqual(out['counts'],{'accepted':1,'artificial_edge':1,'below_floor':1})
        self.assertEqual(len(out['raw']),3)
        self.assertTrue(assert_parity(out['accepted'],out['accepted'],[1920,1080])['exact'])
        changed=deepcopy(out['accepted']); changed[0][0]=3
        with self.assertRaises(AssertionError): assert_parity(out['accepted'],changed,[1920,1080])


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Contracts)
    r=unittest.TextTestRunner(verbosity=2).run(suite)
    save(Path(CFG['output'])/'contracts.json',dict(passed=r.wasSuccessful(),tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),cpu_only=True))
    sys.exit(0 if r.wasSuccessful() else 1)
