"""CPU synthetic checkpoint tests: no detector forward and no CUDA allocation."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import os
if os.name != 'nt':
    raise unittest.SkipTest('Actual tensor checkpoint validation runs on Windows only')
from r17_astra_cpu import constrain
constrain()
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
import r17_astra_deim as r


class ParentTransfer(unittest.TestCase):
    def test_only_resolution_buffers_are_omitted(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head=torch.nn.Linear(2,1)
                self.decoder=torch.nn.Module()
                self.decoder.register_buffer('anchors',torch.zeros(1,3,4))
                self.decoder.register_buffer('valid_mask',torch.ones(1,3,1,dtype=torch.bool))
        model=Model()
        parent={'last_epoch':99,'r15_identity':{'recipe':{'training_images':1400}},
                'ema':{'module':{'head.weight':torch.ones(1,2),'head.bias':torch.ones(1),
                                'decoder.anchors':torch.zeros(1,2,4),'decoder.valid_mask':torch.ones(1,2,1,dtype=torch.bool)}}}
        with tempfile.TemporaryDirectory() as tmp, patch('r15_deimv2.verify_qkv_masks'):
            path=Path(tmp)/'parent.pth';torch.save(parent,path)
            result=r.transfer_parent(model,path)
            self.assertEqual(result['loaded_tensors'],2)
            self.assertTrue(torch.equal(model.head.weight,torch.ones(1,2)))
            self.assertEqual(tuple(model.decoder.anchors.shape),(1,3,4))
            del parent['ema']['module']['head.weight'];torch.save(parent,path)
            with self.assertRaisesRegex(ValueError,'unapproved omissions'):r.transfer_parent(model,path)


if __name__=='__main__':
    unittest.main()
