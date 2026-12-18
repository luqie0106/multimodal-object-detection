"""Tiny CPU-only contracts; these tests are not a real B10 restore."""
from copy import deepcopy
import struct
import unittest
from unittest.mock import patch

import torch

from b50_guard import check_rng_layout, tensor_bytes_equal, verify_loaded_optimizer


def cpu_and_mock_serialized_cuda(offset=8):
    cpu = torch.Generator(device='cpu').manual_seed(2).get_state()
    cuda = torch.tensor(list(struct.pack('=Qq', 7, offset)), dtype=torch.uint8)
    return dict(cpu=cpu, cuda=[cuda], python=(), numpy=())


class Contracts(unittest.TestCase):
    def test_version_and_exact_rng_payload(self):
        state = cpu_and_mock_serialized_cuda()
        self.assertEqual(check_rng_layout(state)['cuda_rng_bytes'], 16)
        for wrong in (state['cuda'][0][:8], torch.zeros(100, dtype=torch.uint8),
                      torch.zeros(16, dtype=torch.int64)):
            with self.assertRaisesRegex(ValueError, 'CUDA RNG native 16-byte'):
                check_rng_layout({**state, 'cuda': [wrong]})
        with self.assertRaisesRegex(ValueError, 'CPU RNG native'):
            check_rng_layout({**state, 'cpu': torch.zeros(16, dtype=torch.uint8)})
        with self.assertRaisesRegex(ValueError, 'offset'):
            check_rng_layout(cpu_and_mock_serialized_cuda(6))
        with patch.object(torch, '__version__', '2.8.0'):
            with self.assertRaisesRegex(ValueError, 'Torch version'):
                check_rng_layout(state)

    def test_byte_comparison_distinguishes_stride_and_zero_sign(self):
        x=torch.arange(4, dtype=torch.float32).reshape(2,2)
        self.assertEqual(x.data_ptr(), x.T.data_ptr())
        self.assertFalse(tensor_bytes_equal(x, x.T))
        self.assertFalse(tensor_bytes_equal(torch.tensor(0.0),torch.tensor(-0.0)))

    def test_real_cpu_optimizer_load_then_validate_toy_states(self):
        a = torch.nn.Parameter(torch.tensor([2.0,3.0]))
        b = torch.nn.Parameter(torch.tensor([4.0,5.0]))
        def opt_for(p,q):
            return torch.optim.AdamW([{'params':[p],'lr':1e-4},{'params':[q],'lr':2e-4}])
        before=opt_for(a,b)
        a.grad=torch.ones_like(a)
        before.step()
        sealed=deepcopy(before.state_dict())
        after=opt_for(torch.nn.Parameter(a.detach().clone()), torch.nn.Parameter(b.detach().clone()))
        after.load_state_dict(deepcopy(sealed))
        found=verify_loaded_optimizer(after,sealed)
        self.assertEqual(found['restored_adam_state_bytes_equal'],1)
        self.assertEqual(found['restored_group_lrs'],[1e-4,2e-4])
        wrong=deepcopy(sealed)
        wrong['state'][0]['exp_avg'][0]+=1
        with self.assertRaisesRegex(ValueError, 'moment bytes differ'):
            verify_loaded_optimizer(after,wrong)
        wrong=deepcopy(sealed)
        wrong['param_groups'][0]['lr']=1e-5
        with self.assertRaisesRegex(ValueError, 'options/LR'):
            verify_loaded_optimizer(after,wrong)


if __name__=='__main__':
    unittest.main()
