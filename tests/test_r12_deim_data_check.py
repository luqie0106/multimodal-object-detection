"""Unit checks for the acceptance checker; these do not claim real-data acceptance."""
import random
from types import SimpleNamespace
import unittest

import torch
from r12_deim_data_check import branch_draws, validate


class DataCheckerTests(unittest.TestCase):
    def test_branch_draws_affect_only_the_two_official_call_sites(self):
        namespace={'random':random}
        exec(compile('def stop_epoch_forward():\n return random.random()\n','container.py','exec'),namespace)
        exec(compile('def apply_mixup():\n return random.random()\n','dataloader.py','exec'),namespace)
        exec(compile('def other():\n return random.random()\n','unrelated.py','exec'),namespace)
        random.seed(123);expected=random.Random(123)
        with branch_draws(True,False):
            self.assertEqual(namespace['stop_epoch_forward'](),0.)
            self.assertEqual(namespace['apply_mixup'](),1.)
            self.assertEqual(namespace['other'](),expected.random())
        self.assertEqual(random.random(),expected.random())

    def target(self,boxes):
        return {'boxes':torch.tensor([boxes],dtype=torch.float32),'labels':torch.tensor([11],dtype=torch.int64),
                'image_id':torch.tensor([7]),'area':torch.tensor([1.,2.])}

    def test_training_normalized_and_validation_pixel_contracts_are_distinct(self):
        images=torch.zeros(1,3,8,8)
        train=self.target([.5,.5,.25,.25]);val=self.target([1,1,7,7])
        # area is finite metadata and need not have the same length after the
        # upstream sanitizer; the checker must not reject otherwise valid boxes.
        self.assertEqual(validate(images,[train],size=8,normalized=True,expected_batch=1)[0]['boxes'],1)
        self.assertEqual(validate(images,[val],size=8,normalized=False,expected_batch=1)[0]['boxes'],1)
        with self.assertRaisesRegex(ValueError,'normalized'):
            validate(images,[val],size=8,normalized=True,expected_batch=1)

    def test_mixup_count_and_image_contract_fail_loudly(self):
        images=torch.zeros(1,3,8,8);target=self.target([.5,.5,.25,.25])
        target['mixup']=torch.tensor([.5,.5])
        with self.assertRaisesRegex(ValueError,'MixUp target field length'):
            validate(images,[target],size=8,normalized=True,expected_batch=1)
        with self.assertRaisesRegex(ValueError,'image shape'):
            validate(images[:,:1],[target],size=8,normalized=True,expected_batch=1)


if __name__=='__main__':unittest.main()
