"""48-epoch schedule regression; scalar CPU optimizer, no detector execution."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
import r18_cascade as cascade


class Schedule48(unittest.TestCase):
    def model_optimizer(self):
        model=torch.nn.Linear(1,1,bias=False)
        model.weight.data.fill_(.2)
        opt=cascade.optimizer(model)
        return model,opt,cascade.scheduler(opt)

    def advance(self,model,opt,scheduler,count):
        for _ in range(count):
            model.weight.grad=torch.full_like(model.weight,.01)
            opt.step();scheduler.step();opt.zero_grad(set_to_none=True)

    def test_exact_8400_step_lr_boundaries(self):
        m,o,s=self.model_optimizer()
        self.assertAlmostEqual(o.param_groups[0]['lr'],.005/175)
        samples={}
        for completed in range(1,8401):
            self.advance(m,o,s,1)
            if completed in (174,175,350,5599,5600,7699,7700,8400):samples[completed]=o.param_groups[0]['lr']
        for n in (174,175,350,5599):self.assertAlmostEqual(samples[n],.005)
        for n in (5600,7699):self.assertAlmostEqual(samples[n],.0005)
        for n in (7700,8400):self.assertAlmostEqual(samples[n],.00005)
        self.assertEqual(s.last_epoch,8400)
        self.assertEqual(cascade.training_schedule()['total_updates'],8400)

    def test_actual_checkpoint_restore_across_both_decay_boundaries(self):
        with tempfile.TemporaryDirectory() as d, patch.object(cascade,'identity',return_value={'recipe':cascade.recipe()}):
            m,o,s=self.model_optimizer();self.advance(m,o,s,5425)
            scaler=torch.amp.GradScaler('cuda',enabled=False)
            path=Path(d)/'last.pth'
            cascade.save_checkpoint(path,m,o,scaler,s,31,5425,-1.)
            n,p,t=self.model_optimizer();cascade.restore(path,n,p,scaler,t)
            self.assertEqual(s.state_dict(),t.state_dict())
            self.assertEqual(o.param_groups[0]['lr'],p.param_groups[0]['lr'])
            for _ in range(2275):
                self.advance(m,o,s,1);self.advance(n,p,t,1)
            torch.testing.assert_close(m.weight,n.weight,rtol=0,atol=0)
            torch.testing.assert_close(next(iter(o.state.values()))['momentum_buffer'],next(iter(p.state.values()))['momentum_buffer'],rtol=0,atol=0)
            self.assertEqual(s.last_epoch,7700);self.assertEqual(t.state_dict(),s.state_dict())
            self.assertAlmostEqual(p.param_groups[0]['lr'],.00005)

    def test_smoke_uses_formal_schedule_and_final48_is_required(self):
        m,o,s=self.model_optimizer();self.advance(m,o,s,350)
        self.assertAlmostEqual(o.param_groups[0]['lr'],.005)
        self.assertEqual(cascade.training_schedule()['milestone_updates'],[5600,7700])
        self.assertEqual(cascade.recipe()['checkpoint_epochs'],[12,24,36,48])
        cascade.validate_export_endpoint({'epoch':2,'updates':350},'last',True)
        cascade.validate_export_endpoint({'epoch':48,'updates':8400},'final')
        cascade.validate_export_endpoint({'epoch':24,'updates':4200},'best')
        with self.assertRaises(ValueError):cascade.validate_export_endpoint({'epoch':24,'updates':4200},'final')
        with self.assertRaises(ValueError):cascade.validate_export_endpoint({'epoch':48,'updates':8399},'final')

    def test_old_recipe_and_checkpoint_identity_are_rejected(self):
        old=copy.deepcopy(cascade.recipe());old.update(epochs=24,milestone_epochs=[16,22],checkpoint_epochs=[6,12,18,24])
        with patch.object(cascade,'read',return_value=old):
            with self.assertRaises(ValueError):cascade.recipe()
        with tempfile.TemporaryDirectory() as d:
            m,o,s=self.model_optimizer();path=Path(d)/'old.pth'
            torch.save({'identity':{'recipe':'24-epoch'}},path)
            with patch.object(cascade,'identity',return_value={'recipe':'48-epoch'}):
                with self.assertRaisesRegex(ValueError,'identity'):cascade.restore(path,m)


if __name__=='__main__':unittest.main()
