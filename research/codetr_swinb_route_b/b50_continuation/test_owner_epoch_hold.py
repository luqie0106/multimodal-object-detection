"""Real Linux Torch CPU model, atomic write/read and clean/crash cold resume."""
import json
import os
import random
import signal
import sys
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import uuid

import numpy as np
import torch
import resume_state as rs
import b50_continue as b
import b50_guard as G
import b_epoch_readback as R
from b_epoch_hold import AUTH, EpochControl, STOP, SCOPE, released_hold

def make_model():
    torch.manual_seed(10)
    m=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.Linear(2,1))
    for p in m[0].parameters(): p.requires_grad_(False)
    o=torch.optim.AdamW(m[1].parameters(),lr=.0002)
    o.param_groups[0]['initial_lr']=.0002
    return m,o

def step(m,o,u):
    o.zero_grad(set_to_none=True);o.param_groups[0]['lr']=.0002*b.fraction(u)
    v=torch.randn(1,2)+float(np.random.random()+random.random())
    loss=m(v).square().sum()
    loss.backward();o.step()
    return dict(update=u+1,torch=v.tolist(),loss=loss.item(),lr=o.param_groups[0]['lr'])

class OwnerEpochTests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.home=Path(self.t.name).resolve()
        self.r=self.home/'runs/research'
        self.r.mkdir(parents=True)
        self.base=self.home/'base/code';self.base.mkdir(parents=True)
        (self.base/'formal_transfer.py').write_text('# CPU fixture, no GPU or assets\n')
        self.transform=G.sha(self.base/'formal_transfer.py')
        self.rows=[{'id':i} for i in range(1400)]
        self.ident=dict(official_parent_sha='a'*64,training_labels_sha='b'*64,spec_sha=G.sha(Path(b.__file__)),
                        source_sha=G.sha(Path(b.__file__)),kernel_sha=G.B_KERNEL)
        pa=patch.object(b,'B',self.base.parent);pa.start();self.addCleanup(pa.stop)
        pa=patch.object(b,'ROOT',self.home);pa.start();self.addCleanup(pa.stop)
        self.model,self.opt=make_model()
        step(self.model,self.opt,7000)
        for v in self.opt.state.values():v['step'].fill_(7000)
        self.base_meta=self.model.state_dict().copy()
        self.base_data=rs.pack(self.model,self.opt,self.ident,G.clock(10),
              dict(seed=46,epoch_order_sha=G.order_digest(self.rows,11),transform_sha=self.transform),
              dict(next_global_update=7000,last_group_lrs=[.00002],policy_sha=G.sha(Path(b.__file__))),cuda=False)
        self.initial={**self.base_data,'optimizer':torch.load(self.dumps(self.base_data['optimizer']),weights_only=True)}
        self.check={'deadline':time.monotonic()+120,'disk_cap':4<<20}

    def dumps(self,obj):
        import io
        f=io.BytesIO();torch.save(obj,f);f.seek(0);return f

    def job(self,prior=10,name='one',prep=None,**extras):
        block=self.r/name/'block-20';out=block/'fit';out.mkdir(parents=True)
        permit=dict(task_id='b-test-'+name,run_token=uuid.uuid4().hex,recipe_sha256=self.ident['spec_sha'],
            continuation_protocol_sha256=self.ident['spec_sha'],runner_sha256=self.ident['source_sha'],
            boundary_reader_sha256=G.sha(Path(R.__file__)),epoch_hold_feature_authorization=AUTH,prior_epoch=prior,
            target_epoch=20,segment_gpu_seconds=7500,previous_total_gpu_seconds=0,previous_total_cpu_core_s=0,previous_total_wall_s=0,
            prior_kind='sealed_rolling_resume' if prior>10 else 'sealed_ordinary_boundary',
            owner_approval='Sentinel_'+uuid.uuid4().hex,prior_checkpoint_sha256='f'*64,output=str(out),**extras)
        ctl=EpochControl(block/'epoch-control',permit);ctl.prepare()
        b.tick(block/'fit.permit.json',permit)
        if prep is not None:prep(ctl,permit)
        ctl.first_epoch(prior+1)
        return ctl,permit,out

    def request(self,ctl,epoch,change=None):
        now=int(time.time())
        q=dict(ctl.identity,scope=SCOPE,owner_authorization='Sentinel_'+'f'*32,
                 request_nonce=uuid.uuid4().hex,target_epoch=epoch,issued_unix=now,expires_unix=now+600)
        q.update(change or {})
        f=self.home/(q['request_nonce']+'.json')
        f.write_text(json.dumps(q));f.chmod(0o600);before=f.stat().st_mode
        result=ctl.submit(f,G.sha(f))
        self.assertEqual(f.stat().st_mode,before)
        self.assertNotEqual(f.stat().st_ino,ctl.request.stat().st_ino)
        return result

    def end(self,ctl,p,out,epoch,previous=None,*,fail=None,window=None):
        for v in self.opt.state.values():v['step'].fill_(epoch*700-1)  # advance one real CPU step at the end clock
        step(self.model,self.opt,epoch*700-1)
        def independent(x,w):
            if fail is not None:return fail(x,w)
            q=R.verify_checkpoint(torch,x,w,p,self.initial,self.base_meta,self.rows,self.transform,require_cuda=False)
            rv=dict(q,fit_invocation='lab-cpu-'+p['run_token'])
            b.tick(ctl.dir/'verified'/f'epoch-{epoch:02d}.json',rv)
            return rv
        ans=b.save_rolling(out,epoch,self.model,self.opt,self.ident,rs,self.rows,p['prior_checkpoint_sha256'],
                  self.check,full=epoch==20,expected=previous,cuda=False,independent=independent)
        return ans,ctl.boundary(epoch,ans,ans['independent'],out/'latest.ckpt',final_pair='e'*64 if epoch==20 else None,window=window)

    def close(self, ctl,p,out,saved,status):
        from b_day_window import WINDOW_STOP
        safe=status in (STOP,WINDOW_STOP)
        v=ctl.dir/'verified'/f"epoch-{saved['epoch']:02d}.json"
        rr=dict(epoch=saved['epoch'],update=saved['epoch']*700,sha256=saved['sha256'],reader_sha256=G.sha(v),
                file=str(out/'latest.ckpt'),fit_permit_sha256=G.sha(out.parent/'fit.permit.json'))
        z=dict(outcome=status,exit_code=int(not safe),gpu_released=True,
             epoch=saved['epoch'] if safe else 20,updates=saved['epoch']*700 if safe else None,
             intentional_stop_sha256=G.sha(ctl.receipt) if safe else None,
             invocation={'invocation':'lab-cpu-'+p['run_token']},
             actual_gpu_lock_s=1.,actual_cpu_core_s=1.,actual_wall_s=1.,actual_train_slice_lease_s=2.,
             conservative_training_cpu_debit_s=2.,last_eligible_verified_rolling=rr)
        b.tick(out.parent/'fit-release.json',z)
        return dict(prior_rolling_release_sha256=G.sha(out.parent/'fit-release.json'),
                    prior_readback_sha256=G.sha(v),prior_fit_permit_sha256=rr['fit_permit_sha256'],
                    prior_checkpoint=str(out/'latest.ckpt'),checkpoint_sha256=saved['sha256'])

    def restore(self, ctl,p,from_):
        p.update(dict(prior_checkpoint_sha256=from_['checkpoint_sha256'],**{k:v for k,v in from_.items() if k!='checkpoint_sha256'}))
        p['previous_total_gpu_seconds']=2
        bv=b.validate_rolling
        def fixture_validator(st,i,e,r,t,**_):return bv(st,i,e,r,t,require_cuda=False)
        with patch.object(b,'validate_rolling',fixture_validator):
            data,_,old=b.latest_payload(p,None,None,self.ident,self.rows,rs)
        self.assertFalse(old)
        resume,opt=make_model()
        rs.restore_values(resume,opt,data,self.ident,lambda *a:None)
        rs.restore_rng(data,cuda=False)
        return data,resume,opt

    def test_late_crossed_expired_malformed_and_duplicate_requests(self):
        ctl,p,out=self.job()
        now=int(time.time())
        for epoch,c in [(10,None),(21,None),(11,{'run_token':'f'*32}),(11,{'recipe_sha256':'a'*64}),
                        (11,{'expires_unix':now-1}),(11,{'scope':'v0'}),(True,None)]:
            with self.assertRaises(ValueError):self.request(ctl,epoch,c)
        a,h=self.end(ctl,p,out,11)
        self.assertIsNone(h)
        with self.assertRaises(ValueError):self.request(ctl,11)
        self.request(ctl,12)
        with self.assertRaises(FileExistsError):self.request(ctl,13)
        q,h=self.end(ctl,p,out,12,a)
        self.assertEqual(h['outcome'],STOP)
        self.assertEqual(h['absolute_update'],8400)
        self.assertTrue(h['no_next_update'])
        self.assertFalse(h['H600_read'])
        with self.assertRaises(ValueError):self.request(ctl,13)

    def test_after_live_request_expires_before_boundary_continues_without_hold(self):
        ctl,p,out=self.job()
        self.request(ctl,11)
        later=int(time.time())+700
        with patch('b_epoch_hold.time.time',return_value=later):
            a,h=self.end(ctl,p,out,11)
        self.assertIsNone(h)
        self.assertEqual(ctl._state()['active_epoch'],12)
        self.assertFalse(ctl.request.exists())
        self.assertEqual(len(list(ctl.dir.glob('expired-*-original.json'))),1)
        self.request(ctl,12)

    def parent_exit(self,ctl,p,out,*,observed_unix,expect):
        # Actual staged day_run, only mock physical GPU child receipt and actual systemd E10 gate.
        # Verify route/release ordering: no E20 reader, forward, or scorer is called on a safe stop.
        import dispatch_b50_block as dispatch
        import b50_e20_authority as auth
        from contextlib import ExitStack
        from b_day_window import decision
        block=out.parent
        release=dict(fit_permit_sha256=G.sha(block/'fit.permit.json'))
        state=self.home/'queue.json'
        b.tick(state,dict(tasks=[dict(spec=dict(id=auth.AFTER),status='done',release_proof=dict(safe=True))]))
        calls=[]
        def actual_saved_fit(epoch,phase,directory):
            calls.append(phase)
            if (epoch,phase,directory)!=(20,'fit',block):raise AssertionError('must not do forward')
            return 0
        with ExitStack() as stack:
            for mod,k,v in [(dispatch,'run',actual_saved_fit),
                            (auth,'BLOCK',block),(auth,'STATE',state),(auth,'lease',lambda:None),
                            (auth,'resolve_release',lambda *a:release),(auth,'signed',lambda *a:{}),
                            (auth,'independent_ready',lambda *a:{}),(auth,'queue_lock_age',lambda:0.0),
                            (auth,'decision',lambda *a,**kw:decision(*a,now=observed_unix,**kw)),
                            (auth,'gated_reader',lambda stage,pin:calls.append(stage))]:
                stack.enter_context(patch.object(mod,k,v))
            self.assertEqual(auth.day_run('f'*64),0)
        r=G.read(block/'complete.json')
        self.assertEqual(r['outcome'],expect)
        self.assertFalse(r['H600_read'])
        self.assertFalse((block/'eval').exists())
        self.assertFalse((block/'h-forward-start.json').exists())
        self.assertFalse((block/'milestone-readback-release.json').exists())
        return calls

    def test_actual_downstream_entry_skips_all_eval_on_verified_hold(self):
        from b_day_window import FROZEN_WINDOW,ts
        ctl,p,out=self.job(day_window=FROZEN_WINDOW)
        self.request(ctl,11);a,h=self.end(ctl,p,out,11)
        self.close(ctl,p,out,a,STOP)
        self.assertEqual(self.parent_exit(ctl,p,out,observed_unix=ts(15),expect=STOP),['prior','fit'])
        self.assertTrue(G.read(out.parent/'complete.json')['verified_gpu_release'])

    def test_actual_deadline_hold_secure_save_then_cpu_resume_no_eval(self):
        from b_day_window import FROZEN_WINDOW,WINDOW_STOP,decision,ts
        from b_epoch_hold import released_window
        ctl,p,out=self.job(day_window=FROZEN_WINDOW)
        gate=decision(p,12,600,1399,ts(22)-60)
        a,h=self.end(ctl,p,out,11,window=gate)
        self.assertEqual(h['outcome'],WINDOW_STOP)
        self.assertEqual(h['epoch'],11)
        ref=self.close(ctl,p,out,a,WINDOW_STOP)
        self.assertEqual(released_window(out.parent,p),h)
        self.assertEqual(self.parent_exit(ctl,p,out,observed_unix=ts(15),expect=WINDOW_STOP),['prior','fit'])
        c2,p2,o2=self.job(11,'exact-day-resume',day_window=FROZEN_WINDOW)
        data,m,o=self.restore(c2,p2,ref)
        self.assertEqual(data['scheduler']['next_global_update'],7700)
        self.assertEqual(data['sampler']['epoch_order_sha'],G.order_digest(self.rows,12))
        self.assertEqual({v['step'].item() for v in o.state.values()},{7700})
        # Unsafe GPU lifecycle denial using real release verifier, not a faked positive.
        bad=G.read(out.parent/'fit-release.json');bad['gpu_released']=False
        (out.parent/'fit-release.json').write_text(json.dumps(bad))
        with self.assertRaises(ValueError):released_window(out.parent,p)

    def test_actual_parent_clock_no_admission_no_reader_no_gpu(self):
        from b_day_window import FROZEN_WINDOW,NO_START,ts
        ctl,p,out=self.job(day_window=FROZEN_WINDOW)
        self.assertEqual(self.parent_exit(ctl,p,out,observed_unix=ts(22)-12,expect=NO_START),[])
        self.assertFalse((out/'latest.ckpt').exists())

    def test_two_distinct_normal_holds_and_restore_absolute_cpu_state(self):
        ctl,p,out=self.job(prep=lambda c,p:self.request(c,11))
        a,h=self.end(ctl,p,out,11)
        self.assertTrue(h['no_auto_resume'])
        from_=self.close(ctl,p,out,a,STOP)
        self.assertEqual(released_hold(out.parent,p)['checkpoint'],str(out/'latest.ckpt'))
        c2,p2,o2=self.job(11,'two')
        data,m,o=self.restore(c2,p2,from_)
        self.assertEqual(data['scheduler']['next_global_update'],7700)
        self.assertEqual(data['sampler']['epoch_order_sha'],G.order_digest(self.rows,12))
        expected=step(self.model,self.opt,7700)
        rs.restore_rng(data,cuda=False)
        self.assertEqual(step(m,o,7700),expected)
        self.model,self.opt=m,o
        self.request(c2,12)
        a,h=self.end(c2,p2,o2,12)
        self.assertTrue(h['no_next_update'])
        from_=self.close(c2,p2,o2,a,STOP)
        c3,p3,o3=self.job(12,'three')
        data,m,o=self.restore(c3,p3,from_)
        self.assertEqual(data['scheduler']['next_global_update'],8400)
        self.assertEqual({v['step'].item() for v in o.state.values()},{8400})
        self.assertEqual(data['sampler']['epoch_order_sha'],G.order_digest(self.rows,13))

    def test_bad_independent_read_keeps_previous_inode_and_no_stop(self):
        ctl,p,out=self.job()
        a,h=self.end(ctl,p,out,11)
        self.request(ctl,12)
        def bad(x,w):raise OSError('real independent read failed')
        with self.assertRaisesRegex(OSError,'independent read'):self.end(ctl,p,out,12,a,fail=bad)
        self.assertEqual(G.sha(out/'latest.ckpt'),a['sha256'])
        self.assertFalse(ctl.receipt.exists())
        self.assertEqual(ctl._state()['completed_epoch'],11)

    def test_real_child_sigkill_mid_next_save_retains_e11_and_cold_cpu_resume(self):
        ctl,p,out=self.job()
        a,h=self.end(ctl,p,out,11)
        # An actual separate Linux process is killed after damaged staging write, never after publish.
        child=os.fork()
        if child==0:
            def fatal(x,w):
                with x.open('wb') as f:f.write(b'incomplete');f.flush();os.fsync(f.fileno())
                os.kill(os.getpid(),signal.SIGKILL)
            self.end(ctl,p,out,12,a,fail=fatal)
            os._exit(119)
        _,rc=os.waitpid(child,0)
        self.assertEqual(os.WTERMSIG(rc),signal.SIGKILL)
        self.assertEqual(G.sha(out/'latest.ckpt'),a['sha256'])
        from_=self.close(ctl,p,out,a,'ENGINEERING_OR_RESOURCE_STOP')
        c2,p2,o2=self.job(11,'after')
        # Actual new Python process, not an inherited training object or interpreter.
        import subprocess
        rp=self.home/'next.json'
        c=dict(base=str(self.base.parent),root=str(self.home),ident=self.ident,permit=p2,source=from_,receipt=str(rp))
        f=self.home/'cold-contract.json';f.write_text(json.dumps(c))
        subprocess.run([sys.executable,'-Bu',__file__,'cold-read',str(f)],check=True,timeout=25)
        dx=G.read(rp)
        d=torch.load(out/'latest.ckpt',map_location='cpu',weights_only=True)
        m,o=make_model()
        rs.restore_values(m,o,d,self.ident,lambda *a:None);rs.restore_rng(d,cuda=False)
        self.assertEqual(dx['step'],step(m,o,7700))
        self.assertEqual(dx['prior'],a['sha256'])
        self.assertEqual(dx['next'],G.order_digest(self.rows,12))
        self.assertEqual(set(dx['ages']),{7701.})

def cold_fixture(f):
    c=G.read(f);d=c['permit'];r=c['source']
    b.B=Path(c['base']);b.ROOT=Path(c['root'])
    d.update(dict(prior_checkpoint_sha256=r['checkpoint_sha256'],**{k:v for k,v in r.items() if k!='checkpoint_sha256'}))
    d['previous_total_gpu_seconds']=2
    rows=[{'id':i} for i in range(1400)]
    validate=b.validate_rolling
    def fixture_cpu(st,i,e,r,t,**_):return validate(st,i,e,r,t,require_cuda=False)
    with patch.object(b,'validate_rolling',fixture_cpu):
        st,_,old=b.latest_payload(d,None,None,c['ident'],rows,rs)
    if old:raise ValueError('wrong CPU fixture boundary')
    m,o=make_model()
    rs.restore_values(m,o,st,c['ident'],lambda *a:None);rs.restore_rng(st,cuda=False)
    actual=step(m,o,7700)
    b.tick(c['receipt'],dict(step=actual,prior=G.sha(d['prior_checkpoint']),
                  next=st['sampler']['epoch_order_sha'],ages=[v['step'].item() for v in o.state.values()]))

if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1)
    if len(sys.argv)==3 and sys.argv[1]=='cold-read':cold_fixture(sys.argv[2]);raise SystemExit(0)
    unittest.main(verbosity=2)
