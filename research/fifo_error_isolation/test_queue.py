import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

D=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('fifo_candidate',D/'queue.py')
q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)

class Fixture(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.d=Path(self.tmp.name).resolve();self.root=self.d/'q'
  self.before=patch.object(q.release,'before',lambda g:{'gpu_task':g})
  self.after=patch.object(q.release,'probe',lambda *_:{'safe':True,'tested':'mock driver/systemd'})
  self.before.start();self.after.start()
  self.addCleanup(self.tmp.cleanup);self.addCleanup(self.before.stop);self.addCleanup(self.after.stop)
 def cli(self,*a,ok=True):
  v=subprocess.run([sys.executable,str(D/'queue.py'),'--root',str(self.root),*a],capture_output=True,text=True)
  self.assertEqual(v.returncode==0,ok,v.stderr)
  return v
 def add(self,n,code='pass',*,terminal=True,**settings):
  path=self.d/f'{n}.json'
  spec={'id':n,'cwd':str(self.d),'directory':str(self.d/n),'gpu':False,'authorized':True,
        'stages':[{'name':'stage','argv':[sys.executable,'-c',code]}],**settings}
  if terminal:spec['terminal_receipt']=str(self.d/(n+'-done.json'))
  path.write_text(json.dumps(spec));self.cli('add',str(path))
 def state(self):return json.loads((self.root/'state.json').read_bytes())
 def body(self,n,outcome='COMPLETE',extra='',rc=0):
  return f'from pathlib import Path; import sys,json; Path({str(self.d/(n+"-done.json"))!r}).write_text(json.dumps({{"outcome":{outcome!r},"exit_code":{1 if outcome=="ENGINEERING_STOP" else 0}}})); {extra or "pass"}; sys.exit({rc})'
 def test_independent_wrapper_zero_formal_failure_and_legacy_display(self):
  self.add('medoid',self.body('medoid','ENGINEERING_STOP'))
  self.add('later',self.body('later'),after=['medoid'])
  q.tick(self.root,None)
  self.assertFalse(self.state()['paused'])
  self.assertEqual(self.state()['tasks'][0]['task_outcome'],'ENGINEERING_FAILURE')
  self.assertEqual(self.state()['tasks'][0]['exit_code'],0)
  self.assertTrue(list((self.d/'medoid').glob('*.attempt-*.json')))
  q.tick(self.root,None)
  self.assertEqual(self.state()['tasks'][1]['task_outcome'],'COMPLETED')
  v=self.state();v['tasks'][0].update(status='done');v['tasks'][0].pop('task_outcome')
  # Read-only reclassification of an old wrapper "done" does not edit history.
  p=self.d/'legacy.json';p.write_text(json.dumps(v));before=p.read_bytes()
  x=subprocess.check_output([sys.executable,str(D/'terminal_status.py'),str(p)])
  self.assertEqual(json.loads(x)['tasks'][0]['display_outcome'],'LEGACY_ENGINEERING_FAILURE')
  self.assertEqual(before,p.read_bytes())
 def test_scoped_asset_block_independent_keeps_fifo(self):
  self.add('broken','raise RuntimeError("boom")')
  out=self.d/'w';out.write_bytes(b'fake through missing parent')
  h=hashlib.sha256(out.read_bytes()).hexdigest()
  self.add('dependent',self.body('dependent'),requires_artifacts=[dict(task_id='broken',path=str(out),sha256=h)])
  self.add('independent',self.body('independent'))
  q.tick(self.root,None);q.tick(self.root,None);q.tick(self.root,None)
  self.assertEqual([x['status'] for x in self.state()['tasks']],['failed','blocked','done'])
  self.assertFalse((self.d/'dependent-done.json').exists())
 def test_stale_receipt_never_satisfies_asset_even_if_bytes_match(self):
  self.add('old','pass');(self.d/'old-done.json').write_text('{"outcome":"COMPLETE"}')
  out=self.d/'w';out.write_bytes(b'existing')
  self.add('next',self.body('next'),requires_artifacts=[dict(task_id='old',path=str(out),sha256=hashlib.sha256(out.read_bytes()).hexdigest())])
  q.tick(self.root,None);q.tick(self.root,None)
  a,b=self.state()['tasks'];self.assertEqual(a['formal_terminal']['kind'],'stale_or_reused')
  self.assertEqual(a['task_outcome'],'EXECUTION_DONE_UNVERIFIED')
  self.assertEqual(b['status'],'blocked')
 def test_good_fresh_signed_artifact_and_tamper_failure(self):
  p=self.d/'seal';asset=b'correct';good=hashlib.sha256(asset).hexdigest()
  self.add('x',self.body('x',extra=f"Path({str(p)!r}).write_bytes({asset!r})"))
  check=[dict(task_id='x',path=str(p),sha256=good)]
  self.add('takes',self.body('takes'),requires_artifacts=check)
  self.add('detects',self.body('detects'),requires_artifacts=check)
  q.tick(self.root,None);q.tick(self.root,None)
  (self.d/'x-done.json').write_text('{"outcome":"COMPLETE","new":true}')
  q.tick(self.root,None)
  self.assertEqual([x['status'] for x in self.state()['tasks']],['done','done','blocked'])
 def test_unsafe_keeps_gpu_handle_pauses_then_verified_drain_no_autoresume(self):
  # Real flock with a temp lock, mock actual nvidia/systemd hardware response.
  p=self.d/'gpu.lock';p.touch()
  self.add('unsafe',self.body('unsafe'),gpu=True);self.add('next',self.body('next'))
  with patch.object(q,'GPU_LOCK',str(p)):
   with patch.object(q.release,'probe',lambda *_:{'safe':False,'gpu':['active']}):
    lease=q.tick(self.root,None)
    self.assertIsNotNone(lease)
    self.assertIsNone(q.acquire())
    self.cli('resume',ok=False)
   q.tick(self.root,lease)
   self.assertTrue(lease.closed)
   s=self.state();self.assertTrue(s['paused']);self.assertNotIn('release_fence',s)
   self.assertEqual(s['tasks'][1]['status'],'queued')
   self.cli('resume');q.tick(self.root,None)
   self.assertEqual(self.state()['tasks'][1]['status'],'done')
 def test_manual_pause_survives_failed_entry_skip_and_readback(self):
  self.add('x','raise RuntimeError()');self.add('y',self.body('y'))
  self.cli('pause');q.tick(self.root,None)
  self.assertTrue(self.state()['pause_policy']['manual'])
  self.assertFalse((self.d/'x').exists())
  self.cli('resume');q.tick(self.root,None)
  self.cli('pause');self.cli('skip','x')
  self.assertTrue(self.state()['paused']);q.tick(self.root,None)
  self.assertEqual(self.state()['tasks'][1]['status'],'queued')
  self.cli('resume');q.tick(self.root,None)
  self.assertEqual(self.state()['tasks'][1]['status'],'done')
 def test_restart_state_reread_no_implicit_rerun_even_with_old_success_file(self):
  self.add('x',self.body('x'));self.add('y',self.body('y'))
  with q.state(self.root) as d:
   d['tasks'][0]['status']='running'
   d['release_fence']={'id':'x','baseline':{'gpu_task':False},'token':'old','gpu':False}
  (self.d/'x-done.json').write_text('{"outcome":"COMPLETE"}')
  with q.state(self.root) as d:q.rehydrate(d)
  self.assertTrue(self.state()['paused'])
  q.tick(self.root,None); self.assertNotIn('release_fence',self.state())
  self.assertTrue(self.state()['paused'])
  self.cli('resume');q.tick(self.root,None)
  a,b=self.state()['tasks']
  self.assertEqual(a['task_outcome'],'INTERRUPTED_NO_AUTORETRY')
  self.assertEqual(b['status'],'done')
  self.assertFalse((self.d/'x').exists())
  self.cli('retry','x',ok=False)
 def test_legacy_automatic_restart_request_is_not_authorized_retry(self):
  self.add('x',self.body('x'))
  with q.state(self.root) as d:
   d['tasks'][0].update(resume=True,restart_recoveries=1)
  with q.state(self.root) as d:q.rehydrate(d)
  self.assertTrue(self.state()['paused'])
  self.assertEqual(self.state()['tasks'][0]['task_outcome'],'LEGACY_RECOVERY_NOT_STARTED')
  self.cli('resume');q.tick(self.root,None)
  self.assertFalse((self.d/'x').exists())
 def test_original_manual_pause_and_history_no_migration_rewrite(self):
  self.add('x',self.body('x'))
  with q.state(self.root) as d:
   d.pop('pause_policy');d['paused']=True;d['tasks'][0].update(status='done')
  with q.state(self.root) as d:q.rehydrate(d)
  self.assertTrue(self.state()['paused']);self.assertEqual(self.state()['tasks'][0]['status'],'done')

class BoundaryProof(unittest.TestCase):
 def test_populated_new_user_service_and_gpu_app_each_fail_closed(self):
  expected={'gpu_task':True,'active_services':{'owner.service':['i','cg','1','0']},
            'gpu':{'devices_mib':{'GPU-test':12},'compute_apps':[]}}
  with patch.object(q.release,'worker_children',lambda _:[]):
   with patch.object(q.release,'units',return_value=dict(expected['active_services'],**{'unclassified.service':['j','cg2','2','0']})):
    with patch.object(q.release,'gpu_snapshot',return_value=expected['gpu']):
     self.assertFalse(q.release.after(expected,None,'token')['safe'])
   with patch.object(q.release,'units',return_value=expected['active_services']):
    with patch.object(q.release,'gpu_snapshot',return_value={'devices_mib':{'GPU-test':900},'compute_apps':[['GPU-test',2]]}):
     self.assertFalse(q.release.after(expected,None,'token')['safe'])
    with patch.object(q.release,'gpu_snapshot',return_value=expected['gpu']):
     self.assertTrue(q.release.after(expected,None,'token')['safe'])
 def test_direct_group_or_reparented_token_is_independent_evidence(self):
  h={'gpu_task':True}
  with patch.object(q.release.os,'killpg',return_value=None):
   self.assertFalse(q.release.after(h,1,'tok')['safe'])
  with patch.object(q.release,'worker_children',return_value=[101]):
   self.assertFalse(q.release.after(h,None,'tok')['safe'])
 def test_l_order_terminal_not_success_and_independent_release_is_required(self):
  from l_fence_proposal import NAMES,order_only_l
  t=[{'spec':{'id':f"old-{i}"},'status':'done'} for i in range(165)]
  t += [{'spec':{'id':NAMES[0]},'status':'skipped'},{'spec':{'id':NAMES[1]},'status':'failed'},
        {'spec':{'id':'fresh-l'},'status':'running'}]
  obj={'tasks':t,'paused':False}
  ok={'locked':True,'compute_apps':[],'drained':{n:True for n in NAMES}}
  self.assertEqual(order_only_l(obj,'fresh-l',ok),t[-1])
  self.assertRaises(ValueError,order_only_l,obj,'fresh-l',ok|{'compute_apps':['anything']})
  t[165]['status']='running'
  self.assertRaises(ValueError,order_only_l,obj,'fresh-l',ok)

if __name__=='__main__':unittest.main()
