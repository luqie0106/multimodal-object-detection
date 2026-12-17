import copy,unittest
from install_gate import *

def state():
 q={'paused':False,'tasks':[{'spec':{'id':'unchanged'}} for i in range(86)]}
 q['tasks'][79]={'spec':{'id':'astra-dense1400-20261217a'},'status':'running','stage':0}
 q['tasks'][81]={'spec':{'id':ID,'gpu':False,'terminal_receipt':str(HERE/'complete.json'),'stages':[
   {'argv':ORIGINAL[:],'resume_argv':ORIGINAL[:],'name':'recover_existing_a700_endpoints'}]},'status':'queued','stage':0}
 q['tasks'][82]={'spec':{'id':'astra-k-transfer-20261217a'},'status':'queued','stage':0}
 return q

class Installed(unittest.TestCase):
 def test_only_82_argv_then_exact_restore(self):
  old=state();q=copy.deepcopy(old)
  mutate(q,'check'); self.assertEqual(q,old)
  mutate(q,'apply');p=copy.deepcopy(q)
  p['tasks'][81]['spec']['stages']=old['tasks'][81]['spec']['stages']
  self.assertEqual(p,old)
  mutate(q,'rollback');self.assertEqual(q,old)
 def test_no_live_or_ambiguous_dispatch(self):
  for k in ('running','failed','done'):
   q=state();q['tasks'][81]['status']=k
   with self.assertRaises(AssertionError):mutate(q,'apply')
  q=state();q['paused']=True
  with self.assertRaises(AssertionError):mutate(q,'apply')
  q=state();q['tasks'][81]['stage']=1
  with self.assertRaises(AssertionError):mutate(q,'apply')
  q=state();q['tasks'][82]['spec']['id']='unexpected'
  with self.assertRaises(AssertionError):mutate(q,'apply')
 if __name__=='__main__': pass
