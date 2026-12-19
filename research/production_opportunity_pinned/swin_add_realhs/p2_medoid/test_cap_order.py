"""Test the altered native sequencing only, with no queue, candidate, or GPU work."""
import copy,unittest
from unittest.mock import patch
import cap_order as m

ID='p2-medoid-lb-realhs-20261218a-after-sam-cap-recovery-after-edge'
H='c'*64
E='d'*64
B='e'*64
A='a'*64
Z='f'*64
S=dict(id=ID,authorization=m.NEW_APPROVAL,gpu=False)
T=dict(scope=m.SCOPE,new_owner_approval=m.NEW_APPROVAL,historical_explicit_production_owner_approval='Sentinel_54ebf6c2abb48191bde0ebb992a572d5',
       previous_terminal_sha256=m.PRIOR_HASHES['complete.json'],e7_production_plan_sha256=m.E7_PLAN,
       gpu_total_s=900,logical_slot=168,attempt_ordinal=15,edge_resume_close_sha256=m.EDGE_SHA)
W=dict(outcome='EDGE_R1_COMPLETE',edge_task=184,hold_task=185,edge_rank=[168,13],
  permit_owner=m.EDGE_OWNER,manual_hold=True,actual_gpu_and_replay_locks_free=True,compute_apps=[],
  extract_terminal_sha256=E,hold_terminal_sha256=B,score_terminal_sha256=A,result_sha256=Z)

class Order(unittest.TestCase):
    def setUp(self):
        self.q=dict(tasks=[dict(spec=dict(id=str(i)),status='done') for i in range(1,186)],
                paused=False,pause_policy=dict(system=None),release_fence=dict(id=ID,token='t',gpu=False,pgid=100))
        r=self.q['tasks']
        r[169].update(spec=dict(id=m.C4_ID),status='queued')
        r[174].update(spec=dict(id='astra-codetr-b50-e20-rolling-20261219a'),status='queued')
        for i,name,j in m.PREDECESSOR_WINDOW:
            ext=dict(status='done',exit_code=0,formal_terminal=dict(kind='fresh'))
            if i==177:
                ext.update(status='failed',exit_code=1,task_outcome='ENGINEERING_FAILURE',
                     formal_terminal=dict(kind='fresh',sha256=m.PRIOR_HASHES['complete.json']))
            r[i-1].update(spec=dict(id=name),logical_slot=168,attempt_ordinal=j,release_proof=dict(safe=True),**ext)
        r[183].update(edge_resume_owner=m.EDGE_OWNER,formal_terminal=dict(kind='fresh',sha256=E))
        r[184].update(formal_terminal=dict(kind='fresh',sha256=B))
        r.append(dict(spec=S,status='running',pid=100,run_token='t',logical_slot=168,attempt_ordinal=15,
                       medoid_cap_authority_sha256=H,e7_owner_plan=m.E7_PLAN,recovers_medoid_dispatch_id=m.PRIOR_ID))
        self.w=copy.deepcopy(W)
    def validate(self,t=T):
        def verify(path,h):
            expected={'edge-r1-actual-close.json':m.EDGE_SHA,'score-terminal.json':A,'result.json':Z}
            if h!=expected[path.name]:raise ValueError('not genuine proof SHA')
            return path
        def read(path):
            if path.name=='edge-r1-actual-close.json':return self.w
            if path.name=='score-terminal.json':return dict(outcome='COMPLETE',exit_code=0,result_sha=Z)
            raise ValueError(path)
        with patch.object(m,'check',verify),patch.object(m,'read',read):
            return m.validate_cap_order(self.q,S,t,H,'t',100)
    def test_good(self):
        self.assertEqual(self.validate()['rank'],[168,15])
    def test_fields(self):
        for k,v in [('edge_resume_close_sha256','bad'),('attempt_ordinal',13),('gpu_total_s',901)]:
            with self.subTest(k=k),self.assertRaises(ValueError):self.validate(dict(T,**{k:v}))
    def test_proofs(self):
        for i,k,v in [(177,'release_proof',dict(safe=False)),(180,'status','running'),(182,'status','queued'),
             (184,'formal_terminal',dict(kind='fresh',sha256='not-edge')),(185,'formal_terminal',dict(kind='stale')),
             (186,'pid',200),(175,'status','failed'),(170,'status','done')]:
            with self.subTest(i=i,k=k),self.assertRaises(ValueError):
                x=self.q['tasks'][i-1];b=copy.deepcopy(x)
                try:x[k]=v;self.validate()
                finally:x.clear();x.update(b)
    def test_stale_cpu(self):
        self.w['score_terminal_sha256']='bad'
        with self.assertRaises(ValueError):self.validate()

if __name__=='__main__':unittest.main(verbosity=2)
