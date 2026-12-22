import unittest
from copy import deepcopy
from decimal import Decimal
from decision import decide, parse

def fixture(d0=.01,d1=-.005,win0=0,unknown=0):
    outcome = ('HOLD_INCOMPLETE_OR_AMBIGUOUS' if unknown else
               ('ALLOW_CONDITIONALLY' if max(d0,d1)>0 or win0 else
                'STOP_BOTH_NONPOSITIVE_AND_ZERO_TRUE_CLUSTER_WINS'))
    return {'schema':'N3A_E05_PROVENANCE_GATE_V1',
        'decision':outcome,'allow_conditionally':outcome=='ALLOW_CONDITIONALLY','unknown':unknown,
        'pools': {pool:{'delta_pp':Decimal(str(d))}
                  for pool,d in (('P13E2',d0),('P2E2',d1))},
        'source_clusters': {
            pool:{cut:{'known_true_extra_winners':win0 if pool=='P13E2' and cut=='0.85' else 0,
                       'unknown_relevant':unknown if pool=='P2E2' and cut=='0.75' else 0}
                  for cut in ('0.75','0.85')}
            for pool in ('P13E2','P2E2')}}

U = {g:'SCORED_COMPLETE' for g in ('N1a','N1b','N2a','N2b')}
B = dict(remaining_seconds=8000,whole_group_seconds=6000,available_bytes=50*1024**3,
         whole_group_bytes=20*1024**3,disk_floor_bytes=10*1024**3)
class Cases(unittest.TestCase):
    def test_matrix(self):
        cases=[
            (None,U,B,False,'WAIT_RESULTS'), ({},U,B,False,'ERROR_RECEIPT'),
            (fixture(0,-.003),U,B,False,'SKIP_SCIENCE'),
            (fixture(0,0),U,B,False,'SKIP_SCIENCE'),
            (fixture(-.001,-.003,1),U,B,False,'NOMINATE_R5'),
            (fixture(.000000001,0),U,B,False,'NOMINATE_R5'),
            (fixture(.01,-1,2,1),U,B,False,'WAIT_ATTRIBUTION'),
            (fixture(0,-1,0,1),U,B,False,'WAIT_ATTRIBUTION'),
            (fixture(),dict(U,N1b='WAIT_CPU_SCORE'),B,False,'WAIT_PRIORITY_PLAN'),
            (fixture(),dict(U,N2b='WHOLE_GROUP_NOT_STARTED_AND_WITHDRAWN'),B,False,'NOMINATE_R5'),
            (fixture(),U,B,True,'WAIT_PRODUCTION'),
            (fixture(),U,B,None,'WAIT_PRODUCTION'),
            (fixture(),U,None,False,'WAIT_BUDGET'),
            (fixture(),U,dict(B,remaining_seconds=5999),False,'WAIT_WHOLE_GROUP_BUDGET'),
            (fixture(),U,dict(B,available_bytes=29*1024**3),False,'WAIT_WHOLE_GROUP_BUDGET'),
        ]
        for c in cases:
            with self.subTest(case=c[-1]): self.assertEqual(decide(*c[:4]),c[4])
    def test_corrupt(self):
        for s in ('{"x":NaN}','{"x":true,"x":false}','{"x":Infinity}'):
            with self.assertRaises(ValueError):parse(s)
        r=fixture()
        r['source_clusters']['P13E2']['0.75']['known_true_extra_winners']=True
        self.assertEqual(decide(r,U,B,False),'ERROR_RECEIPT')
        r=fixture()
        del r['source_clusters']['P2E2']['0.85']
        self.assertEqual(decide(r,U,B,False),'ERROR_RECEIPT')
