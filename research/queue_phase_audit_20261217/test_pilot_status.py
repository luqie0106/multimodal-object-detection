import unittest
from pilot_status import project
from owl_pilot import APPROVAL,FROZEN

class Status(unittest.TestCase):
    def test_exact_terminal_projection(self):
        for state in ('COMPLETE','PARTIAL','FAILED','DEPENDENCY_UNMET'):
            s={'status':state,'assets':{'native':{'sha256':'a'}}}
            f={'phase_sha':'a','phase_outcome':state,'outcome':'ENGINEERING_STOP' if state=='FAILED' else state,
               'approval':APPROVAL,'manifest_sha':FROZEN,'assets':s['assets']}
            self.assertEqual(project('done',s,'a',f,True,True),(state,None,True))
            for field in f:
                v={**f,field:'not-the-same'}
                self.assertEqual(project('done',s,'a',v,True,True)[0],'UNVERIFIED_RECEIPT_CONFLICT',field)

    def test_invalid_or_premature_is_not_a_receipt(self):
        self.assertEqual(project('done',{'status':'CPU_RUNNING'},'a',{'phase_outcome':'COMPLETE'},True,False)[0],
                         'UNVERIFIED_RECEIPT_CONFLICT')
        self.assertEqual(project('done',{'status':'COMPLETE'},'a',None,True,True)[0],
                         'UNVERIFIED_RECEIPT_CONFLICT')

    def test_gap_and_orphan_preserve_honest_status(self):
        cases=(('done',{'status':'COMPLETE'},True,'TERMINAL_RECEIPT_NEEDS_REPUBLICATION'),
               ('done',{'status':'CPU_RUNNING'},True,'UNRECONCILED_ENGINEERING_FAILURE'),
               ('done',{'status':'CPU_PENDING'},False,'CPU_PENDING'),
               ('queued',None,True,'GPU_PENDING'),('done',None,True,'UNVERIFIED'))
        for transport,j,exited,want in cases:
            self.assertEqual(project(transport,j,None,None,False,exited)[0],want)
