import copy,unittest
from transport_gate import *
import terminal_status_live_copy as live_status

def fixture():
 note={'approval':AUTH,'unit':UNIT,'exit':1,'result':'PARTIAL','receipt_sha256':'test_complete','begin':100,'end':106}
 primary={'source_sha256':SOURCE,'result':'COMPLETE','emitted':{'primary':PRIMARY},'gpu_lock_seconds':0}
 r={'approval':AUTH,'unit':UNIT,'result':'PARTIAL','original_receipt_sha256':BASE,'original_limit':LIMITS,
    'asset_sha':{PRIMARY_PATH:PRIMARY,PRED_PATH:'pred'},'no_retraining':True,'no_test1000':True,'no_production':True,
    'cumulative':{'cpu_core_seconds':2500,'wall_seconds':2300,'gpu_lock_seconds':230,'new_disk':300000},
    'cpu_core_seconds':100,'wall_seconds':100,'gpu_lock_seconds':17,'ram_peak':2500000000,'swap_peak':'0',
    'memory_events':'oom 0\noom_kill 0\n','phases':{'export-dcr':{'name':'export-dcr','process_peak_gpu_mib':570,
        'cpu_s':5,'wall_s':6,'exit':1,'error':"AssertionError(('formal group process exit', 1))"}},
    'gpu_seconds':{'dcr':17},'errors':[]}
 base={'cpu_core_seconds':2000,'wall_seconds':1800,'gpu_lock_seconds':213}
 pred={'scope':'H600','images':600,'predictions':dict.fromkeys(range(22),'p')}
 m={'assets':'pred','groups':{p+'/'+a:1 for p in ('P2E2','P13E2') for a in ('F_A','DENSE','RF01','DENSE+RF01')}}
 return [note,r,base,pred,m,primary,[ID],True,{'complete':'test_complete','base':BASE,'pred':'pred',
             'metrics':PRIMARY,'complete_mtime':105},107]

class Contract(unittest.TestCase):
 def test_verified_partial_transport_not_success(self):
  data=fixture()
  self.assertEqual(contract(*data),'PARTIAL')
  self.assertEqual(live_status.classify({'status':'done','exit_code':0},data[1]),'EXECUTION_DONE_UNVERIFIED')
 def test_verified_engineering_stop_transport_not_success(self):
  data=fixture();data[0]['result']=data[1]['result']='ENGINEERING_STOP'
  self.assertEqual(contract(*data),'ENGINEERING_STOP')
  self.assertEqual(live_status.classify({'status':'done','exit_code':0},data[1]),'ENGINEERING_FAILURE')
 def test_fail_closed(self):
  cases=[
    (0,'receipt_sha256','stale'),(0,'exit',75),(1,'errors',['unknown supervisory exception']),
    (1,'gpu_seconds',{'dcr':10}),(1,'cumulative',{'cpu_core_seconds':6001,'wall_seconds':2300,'gpu_lock_seconds':230,'new_disk':0}),
    (1,'memory_events','oom 1\noom_kill 1'),(1,'swap_peak','1'),(1,'ram_peak',LIMITS['ram']+1),
    (1,'phases',{'surprise':{}}),(3,'images',599),(4,'assets','unexpected'),(5,'result','STOP'),
    (8,'complete_mtime',95),(8,'metrics','different'),
    (6,None,[ID,'gpu_neighbor']),(7,None,False)]
  for ix,key,new in cases:
   with self.subTest(ix=ix,key=key,new=new):
    data=copy.deepcopy(fixture())
    if key is None:data[ix]=new
    else:data[ix][key]=new
    with self.assertRaises(AssertionError):contract(*data)
 def test_engineering_never_becomes_complete_when_science_receipt_absent(self):
  self.assertEqual(live_status.classify({'status':'done','exit_code':0},None),'EXECUTION_DONE_UNVERIFIED')

if __name__=='__main__':unittest.main()
