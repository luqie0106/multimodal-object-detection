import copy,unittest
from transport_gate import *
import terminal_status_live_copy as live_status

def fixture():
 note={'approval':AUTH,'unit':UNIT,'exit':1,'result':'PARTIAL','receipt_sha256':'test_complete','begin':100,'end':106}
 first={'source_sha256':CPU_FIRST_SOURCE,'result':'ENGINEERING_STOP','emitted':{},'gpu_lock_seconds':0,
    'cpu_core_seconds':10,'wall_seconds':11,'new_disk':40,'ram_peak':280,'swap_max':0}
 primary={'source_sha256':SOURCE,'result':'COMPLETE','emitted':{'primary':PRIMARY},'gpu_lock_seconds':0,
    'cpu_core_seconds':20,'wall_seconds':22,'new_disk':80,'ram_peak':280,'swap_max':0}
 r={'approval':AUTH,'unit':UNIT,'result':'PARTIAL','original_receipt_sha256':BASE,'original_limit':LIMITS,
    'asset_sha':{PRIMARY_PATH:PRIMARY,PRED_PATH:PRED},'no_retraining':True,'no_test1000':True,'no_production':True,
    'cpu_sidecar_receipt_sha256':CPU_FIRST,'cpu_primary_rescue_sha256':CPU_PRIMARY,
    'cumulative':{'cpu_core_seconds':2130,'wall_seconds':1933,'gpu_lock_seconds':230,'new_disk':1120},
    'cpu_core_seconds':100,'wall_seconds':100,'gpu_lock_seconds':17,'new_disk':500,
    'ram_peak':2500000000,'swap_peak':'0',
    'memory_events':'oom 0\noom_kill 0\n','phases':{'export-dcr':{'name':'export-dcr','process_peak_gpu_mib':570,
        'cpu_s':5,'wall_s':6,'exit':1,'error':"AssertionError(('formal group process exit', 1))"}},
    'gpu_seconds':{'dcr':17},'errors':[]}
 base={'cpu_core_seconds':2000,'wall_seconds':1800,'gpu_lock_seconds':213,'new_disk':500}
 pred={'scope':'H600','images':600,'predictions':dict.fromkeys(range(22),'p')}
 m={'assets':PRED,'groups':{p+'/'+a:1 for p in ('P2E2','P13E2') for a in ('F_A','DENSE','RF01','DENSE+RF01')}}
 return [note,r,base,pred,m,(first,primary),[ID],True,
   {'complete':'test_complete','base':BASE,'pred':PRED,'metrics':PRIMARY,'complete_mtime':105,
    'first_sidecar':CPU_FIRST,'primary_sidecar':CPU_PRIMARY,'k_spec':K_SPEC,'k_control':K_CONTROL,'k_score':K_SCORE},
   107,1]

class Contract(unittest.TestCase):
 def test_verified_partial_transport_not_success(self):
  data=fixture()
  self.assertEqual(contract(*data),'PRIMARY_ONLY')
  self.assertEqual(live_status.classify({'status':'done','exit_code':0},data[1]),'EXECUTION_DONE_UNVERIFIED')
 def test_verified_engineering_stop_transport_not_success(self):
  data=fixture();data[0]['result']=data[1]['result']='ENGINEERING_STOP'
  self.assertEqual(contract(*data),'PRIMARY_ONLY')
  self.assertEqual(live_status.classify({'status':'done','exit_code':0},data[1]),'ENGINEERING_FAILURE')
 def test_fail_closed(self):
  cases=[
    (0,'receipt_sha256','stale'),(0,'exit',75),(1,'errors',['unknown supervisory exception']),
    (1,'gpu_seconds',{'dcr':10}),(1,'cumulative',{'cpu_core_seconds':6001,'wall_seconds':2300,'gpu_lock_seconds':230,'new_disk':0}),
    (1,'memory_events','oom 1\noom_kill 1'),(1,'swap_peak','1'),(1,'ram_peak',LIMITS['ram']+1),
    (1,'phases',{'surprise':{}}),(3,'images',599),(4,'assets','unexpected'),(1,'cpu_sidecar_receipt_sha256','wrong'),
    (8,'complete_mtime',95),(8,'metrics','different'),
    (6,None,[ID,'gpu_neighbor']),(7,None,False),
    (8,'k_control','wrong'),(8,'k_score','wrong'),(8,'k_spec','wrong'),(8,'first_sidecar','wrong'),
    (8,'primary_sidecar','wrong'),(1,'cpu_primary_rescue_sha256','wrong'),
    (1,'cumulative',{'cpu_core_seconds':2129,'wall_seconds':1933,'gpu_lock_seconds':230,'new_disk':1120}),
    (10,None,0)]
  for ix,key,new in cases:
   with self.subTest(ix=ix,key=key,new=new):
    data=copy.deepcopy(fixture())
    if key is None:data[ix]=new
    else:data[ix][key]=new
    with self.assertRaises(AssertionError):contract(*data)
 def test_bounded_sampling_tail_not_extra_budget(self):
  d=fixture(); d[1]['cumulative']['cpu_core_seconds']+=.19;d[1]['cumulative']['wall_seconds']+=.137
  self.assertEqual(contract(*d),'PRIMARY_ONLY')
  for key,bad in (('wall_seconds',.76),('cpu_core_seconds',1.51),('gpu_lock_seconds',.01),('new_disk',1)):
   d=fixture();d[1]['cumulative'][key]+=bad
   with self.subTest(key=key),self.assertRaises(AssertionError):contract(*d)
 def test_empty_error_never_hides_signal_or_missing_exit(self):
  for value in (-9,1,None):
   d=fixture();d[1]['phases']['export-dcr'].update(error=None,exit=value)
   with self.subTest(exit=value),self.assertRaises(AssertionError):contract(*d)
 def test_complete_requires_fresh_exit_and_every_group_manifest(self):
  d=fixture()
  d[0].update(result='COMPLETE',exit=0);d[1]['result']='COMPLETE';d[10]=0
  d[1]['phases']['export-dcr'].update(exit=0,error=None)
  for g in COMPLETE_GROUPS:
   d[1]['asset_sha'][f'results/{g}-metrics.json']=PRIMARY if g=='primary' else 'm'+g
   d[1]['asset_sha'][f'results/{g}-predictions.json']=PRED if g=='primary' else 'p'+g
  d[8]['group_metrics']={g:d[1]['asset_sha'][f'results/{g}-metrics.json'] for g in COMPLETE_GROUPS}
  d[8]['group_predictions']={g:d[1]['asset_sha'][f'results/{g}-predictions.json'] for g in COMPLETE_GROUPS}
  self.assertEqual(contract(*d),'FULLY_VERIFIED')
  bad=copy.deepcopy(d);bad[0]['exit']=1
  with self.assertRaises(AssertionError):contract(*bad)
  del d[8]['group_metrics']['cmga']
  with self.assertRaises(AssertionError):contract(*d)
 def test_engineering_never_becomes_complete_when_science_receipt_absent(self):
  self.assertEqual(live_status.classify({'status':'done','exit_code':0},None),'EXECUTION_DONE_UNVERIFIED')

if __name__=='__main__':unittest.main()
