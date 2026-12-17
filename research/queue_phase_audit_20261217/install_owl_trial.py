"""Optional, opt-in queued OWL transport trial; do not apply while operator status is legacy-only."""
import argparse,copy,importlib.util,json,os,time
from pathlib import Path
from phase_contract import atomic,require,sha
from owl_pilot import ROOT,JOB,HERE,FROZEN,MANIFEST,verify_pilot,THIS,ORIG_QUEUE
from pilot_names import OLD_COMMAND
OLD=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'

def command(tag):
 return ['/usr/bin/python3','-Bu',str(THIS),'dispatch',FROZEN,tag]

def fresh():
 for name in ('attempt','phase-state.json','complete.json','native.json','native.jsonl.gz','pilot-transport.json'):
  require(not (JOB/name).exists(),'pilot or original work is already in progress')
 require(sha(JOB/'frozen.json')==FROZEN,'original implementation has drifted')

def manipulate(state,mode,old,target):
 require(not state['paused'],'queue globally paused')
 hits=[t for t in state['tasks'] if t['spec']['id']==JOB.name]
 require(len(hits)==1,'unique queue identity')
 t=hits[0]
 require(t['status']=='queued' and t['stage']==0 and t.get('restart_recoveries',0)==0,'only unstarted job can change')
 expect=target if mode=='rollback' else old
 dest=old if mode=='rollback' else target
 stages=t['spec']['stages']
 require(len(stages)==1 and stages[0]['argv']==stages[0]['resume_argv']==expect,'different task transport')
 require(stages[0]['name']==('gpu_export_and_handoff' if mode=='rollback' else 'frozen_owlv2_b700'),'stage check')
 before=copy.deepcopy(t['spec'])
 if mode!='check':
  stages[0].update(name='frozen_owlv2_b700' if mode=='rollback' else 'gpu_export_and_handoff',
                    argv=dest,resume_argv=dest)
  frozen=copy.deepcopy(t['spec']);frozen['stages']=before['stages']
  assert frozen==before
 return {'mode':mode,'job':JOB.name,'before':before['stages'],'after':stages,
         'index':state['tasks'].index(t)+1,'owner_state_is_read_only':mode=='check'}

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('check','apply','rollback'),default='check',nargs='?')
 p.add_argument('--operator-uses-pilot-status',action='store_true')
 a=p.parse_args();fresh()
 tag=sha(MANIFEST);verify_pilot(tag)
 old=OLD_COMMAND
 if a.mode=='check':r=manipulate(json.loads(ORIG_QUEUE.read_text()),a.mode,old,command(tag))
 else:
  require(a.operator_uses_pilot_status,'must present truthful detached-stage projection')
  spec=importlib.util.spec_from_file_location('prior_fifo',OLD)
  q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
  require(Path(q.DEFAULT)==ORIG_QUEUE.parent,'different worker')
  with q.state(ORIG_QUEUE.parent) as d:
   fresh()
   before=json.loads(ORIG_QUEUE.read_text())
   require(before==d,'queued state changed')
   stamp=time.time_ns()
   atomic(HERE/f'owl-trial-backup-{stamp}.json',before)
   r=manipulate(d,a.mode,old,command(tag))
   atomic(HERE/f'owl-trial-change-{stamp}.json',r)
 print(json.dumps(r,indent=2))
