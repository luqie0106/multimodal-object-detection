"""Proof staging utility. Default --check never writes live queue bytes."""
import argparse, copy, importlib.util, json
from pathlib import Path
from transport_gate import ROOT,HERE,QUEUE,ID,sha,CONTROL,read,must
ORIGIN=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
GATE=Path(__file__).resolve().with_name('transport_gate.py')
GATE_SHA='55ad77a5c7d746679b1f2822d4a4588bdaf6f29e452ae115e130005444f7a192'
ORIGINAL=['/usr/bin/python3','-Bu',str(HERE/'control.py'),'dispatch']
WRAPPER=['/usr/bin/python3','-Bu',str(GATE),'--wrapper']

def mutate(state,mode,wrapper=WRAPPER):
 must(not state['paused'],'queue paused, do not alter running recovery')
 ids=[t['spec']['id'] for t in state['tasks']]
 must(ids.count(ID)==1 and ids.count('astra-k-transfer-20261217a')==1,'frozen task identity changed')
 i=ids.index(ID)
 must(i+1==ids.index('astra-k-transfer-20261217a'),'successor identity changed')
 t=state['tasks'][i]
 must(t['status']=='queued' and t['stage']==0 and t.get('restart_recoveries',0)==0,'only fresh, queued #82')
 stages=t['spec']['stages']
 must(len(stages)==1 and stages[0]['name']=='recover_existing_a700_endpoints','different queue specification')
 before=wrapper if mode=='rollback' else ORIGINAL
 aft=ORIGINAL if mode=='rollback' else wrapper
 must(stages[0]['argv']==stages[0]['resume_argv']==before,'different current argv')
 pre=copy.deepcopy(t['spec'])
 if mode!='check':
  stages[0]['argv']=list(aft);stages[0]['resume_argv']=list(aft)
 check=copy.deepcopy(t['spec']); check['stages']=pre['stages']
 must(check==pre,'outside-scope mutation')
 return {'task':ID,'mode':mode,'old':before,'new_if_applied':aft,'next':state['tasks'][i+1]['spec']['id']}

def main():
 p=argparse.ArgumentParser(); p.add_argument('mode',choices=('check','apply','rollback'),default='check',nargs='?')
 a=p.parse_args()
 must(sha(HERE/'control.py')==CONTROL and sha(GATE)==GATE_SHA,'changed controller/transport source')
 must(not any((HERE/n).exists() for n in ('dispatch.claim','service.claim','dispatch.json','complete.json')),'already dispatched')
 if a.mode=='check':result=mutate(read(QUEUE),'check')
 else:
  spec=importlib.util.spec_from_file_location('old_fifo',ORIGIN)
  q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
  must(Path(q.DEFAULT)==QUEUE.parent,'different queue')
  with q.state(QUEUE.parent) as state:
   # Recheck under original serialized state lock; no process restart/signal.
   must(not any((HERE/n).exists() for n in ('dispatch.claim','service.claim','dispatch.json','complete.json')),'already dispatched')
   result=mutate(state,a.mode)
   q.validate(next(x['spec'] for x in state['tasks'] if x['spec']['id']==ID))
 print(json.dumps(result,indent=2))

if __name__=='__main__': main()
