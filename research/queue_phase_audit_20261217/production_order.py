"""Check or roll back only the live-approved reorder. No worker signal."""
import argparse,hashlib,importlib.util,json
from pathlib import Path

ROOT=Path('/home/luqie/projects/mmd')
Q=ROOT/'runs/ops/training-queue'
IMPL=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
RECEIPT=Path(__file__).parent/'production-first-1797494756737134525.json'

def check(state,r,reverse=False):
 ids=[t['spec']['id'] for t in state['tasks']]
 at=ids.index(r['after'][0]); actual=state['tasks'][at:at+5]
 assert [t['spec']['id'] for t in actual]==r['after'] and not state['paused']
 assert actual[0]['status']=='running' and actual[0]['pid']==r['dense_pid']
 assert all(x['status']=='queued' and x['stage']==0 and not x.get('started') for x in actual[1:])
 for t in actual:
  h=hashlib.sha256(json.dumps(t['spec'],sort_keys=True).encode()).hexdigest()
  assert h==r['unchanged_specs_sha256'][t['spec']['id']]
 if reverse:
  byid={t['spec']['id']:t for t in actual}
  state['tasks'][at:at+5]=[byid[i] for i in r['before']]
 return r['before'] if reverse else r['after']

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('check','rollback'));s=p.parse_args()
 r=json.loads(RECEIPT.read_text())
 if s.mode=='check':o=check(json.loads((Q/'state.json').read_text()),r)
 else:
  spec=importlib.util.spec_from_file_location('live',IMPL);q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
  assert Path(q.DEFAULT)==Q
  with q.state(Q) as v:o=check(v,r,True)
 print(json.dumps(o,ensure_ascii=False))
