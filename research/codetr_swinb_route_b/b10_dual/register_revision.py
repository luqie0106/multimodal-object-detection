"""One newly authorized atomic supersession of the pristine, tail #146."""
import hashlib,importlib.util,json,subprocess,sys,time
from pathlib import Path

ROOT=Path.home()/'projects/mmd'
Q=ROOT/'runs/ops/training-queue'
SRC=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
RUN=Path(__file__).resolve().parent.parent
OLD=ROOT/'runs/research/astra-codetr-swinb-last-stage-10e-20261218a'
PS="bd9033a569370968f536c9e87987c1459f9995bc044b384b6504c5573c47de19"
NEW='astra-codetr-swinb-last-stage-10e-dual-20261218a'
PREV='astra-codino-swinl-train1400-20261218a'
AUTH='Sentinel_904082f1b8948191b8000f3eeac7df89'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())

def main(pin):
    from dispatch_last_stage import write
    mod=importlib.util.spec_from_file_location('existing_native_queue',SRC)
    qmod=importlib.util.module_from_spec(mod);mod.loader.exec_module(qmod)
    if sha(OLD/'queue.release.json')!=PS:raise ValueError('old immutable release changed')
    if sha(RUN/'preflight.json')!=pin:raise ValueError('CPU-ready release hash does not bind')
    incoming=load(RUN/'queue.release.json');qmod.validate(incoming)
    if incoming['id']!=NEW or incoming['authorization']!=AUTH or incoming['gpu'] is not True:
        raise ValueError('new project plan not exactly approved')
    with qmod.state(Q) as q:
        if q['paused'] or len(q['tasks'])!=146:raise RuntimeError('STOP: #146 no longer unpaused exact FIFO tail')
        l,o=q['tasks'][-2:]
        if l['spec']['id']!=PREV or l['status']!='running' or o['status']!='queued' or o.get('stage')!=0:
            raise RuntimeError('STOP: #145/#146 statuses changed')
        if o['spec']!=load(OLD/'queue.release.json') or o.get('started') is not None or o.get('pid') is not None or o.get('resume'):
            raise RuntimeError('STOP: no longer pristine original #146')
        forbidden=('fifo','fit','export','fit-release.json','export-release.json','score.json','score-reserved.json','dual-pool-score.json')
        if any((OLD/x).exists() for x in forbidden):
            raise RuntimeError('STOP: original task has execution artifacts')
        for suffix in ('fit','export','h-score'):
            proc=subprocess.run(['systemctl','--user','show','mmd-'+o['spec']['id']+'-'+suffix+'.service',
                                '-p','LoadState','-p','ActiveState','-p','InvocationID'],capture_output=True,text=True,timeout=4)
            z=dict(x.split('=',1) for x in proc.stdout.splitlines() if '=' in x)
            if z.get('LoadState')!='not-found' or z.get('ActiveState')!='inactive' or z.get('InvocationID',''):
                raise RuntimeError('STOP: old unit may have held runtime execution')
        if any(t['spec']['id']==NEW or t['spec']['directory']==incoming['directory'] for t in q['tasks']):
            raise RuntimeError('STOP: new ID/directory already exists')
        # Immutable audit written before queue's native atomic fsync/rename.
        write(RUN/'supersession-original.json',dict(number=146,old_record=o,spec_sha256=PS,
            predecessor_number=145,predecessor_status=l['status'],authorization=AUTH))
        o.update(status='cancelled',superseded_by=NEW,supersession_authorization=AUTH)
        q['tasks'].append(dict(spec=incoming,status='queued',stage=0,added=time.time()))
    live=load(Q/'state.json');l,o,n=live['tasks'][144:147]
    if n['spec']['id']!=NEW or o['superseded_by']!=NEW or l['spec']['id']!=PREV:
        raise RuntimeError('post-commit readback mismatch; do not retry or mutate blindly')
    result=dict(outcome='ACTUAL_SCOPED_SAME_POSITION_REPLACEMENT',new_number=147,new_state=n['status'],
        old_number=146,old_state=o['status'],predecessor_number=145,predecessor_state=l['status'],
        paused=live['paused'],new_id=NEW,preflight_sha256=pin,new_queue_release_sha256=sha(RUN/'queue.release.json'))
    write(RUN/'queue-readback.json',result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main(sys.argv[1])
