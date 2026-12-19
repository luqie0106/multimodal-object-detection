"""TX ops staging; defaults to CPU-only dry run, live commit is explicit."""
from pathlib import Path
from hashlib import sha256
import json,os,shutil,subprocess as sp,sys
import queue as q
D=Path(__file__).resolve().parent
R=Path.home()/'projects/mmd'
O=R/'runs/ops/training-queue'
MD=R/'runs/production/p2-medoid-lb-realhs-20261218a-after-b-release'
LD=R/'runs/research/astra-codino-l-e24-continue-20261218a-order-r1'
M='f90609a159e8cf3204a763683584f19421124187b24e7a00b9d802eb9b7db3d5'
L='a2e5662a131f19e8887b273e0decc0ecaf4f47547d1c590eb8050bc5e2db4959'
A='Sentinel_2c1ad6a8b63081918d6d3309501a269e'
OLD=R/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
OLDSHA='c667947841977ab359db88360154bde4d25f1a07564f9e7d6b2f4bd7d11ca9a8'
TAIL=[
['astra-codetr-b50-e20-20261218a','skipped'],
['p2-medoid-lb-realhs-20261218a','done'],
['astra-codino-l-e24-continue-20261218a','failed'],
['r16-lb-realhs-20261218a','queued'],
['c4-e25-e50-history-20261218a','queued']]
def sh(p):return sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_bytes())
def cli(*a):return sp.check_output([sys.executable,str(D/'queue.py'),*a],text=True,timeout=20)
def save(p,obj):
    with p.open('x') as f:json.dump(obj,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
def validate(s,n):
    assert s['paused'] and not s.get('release_fence') and len(s['tasks'])==n
    assert [list((r['spec']['id'],r['status'])) for r in s['tasks'][165:170]]==TAIL
    assert not any(t['status']=='running' for t in s['tasks'])
def packet():
    z=get(O/'state.json');validate(z,170)
    assert sh(MD/'fifo-spec.json')==M and sh(LD/'fifo-spec.json')==L and sh(OLD)==OLDSHA
    assert sh(R/'runs/production/p2-medoid-lb-realhs-20261218a/complete.json')=='9ee8e70322aee7be2704ea6e38595af679faa09102b07e9071ca3e065b1e5adc'
    assert sh(R/'runs/research/astra-codino-l-e24-continue-20261218a/complete.json')=='a7cb7570ddbdb382ec3f5770017c9ba2a389839122b43447dada16ba486b919c'
    return dict(approval=A,expected_physical_count=170,historical_tail=TAIL,attempts=[
       dict(logical_slot=k,recovery_of=TAIL[k-166][0],spec=get(d/'fifo-spec.json')) for k,d in [(167,MD),(168,LD)]])
def compare(old,new):
    validate(new,172)
    assert old['tasks']==new['tasks'][:170]
    ordered=q.logical_rows(new)
    ready=[r['spec']['id'] for r in ordered if r['status']=='queued']
    assert ready==[MD.name,LD.name,TAIL[-2][0],TAIL[-1][0]],ready
    assert new['pause_policy']['manual'] and [r.get('logical_slot') for r in new['tasks'][170:]]==[167,168]
    return ready
def dry():
    v=get(O/'state.json');t=packet()
    save(D/'recovery-packet.json',t)
    s=D/'dry-root';s.mkdir();shutil.copyfile(O/'state.json',s/'state.json')
    cli('--root',str(s),'add-recovery-batch',str(D/'recovery-packet.json'))
    p=compare(v,get(s/'state.json'))
    save(D/'dry-receipt.json',dict(outcome='EXACT_170_HISTORY_UNCHANGED_167R1_168R1_169_170', paused=True,ready_order=p,
      packet_sha256=sh(D/'recovery-packet.json'),GPU=False,release_approval=A,original_spec_sha256=[M,L]))
    print(json.dumps(get(D/'dry-receipt.json')))
def apply(sha):
    p=D/'recovery-packet.json'
    assert sh(p)==sha==get(D/'dry-receipt.json')['packet_sha256']
    assert get(p)==packet()
    v=get(O/'state.json')
    out=cli('add-recovery-batch',str(p))
    o=compare(v,get(O/'state.json'))
    save(D/'batch-receipt.json',dict(outcome='ACTUAL_TWO_SLOTS_ATOMICALLY_ADDED_PAUSED',existing_170_rows_equal=True,ready=o,packet_sha256=sha,cli_output=out.strip()))
    print(json.dumps(get(D/'batch-receipt.json')))
if __name__=='__main__':
    (dry if sys.argv[1]=='dry' else apply)(*sys.argv[2:])
