"""Seal a new L attempt from the exact previous dispatcher and its published outputs."""
from hashlib import sha256
from pathlib import Path
import json,shutil,sys

OLD='astra-codino-l-e24-continue-20261218a'
NEW=OLD+'-order-r1'
MED='p2-medoid-lb-realhs-20261218a-after-b-release'
AUTH='Sentinel_2c1ad6a8b63081918d6d3309501a269e'
OLDSEAL='955baf687487fc4896ef2f5a1cb632d64af8d58455a87992892e0e4bff1e6a92'
ROOT=Path('/home/luqie/projects/mmd')
def sh(p):return sha256(p.read_bytes()).hexdigest()

def prepare(src,dst):
    assert sh(src/'release.json')==OLDSEAL
    release=json.loads((src/'release.json').read_bytes())
    assert release['id']==OLD and all(sh(src/'code'/f)==h for f,h in release['files'].items())
    dst.mkdir()
    for f in release['files']:
        out=dst/'code'/f;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src/'code'/f,out)
    dispatch=dst/'code/dispatch.py';a=dispatch.read_text()
    a=a.replace(f"ID='{OLD}'",f"ID='{NEW}'").replace(
        "    assert a['auth']==AUTH and a['id']==ID and a['resources']==BUDGET",
        "    assert a['auth']==AUTH and a['id']==ID and a['resources']==BUDGET\n"
        f"    assert a['recovery_auth']=='{AUTH}'\n    assert F.digest(ROOT/'runs/research/{OLD}/release.json')==a['recovered_from_release_sha256']")
    start=a.index('def check_order(active):');send=a.index('def claim_cpu():',start)
    a=a[:start]+Path(__file__).with_name('order.inc').read_text()+'\n\n'+a[send:]
    a=a.replace('predecessor_numbers=[166,167]','predecessor_numbers=[166,"167-R1"]')
    dispatch.write_text(a)
    tail=dst/'code/score_tail.py'
    tail.write_text(tail.read_text().replace(OLD,NEW))
    release.update(id=NEW,recovery_auth=AUTH,recovered_from_release_sha256=OLDSEAL)
    for f in release['files']:release['files'][f]=sh(dst/'code'/f)
    (dst/'release.json').write_text(json.dumps(release,indent=2)+'\n')
    dest=ROOT/'runs/research'/NEW
    py=ROOT/'.r45-envs/ltdetr/bin/python'
    spec=dict(id=NEW,authorized=True,gpu=True,directory=str(dest/'fifo'),cwd=str(ROOT),
         after=[MED],complete_outcomes=['GPU_EXTENSION_COMPLETE_LOCKED_SCORES_SEPARATE'],
         protected_cpu_tail=dict(units=[f'mmd-{NEW}-score-launch.service',f'mmd-{NEW}-score.service'],
           sha256=release['files']['score_tail.py'],entry=str(dest/'code/score_tail.py'),
           gpu_lock=str(ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock')),
         terminal_receipt=str(dest/'complete.json'),
         stages=[dict(name='formal_e7_to_e24_original_e6_order_r1',
           argv=[str(py),'-Bu',str(dest/'code/dispatch.py'),'run',sh(dst/'release.json')])])
    (dst/'fifo-spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    print(json.dumps(dict(release=sh(dst/'release.json'),spec=sh(dst/'fifo-spec.json'),id=NEW)))

if __name__=='__main__':prepare(*map(Path,sys.argv[1:]))
