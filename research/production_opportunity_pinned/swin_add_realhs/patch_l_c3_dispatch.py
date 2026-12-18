"""Sole zero-computation LC3 dispatcher repair; preserve the first terminal and debit."""
import hashlib,json,shutil,sys
from pathlib import Path

OLD='swin-l-e6-replace-c3-realhs-20261218a'
NEW=OLD+'-dispatch-fixed'
OLD_READY='66dcffa5fd970de79e78a02ca78e5467f8191b4edf7e2c32b490bc23a07d4f6d'
DEBIT='c977a019e96d946843d9be393fc52d8f469ff1add499055f88d024ed54d45894'
MANUAL='821d1c83339fd6e5b1170adaf06de0fcfb7e511a174fe0ef8384325137dbb880'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rep(s,a,b):assert s.count(a)==1,a;return s.replace(a,b)


def materialize(old,d,source):
    assert old.name==OLD and d.name==NEW and len(source)==40 and not d.exists()
    assert sha(old/'source/ready.json')==OLD_READY
    assert sha(old/'complete.json')==DEBIT and sha(old/'manual-submissions.json')==MANUAL
    assert not (old/'attempt').exists() and not (old/'anchor.json').exists()
    b=json.loads((old/'complete.json').read_text())
    assert b['outcome']=='ENGINEERING_STOP' and b['accounting_complete'] is True
    assert b['gpu_lock_seconds']==0 and b['cpu_core_seconds']<=1 and b['wall_seconds']<=1 and b['disk_bytes']<=1<<20
    o=json.loads((old/'source/ready.json').read_text())
    a=d/'source';a.mkdir(mode=0o700,parents=True)
    for n,h in o['files'].items():
        p=old/'source'/n
        assert sha(p)==h
        shutil.copyfile(p,a/n)
    s=(a/'sealed.py').read_text()
    s=rep(s,"ID='"+OLD+"'", "ID='"+NEW+"'")
    s=rep(s,"cpu_s=1680,wall_s=1800,disk=int(.30*G)","cpu_s=1679,wall_s=1799,disk=int(.30*G)-(1<<20)")
    (a/'sealed.py').write_text(s)
    s=(a/'run.py').read_text()
    s=rep(s,"    i=['L','B','LB'].index(ARM)\n","")
    s=rep(s,"    proof=read(RUN/'manual-submissions.json')",
    f"""    prior=ROOT/'runs/production'/'{OLD}'
    j,t=lookup['{OLD}']
    assert j<our and t['status']=='done'
    d=read(check(prior/'complete.json','{DEBIT}'))
    assert d['gpu_lock_seconds']==0 and d['outcome']=='ENGINEERING_STOP'
    assert not (prior/'attempt').exists() and not (prior/'anchor.json').exists()
    proof=read(check(RUN/'manual-submissions.json','{MANUAL}'))""")
    (a/'run.py').write_text(s)
    for f in a.glob('*.py'):compile(f.read_text(),str(f),'exec')
    (a/'ready.json').write_text(json.dumps(dict(source=source,files={k.name:sha(k) for k in sorted(a.iterdir())}),indent=2)+'\n')
    shutil.copyfile(old/'manual-submissions.json',d/'manual-submissions.json')


if __name__=='__main__':
    materialize(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
