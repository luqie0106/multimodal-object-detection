"""Mac handoff after a true and independently verifiable fixed Medoid terminal."""
import hashlib,json,math,os,re,stat,subprocess
from pathlib import Path
from zipfile import ZipFile

R='projects/mmd'
N='p2-medoid-lb-realhs-20261218a-after-sam-cap-recovery-after-edge'
D=R+'/runs/production/'+N
Q=R+'/runs/ops/training-queue/state.json'
SRC='8e209e7da2e04c10fe814b04828a4f20d7cc3163'
B='e7-approved-batch-hold-after-medoid_cap-20261219a'
HOME=Path.home()

def req(x,m):
    if not x:raise RuntimeError(m)
def h(b):return hashlib.sha256(b).hexdigest()
def remote(command):
    return subprocess.check_output(['ssh','-o','BatchMode=yes','tx',command],timeout=12)
def json_remote(path):return json.loads(raw:=remote('cat ~/'+path)),h(raw)
def atomic_new(path,data):
    if path.is_file():
        req(json.loads(path.read_bytes())==data,'existing local handoff receipt would change')
        return
    with path.open('x') as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())

def main():
    q,_=json_remote(Q);row,hold=q['tasks'][185:187]
    req(row['spec']['id']==N and hold['spec']['id']==B and hold['status']=='done'
        and all(x['release_proof']['safe'] and not x['release_proof']['gpu']['compute_apps'] for x in (row,hold)),
        'Medoid native release or isolated hold not yet verified')
    doc,complete_sha=json_remote(D+'/complete.json')
    svc,service_sha=json_remote(D+'/service.json')
    req(doc['source']==svc['source']==SRC and row['formal_terminal']['sha256']==complete_sha==svc['complete_sha'] and
        svc['dispatch_exit']==doc['exit_code'] and svc['outcome']==doc['outcome'] and doc['accounting_complete'],
         'not the fixed actual accounting-complete run')
    if doc['outcome']!='COMPLETE':
        print(json.dumps(dict(outcome=doc['outcome'],error=doc.get('error'),actual_safe_release=True,
            complete_sha256=complete_sha,service_sha256=service_sha,package_not_delivered=True,
            scoped_not_submitted=True),indent=2));return
    req(row['status']=='done' and doc['exit_code']==svc['service_exit']==0,'formal terminal failed')
    p=doc['package'];z=D+'/delivery/results.zip'
    stamp=remote('sha256sum ~/'+z).decode().split()[0]
    req(re.fullmatch('[a-f0-9]{64}',stamp) and p['zip_sha256']==stamp==doc['assets']['delivery/results.zip'] and
        p['crc_pass'] and p['images']==1000 and p['classes']==12 and not p['submitted'],'TX package identity/format differs')
    props=dict(x.split('=',1) for x in remote('systemctl --user show mmd-'+N+'.service -pActiveState -pMainPID -pControlPID -pControlGroup').decode().splitlines())
    req(props==dict(ActiveState='inactive',MainPID='0',ControlPID='0',ControlGroup=''),'TX systemd unit still loaded/active')
    dst=HOME/'Documents/mmd/runs/production'/N/'delivery';dst.mkdir(parents=True,exist_ok=True,mode=0o700)
    x=dst/'results.zip';tmp=dst/'results.zip.part'
    if not x.exists():
        req(not tmp.exists(),'existing partial, avoid blind overwrite')
        subprocess.run(['scp','-q','-o','BatchMode=yes','tx:'+z,str(tmp)],check=True,timeout=60)
    f=x if x.exists() else tmp
    req(stat.S_ISREG(f.stat(follow_symlinks=False).st_mode) and h(f.read_bytes())==stamp,'Mac transfer SHA differs')
    parent=HOME/'Documents/mmd/runs/production/swin-lb-add2-realhs-20261218a-after-sidecar/delivery/results.zip'
    req(h(parent.read_bytes())=='93e61055458002464ec169f6b578605fa28f8463283ed17598a7977846deb507',
        'Mac original best LB ZIP hash differs')
    with ZipFile(parent) as ref,ZipFile(f) as a:
        files=a.namelist()
        req(len(files)==len(set(files))==1000 and all(Path(n).name==n and n.endswith('.txt') for n in files)
            and set(files)==set(ref.namelist()) and a.testzip() is None,'Mac original LB exact file names / flat ZIP / CRC contract')
        rows=0;classes=set(); max_rows=0
        for n in files:
            body=a.read(n).decode('utf-8').splitlines()
            max_rows=max(max_rows,len(body));rows+=len(body)
            req(0<=len(body)<=100,'file exceeds original 100-seat format')
            for l in body:
                v=l.split()
                req(len(v)==6 and all(math.isfinite(float(s)) for s in v),'invalid competition output TXT record')
                c=int(v[0]);classes.add(c)
        req(classes==set(range(12)) and max_rows==p['max_rows'],'Mac local class/seat shape differs')
    if f==tmp:
        os.link(tmp,x);tmp.unlink()
    meta=dict(outcome='MEDOID_FINAL_REALHS_INDEPENDENTLY_VERIFIED_AND_PULLED_TO_MAC',source=SRC,
        complete_sha256=complete_sha,service_sha256=service_sha,images=1000,rows=rows,bytes=x.stat().st_size,
        gpu_lock_seconds=doc['gpu_lock_seconds'],cpu_core_seconds=doc['cpu_core_seconds'],wall_seconds=doc['wall_seconds'],
        crc_pass=True,sha256=stamp,relative_path=str(x.relative_to(HOME)),submitted=False)
    atomic_new(dst/'independent-handoff.json',meta)
    print(json.dumps(meta,indent=2))
if __name__=='__main__':
    os.umask(0o077);main()
