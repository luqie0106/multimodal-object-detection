"""Post-#145 receipt/weight-schema check only; no GPU or source-file writes."""
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import time

import epoch_resume_prep as audited
import formal as legacy

TX=Path('/home/luqie/projects/mmd')
RUN=TX/'runs/research/astra-codino-swinl-train1400-20261218a'
SAFE=TX/'runs/research/astra-codino-swinl-source-preserved-20261218a'
UNIT='mmd-'+RUN.name
HERE=Path(__file__).resolve().parent
RELEASE='4533506364e84366590024327cbaea3c8a8531aa249331b3348646ecd98a8030'
OLD_E6_PLAN='beb6043f8d6a461ce2b3aac299feb30aa6dd99eb8e167cc82da43c30ea6d566e'


def read(p):
    return json.loads(Path(p).read_text())


def write(p,d):
    tmp=p.with_name('.'+p.name+'.tmp')
    with tmp.open('x') as f:
        json.dump(d,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.link(tmp,p); tmp.unlink()
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def unit(s):
    p=subprocess.run(['systemctl','--user','show',UNIT+'-'+s+'.service',
          '-p','ActiveState','-p','MainPID','-p','ControlPID','-p','SubState','-p','Result'],
          capture_output=True,text=True,timeout=3)
    return dict(line.split('=',1) for line in p.stdout.splitlines() if '=' in line)


def stopped(d):
    return (d.get('ActiveState') in ('inactive','failed') and
            d.get('MainPID')=='0' and d.get('ControlPID')=='0')


def host_ready():
    a=int(next(row.split()[1] for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:')))
    def psi(s):
        return {k:float(v.split()[0].split('=')[1])
                for k,v in (r.split(' ',1) for r in Path('/proc/pressure/'+s).read_text().splitlines())}
    m,i=psi('memory'),psi('io')
    return a>=6*1024*1024 and m['some']<=1. and m['full']<.5 and i['full']<1.


def pinned_read(path, expected_sha=None):
    import torch
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        s=os.fstat(fd)
        assert stat.S_ISREG(s.st_mode) and 0<s.st_size<720*(1<<20)
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
        observed=h.hexdigest()
        if expected_sha is not None and expected_sha!=observed:
            raise ValueError('checkpoint file digest does not match reviewed release')
        # mmap uses this same stable FD on Linux; no full parameter copy.
        doc=torch.load(f'/proc/self/fd/{fd}',map_location='cpu',weights_only=True,mmap=True)
        a=os.fstat(fd)
        assert (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)==                (a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns,a.st_ctime_ns)
        assert not torch.cuda.is_initialized()
        return doc,observed,a


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert legacy.digest(RUN/'release.json')==RELEASE and legacy.digest(legacy.PLAN)==OLD_E6_PLAN
    assert SAFE.stat().st_mode&0o777==0o700
    pending={'training_status':'PENDING','checkpoint_status':'PENDING',
             'evaluation_status':'PENDING','continuation_status':'HOLD_NO_GPU_CONTINUATION',
             'source':str(RUN/'train/last_complete_epoch.ckpt'),
             'gpu_accessed':False,'h600_labels_read':False}
    until=time.monotonic()+55*60
    train=None; path=RUN/'train/last_complete_epoch.ckpt'; stable=0
    while time.monotonic()<until:
        g=RUN/'gpu-complete.json'
        tr=RUN/'train/train-result.json'
        if tr.is_file() and stopped(unit('train')):
            train=read(tr)
            assert train['status']=='TRAIN_COMPLETE_NO_SCORE' and train['epochs']==6 and train['updates']==4200
            pending['training_status']='E6_4200_COMPLETE'
            # Preserve only after the atomic writer is done, with no disk copy.
            s=path.stat(follow_symlinks=False)
            assert stat.S_ISREG(s.st_mode) and s.st_dev==SAFE.stat().st_dev
            link=SAFE/f'checkpoint-inode-{s.st_ino}.ckpt'
            if not link.exists(): os.link(path,link,follow_symlinks=False)
            v=link.stat(follow_symlinks=False)
            assert (s.st_dev,s.st_ino,s.st_size)==(v.st_dev,v.st_ino,v.st_size)
            if not (SAFE/'epoch-06-preservation.json').exists():
                write(SAFE/'epoch-06-preservation.json',dict(path=str(link),source=str(path),
                       epoch=6,updates=4200,inode=v.st_ino,size=v.st_size,
                       external_copy=False,source_written=False))
        if g.is_file():
            gpu=read(g);pending['gpu_chain_outcome']=gpu.get('outcome')
            if train is None:
                pending.update(training_status='TRAINING_NOT_COMPLETE',checkpoint_status='E6_UNAVAILABLE')
                write(SAFE/'e6-verification.json',pending)
                return
            committed=RUN/'complete.json'
            if (RUN/'cpu-tail-launch.json').exists() or committed.exists():
                ss=unit('score')
                if stopped(ss) and host_ready():
                    stable+=1
                    if stable>=3:
                        pending['evaluation_status'] = (read(committed).get('status',
                               read(committed).get('outcome','UNVERIFIED')) if committed.exists()
                               else 'NO_VERIFIED_SCORE_RECEIPT')
                        break
                else: stable=0
        time.sleep(6)
    else:
        pending['checkpoint_status']='DEFERRED_NO_SAFE_CPU_WINDOW'
        write(SAFE/'e6-verification.json',pending);return
    p=SAFE/'epoch-06-preservation.json'
    saved=read(p); copy=Path(saved['path'])
    doc, H, inode=pinned_read(copy)
    ret=audited.validate(doc,legacy.config(),OLD_E6_PLAN)
    assert ret['epoch_completed']==6 and ret['update_completed']==4200
    sizing=doc['trainable_model_state']
    assert len(sizing)>=356
    optimizer=doc['optimizer']
    steps=[int(v['step'].item()) for v in optimizer['state'].values()]
    pending.update(checkpoint_status='PASS_ACTUAL_E6_CPU_MMAP',
        snapshot=str(copy),size=inode.st_size,inode=inode.st_ino,sha256=H,
        source_still_same_inode=path.stat().st_ino==inode.st_ino,
        published_endpoint_sha256=train['endpoint_sha256'],
        fields=sorted(doc),rna=ret,model_non_backbone_keys=len(sizing),
        adamw_moment_groups=len(optimizer['param_groups']),adamw_state_keys=len(steps),
        optimizer_step_range=[min(steps),max(steps)],stored_lr=optimizer['param_groups'][0]['lr'],
        official_swin_sha256=doc['official_sha256'],ema='not_in_original_run',
        real_resume_gpu_verified=False)
    write(SAFE/'e6-verification.json',pending)


if __name__=='__main__':
    try: main()
    except Exception as e:
        if not (SAFE/'e6-verification.json').exists():
            write(SAFE/'e6-verification.json',dict(checkpoint_status='ENGINEERING_STOP',error=repr(e)))
        raise
