"""Session-independent Mac publisher for tx's verified docs-only delivery."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

REMOTE='/home/luqie/projects/mmd/runs/research/query_ir_20261208/corners-20261209'
REPO=Path('/Users/hualaiwu/Documents/mmd')
WORKTREE=Path('/private/tmp/mmd-main-report-delivery-20261208')
STATE=REPO/'runs/research/mmd-autonomous-closeout-20261209'
ALLOWED=('docs/MMD_IR_semantic_and_corners_20261209.md','docs/MMD_EXECUTION_HANDOFF_20261209.md','docs/evidence/ir_corners_20261209')


def run(cmd, cwd=None, timeout=120):
    r=subprocess.run(cmd,cwd=cwd,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
    if r.returncode: raise RuntimeError(f'{cmd[0]} failed ({r.returncode}): {r.stderr[-2000:]}')
    return r.stdout.strip()


def write(name,obj):
    tmp=STATE/(name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n');tmp.replace(STATE/name)


def publish():
    download=STATE/'download';download.mkdir(exist_ok=True)
    opts=['-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=5','-o','ServerAliveCountMax=2']
    archive=download/'delivery.tar.gz'
    # One compressed stream minimizes round trips on an unstable campus link.
    # Never replace a usable local package with a failed partial transfer.
    temp=archive.with_suffix('.part')
    with temp.open('wb') as stream:
        cmd=['ssh',*opts,'tx',f'test -f {REMOTE}/delivery/complete.json && tar -czf - -C {REMOTE}/delivery docs complete.json']
        transfer=subprocess.run(cmd,stdout=stream,stderr=subprocess.PIPE,timeout=180)
    if transfer.returncode:
        raise RuntimeError('SSH package transfer failed: '+transfer.stderr.decode(errors='replace')[-1000:])
    temp.replace(archive)
    with tarfile.open(archive,'r:gz') as bundle:
        for member in bundle.getmembers():
            relative=Path(member.name)
            assert not relative.is_absolute() and '..' not in relative.parts
            assert member.isdir() or member.isfile(), member.name
            assert member.name=='complete.json' or any(member.name==p or member.name.startswith(p+'/') or p.startswith(member.name.rstrip('/')+'/') for p in ALLOWED)
        bundle.extractall(download,filter='data')
    receipt=json.loads((download/'complete.json').read_text())
    assert receipt['status']=='completed' and receipt['exit_code']==0
    for name,digest in receipt['files'].items():
        path=download/name
        assert path.is_relative_to(download) and name.startswith('docs/'), name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest, name
        assert any(name==p or name.startswith(p+'/') for p in ALLOWED), name
    # Isolated report worktree: abort on unrelated tracked changes, never reset them.
    status=run(['git','status','--porcelain'],WORKTREE)
    for line in status.splitlines():
        name=line[3:]
        assert any(name==p or name.startswith(p+'/') for p in ALLOWED), f'Unexpected worktree change: {line}'
    run(['git','fetch','origin','main'],WORKTREE)
    # Current report commit must be an ancestor before advancing this clean checkout.
    if not status:
        run(['git','checkout','--detach','FETCH_HEAD'],WORKTREE)
    for name in ALLOWED:
        src,dst=download/name,WORKTREE/name
        if src.is_dir(): shutil.copytree(src,dst,dirs_exist_ok=True)
        else: dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    run(['git','add','--',*ALLOWED],WORKTREE)
    changed=run(['git','diff','--cached','--name-only'],WORKTREE)
    if changed:
        run(['git','commit','-m','docs: finalize IR probe and paired Corners research receipts'],WORKTREE)
    for attempt in range(3):
        try:
            run(['git','push','origin','HEAD:main'],WORKTREE)
            break
        except Exception:
            if attempt==2: raise
            run(['git','fetch','origin','main'],WORKTREE)
            run(['git','rebase','FETCH_HEAD'],WORKTREE)
    commit=run(['git','rev-parse','HEAD'],WORKTREE)
    remote=run(['git','ls-remote','origin','refs/heads/main'],WORKTREE).split()[0]
    assert commit==remote
    record={'status':'completed','commit':commit,'remote':'origin/main','files':receipt['files'],'time':time.time()}
    write('complete.json',record)
    # Also leave the publication receipt beside the tx delivery for either agent.
    run(['scp',*opts,'-q',str(STATE/'complete.json'),f'tx:{REMOTE}/delivery/published.json'])
    print(json.dumps(record,ensure_ascii=False),flush=True)


def main():
    STATE.mkdir(parents=True,exist_ok=True)
    if (STATE/'complete.json').exists():
        # Publication and remote receipt upload are distinct; retry the latter
        # after a campus-network interruption without making a duplicate commit.
        run(['scp','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=5','-o','ServerAliveCountMax=2','-q',str(STATE/'complete.json'),f'tx:{REMOTE}/delivery/published.json'])
        return 0
    # Bounded transport checks; this never kills or restarts the research service.
    for attempt in range(180):
        try:
            publish();return 0
        except Exception as e:
            write('status.json',{'status':'waiting_or_retrying','attempt':attempt+1,'error':str(e),'time':time.time()})
            print(f'Attempt {attempt+1}: {e}',flush=True)
            time.sleep(60)
    write('failure.json',{'status':'failed','reason':'publisher transport retry budget exhausted','research_left_running':True})
    return 75

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--remote',default=REMOTE)
    parser.add_argument('--state',type=Path,default=STATE)
    parser.add_argument('--path',action='append',default=[])
    args=parser.parse_args()
    assert args.remote.startswith('/home/luqie/projects/mmd/runs/research/') and all(c.isalnum() or c in '/_-.' for c in args.remote)
    assert args.state.is_relative_to(REPO/'runs/research')
    REMOTE,STATE=args.remote,args.state
    if args.path:
        assert all(p.startswith('docs/') and '..' not in p for p in args.path)
        ALLOWED=tuple(args.path)
    raise SystemExit(main())
