"""One local, bounded watcher for the owner's E10-only pause. Does not enqueue."""
import argparse,ctypes,errno,hashlib,json,os,re,select,stat,subprocess,time
from pathlib import Path

ROOT=Path.home()/'projects/mmd'
Q=ROOT/'runs/ops/training-queue'
OLD='astra-codino-l-e24-continue-20261218a-order-r1'
R=ROOT/'runs/research'/OLD
D=ROOT/'runs/ops/training-queue/l-e10-boundary-stop-20261219a-v3'
E=R/'epoch-10'
LAST=E/'recovery-rolling/update-000000007000.seal.json'
E6='7dc2828e49b02b8b8f5b84956855b2d6fa438336fb0aee130a0dfd3054986b09'
RELEASE='18361cff83bd1bb24ef1b528f1c2c2898aaab14f01564ede3555399acec71e2b'
AUTH='Sentinel_391a44af4cc081919e5c0918cad23e79'
GPU=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'

def read(p):return json.loads(p.read_bytes())
def put(p,x):
    t=p.with_suffix(p.suffix+'.pending')
    with t.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.link(t,p);t.unlink()
    d=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(d)
    finally:os.close(d)
def stamp(s):return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def file_hash(p):
    v=hashlib.sha256()
    with os.fdopen(os.open(p,os.O_RDONLY|os.O_NOFOLLOW),'rb') as f:
        before=os.fstat(f.fileno());assert stat.S_ISREG(before.st_mode) and before.st_size>0
        for b in iter(lambda:f.read(4<<20),b''):v.update(b)
        a=stamp(before);assert a==stamp(os.fstat(f.fileno()))==stamp(p.stat(follow_symlinks=False))
    return v.hexdigest(),a

def validate_seal(s):
    assert s['schema']=='mmd-safe-recovery-checkpoint-v1'
    assert s['payload']=='update-000000007000.ckpt'
    assert re.fullmatch('[0-9a-f]{64}',s['sha256']) and s['bytes']>0
    w=s['witness']
    assert w['identity']==dict(run=OLD+'-e10',recipe_sha256=RELEASE,updates=7000)
    assert w['cursor']==dict(update=7000,next_epoch=11,next_microbatch=0) and w['pending_accumulation']==0
    assert all(re.fullmatch('[0-9a-f]{64}',w['state_sha256'][k]) for k in ('model','optimizer','scheduler','sampler','rng'))
    return s['payload'],s['sha256'],s['bytes']

def compact_already_linked(base,p):
    # The production save callback publishes the rolling marker before linking
    # the final compact path. Linking changes ctime; let that finish before
    # taking the immutable byte/inode snapshot.
    found=[x for j in (0,1) if (x:=base/f'fit-attempt-{j}/epoch-10-compact.ckpt').is_file()
           and os.path.samefile(x,p)]
    if len(found)>1:raise ValueError('ambiguous compact training handoff')
    return found[0] if found else None

def check_active(r):
    if (r/'epoch-20').exists():
        raise RuntimeError('MISSED_NO_STOP_E11_OR_NEXT_SEGMENT_DIRECTORY_EXISTS')

def actual_runner(q):
    a=[x for x in q['tasks'] if x['status']=='running']
    if not a:return None
    if len(a)!=1:raise ValueError('ambiguous FIFO current owner')
    return a[0]

def verify_train(trace,auth,claim,phase):
    assert trace['status']=='SEGMENT_TRAIN_COMPLETE' and trace['epoch']==10 and trace['absolute_updates']==7000
    assert auth['schema']=='mmd-worker-complete-v1' and auth['run']==claim['run']
    assert auth['completed_update']==7000 and auth['nonce']==claim['nonce'] and auth['attempt']==claim['attempt']
    assert auth['artifact_sha256']==trace['boundary_state_sha256']
    assert (phase['terminal'] is True and phase['cgroup_empty_verified'] is True and
            phase['owned_remaining_pids']==0 and phase['main_pid']==phase['control_pid']==0)
    assert phase['raw_exit_code']==0 and phase['completion_artifact_verified'] is True
    assert phase['invocation']==auth['invocation']
    return trace['boundary_state_sha256']

def txn_call(*a):
    return subprocess.run(a,timeout=5,check=True,capture_output=True,text=True).stdout.strip()

def controls(qpath,ident,check_window,do):
    """Native pause prevents dispatching another task before native pause-current."""
    x=actual_runner(read(qpath))
    if x is None or x['spec']['id']!=ident:
        raise RuntimeError('MISSED_NO_STOP_WRONG_FIFO_OWNER')
    check_window()
    a=do('pause')
    x=actual_runner(read(qpath))
    if x is None or x['spec']['id']!=ident:
        return dict(pause=a,pause_current=None,note='old task naturally ended; FIFO held; do not target next job')
    check_window()
    b=do('pause-current')
    return dict(pause=a,pause_current=b)

def event_fd(paths):
    lu=ctypes.CDLL(None,use_errno=True)
    fd=lu.inotify_init1(os.O_NONBLOCK|os.O_CLOEXEC)
    if fd<0:raise OSError(ctypes.get_errno(),'inotify_init1 failed')
    for p in paths:
        wd=lu.inotify_add_watch(fd,os.fsencode(p),0x100|0x80|0x8|0x4) # create, moved-to, close-write, attrib
        if wd<0:
            r=ctypes.get_errno();os.close(fd);raise OSError(r,'inotify_add_watch failed',p)
    return fd

def proc_start(pid,root=Path('/proc')):
    # /proc/PID/stat's comm can contain spaces and parentheses. Field 22
    # (starttime) is offset 19 from field 3 after the final ')'.
    return int((root/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[19])

def dispatcher_handle(pid,start,boot_id,dispatch):
    # Linux pidfd refers to the *particular* original dispatcher lifetime.
    # Exact creation clock plus current boot prevents PID-reuse adoption.
    assert boot_id==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert proc_start(pid)==start
    fd=os.pidfd_open(pid)
    try:
        argv=(Path('/proc')/str(pid)/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        assert proc_start(pid)==start and argv[1:]==[b'-Bu',os.fsencode(dispatch),b'run',RELEASE.encode()]
        if select.select([fd],[],[],0)[0]:raise ProcessLookupError('original dispatcher already exited')
        return fd
    except BaseException:
        os.close(fd)
        raise

def wait_activity(files,owner,seconds):
    seen=select.select([files,owner],[],[],seconds)[0]
    if owner in seen:
        # Do not wait for the running queue row to change: the main worker is
        # about to probe release and our service must not hold that probe open.
        raise ProcessLookupError('ORIGINAL_DISPATCHER_EXITED_NO_FURTHER_CONTROL')
    if files in seen:
        try:os.read(files,65536)
        except BlockingIOError:pass

def require_owner(owner):
    if select.select([owner],[],[],0)[0]:
        raise ProcessLookupError('ORIGINAL_DISPATCHER_EXITED_NO_FURTHER_CONTROL')

def process_terminated(unit,invocation):
    v=subprocess.run(['systemctl','--user','show',unit,'-p','ActiveState','-p','SubState',
      '-p','ControlGroup','-p','MainPID','-p','ControlPID','-p','InvocationID'],
      capture_output=True,text=True,timeout=5)
    q=dict(t.split('=',1) for t in v.stdout.splitlines() if '=' in t)
    assert q['MainPID']==q['ControlPID']=='0'
    if q['ActiveState'] not in ('inactive','failed') and q['SubState']!='exited':raise FileNotFoundError('last fit finishing')
    if q['InvocationID'] and q['InvocationID'] not in (invocation,'0'*32):raise ValueError('unit invocation changed')
    if q['ControlGroup']:
        f=Path('/sys/fs/cgroup')/q['ControlGroup'].lstrip('/')/'cgroup.events'
        if f.is_file():assert 'populated 0' in f.read_text().splitlines()
    return q

def release_ok():
    a=txn_call('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits')
    if a and a!='No running processes found':raise BlockingIOError('GPU compute still present')
    g=txn_call('nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits')
    if len(g.splitlines())!=1 or int(g)>172:raise BlockingIOError('no original idle driver proof')
    return int(g)

def wait(args):
    assert file_hash(R/'release.json')[0]==RELEASE and args.approval==AUTH
    assert D.is_dir() and not (D/'terminal.json').exists()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and args.deadline>time.time()
    qpath=Q/'state.json'
    me=actual_runner(read(qpath));assert me and me['spec']['id']==OLD and me['pid']==args.pid
    assert read(R/'run-claim.json')['e6_sha256']==E6
    owner=dispatcher_handle(args.pid,args.start_ticks,args.boot_id,R/'code/dispatch.py')
    try:fd=event_fd([E,E/'recovery-rolling'])
    except BaseException:
        os.close(owner)
        raise
    put(D/'armed.json',dict(outcome='ACTUALLY_ARMED_WAIT_ONLY',approval=AUTH,pid=os.getpid(),
        target=OLD,target_pid=args.pid,deadline=args.deadline,checkpoint=7000,
        exact_release=RELEASE,native_pause_only=True,dispatcher_pidfd=True,
        dispatcher_start_ticks=args.start_ticks,dispatcher_boot_id=args.boot_id))
    started=time.monotonic();settled=None;cached=None
    try:
        while time.time()<args.deadline:
            require_owner(owner)
            check_active(R)
            me=actual_runner(read(qpath))
            if not me or me['spec']['id']!=OLD or me['pid']!=args.pid:
                raise RuntimeError('MISSED_OR_OLD_TASK_ENDED_NO_CONTROL_APPLIED')
            if LAST.is_file() and cached is None:
                mark_sha=file_hash(LAST)[0]
                payload,expected,nb=validate_seal(read(LAST))
                p=LAST.parent/payload
                if compact_already_linked(E,p) is not None:
                    digest,s=file_hash(p)
                    assert digest==expected and s[2]==nb and file_hash(LAST)[0]==mark_sha
                    cached=(mark_sha,p,digest,s)
            if cached and (E/'train').is_symlink():
                mark_sha,p,digest,s=cached
                f=(E/'train').resolve(strict=True)
                assert f.parent==E and re.fullmatch(r'fit-attempt-[01]',f.name)
                assert file_hash(LAST)[0]==mark_sha and stamp(p.stat(follow_symlinks=False))==s
                assert os.path.samefile(p,f/'epoch-10-compact.ckpt')
                slot=int(f.name.rsplit('-',1)[1]);cl=read(E/f'attempt-{slot}.claim.json')
                au=read(f/'complete-authenticated.json');st=read(f/'segment-terminal.json')
                rc=read(E/f'attempt-{slot}.result.json')
                assert rc['kind']=='COMPLETE' and verify_train(st,au,cl,rc['actual'])==digest
                try:
                    live=process_terminated(cl['unit'],au['invocation'])
                    vram=release_ok()
                except (FileNotFoundError,BlockingIOError):
                    pass
                else:
                    # Sole writer authority is original FIFO control, and only
                    # after stable completed E10 was independently hashed.
                    def exactly():
                        require_owner(owner)
                        check_active(R)
                        assert file_hash(LAST)[0]==mark_sha and stamp(p.stat(follow_symlinks=False))==s
                    verify=dict(checkpoint=str(f/'epoch-10-compact.ckpt'),sha256=digest,bytes=s[2],inode=s[1],
                        epoch=10,absolute_updates=7000,formal_worker_invocation=au['invocation'],
                        fit_unit=cl['unit'],fit_terminal_live=live,driver_used_mib=vram,
                        publication_permit_already_present=(E/'publish-permit.json').exists(),
                        export_permit_already_present=(E/'export-permit.json').exists())
                    put(D/'verified-e10.json',verify)
                    settled=controls(qpath,OLD,exactly,lambda x:txn_call(str(Q/'q'),x))
                    now=read(qpath); assert now['paused'] and now['pause_policy']['manual']
                    put(D/'terminal.json',dict(outcome='E10_VERIFIED_ORIGINAL_PAUSE_REQUESTED_PENDING_ACTUAL_DRAIN',
                       elapsed_s=time.monotonic()-started,verification=verify,controls=settled,
                       manual_paused_readback=True,no_e11_start_seen=not (R/'epoch-20').exists(),never_auto_resumes=True))
                    return 0
            # File events are primary; 1s timeout also revisits live unit/driver cleanup.
            wait_activity(fd,owner,1)
        raise TimeoutError('bounded watcher expired before safe E10')
    except (OSError,ValueError,KeyError,RuntimeError,AssertionError,subprocess.SubprocessError) as e:
        put(D/'terminal.json',dict(outcome='STOP_WITH_NO_FURTHER_ACTION',reason=repr(e),
            elapsed_s=time.monotonic()-started,control_attempted=settled is not None,never_auto_resumes=True))
        return 77
    finally:os.close(fd);os.close(owner)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--approval',required=True);a.add_argument('--pid',type=int,required=True)
    a.add_argument('--deadline',type=float,required=True);a.add_argument('--start-ticks',type=int,required=True)
    a.add_argument('--boot-id',required=True);z=a.parse_args()
    raise SystemExit(wait(z))
