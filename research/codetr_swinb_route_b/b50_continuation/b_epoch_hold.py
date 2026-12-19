"""Single-attempt owner epoch boundary request; no process, GPU or FIFO control."""
import contextlib
import fcntl
import json
import os
import re
import stat
import time
from pathlib import Path

from b50_guard import check, read, sha, STEPS_PER_EPOCH

SCOPE='mmd-owner-epoch-hold-v1'
from b_day_window import WINDOW_STOP,validate as validate_window,decision as window_decision

STOP='STOPPED_AFTER_OWNER_EPOCH_BOUNDARY'
AUTH='Sentinel_f8d89127a5308191aa662cb609b16cc5'
H='[a-f0-9]{64}'
NONCE='[a-f0-9]{32}'
SENTINEL='Sentinel_[a-f0-9]{32}'
MAX_TTL=4*60*60
OUTCOMES=(STOP,'B50_E20_TRAIN_FORWARD_AND_OFFICIAL_NATIVE_SCORE_COMPLETE')

def durable(path,x,*,replace=False):
    # Call under the same lock as the reader; immutable objects never overwrite.
    from b50_continue import tick
    tick(path,x,replace=replace)

class EpochControl:
    def __init__(self, directory, permit):
        self.dir=Path(directory)
        self.p=permit
        self.path=self.dir/'boundary-state.json'
        self.request=self.dir/'hold-after-epoch.json'
        self.receipt=self.dir/'intentional-stop.json'
        self.identity={k:permit[k] for k in ('task_id','recipe_sha256','run_token')}
        if (not re.fullmatch('[a-z0-9-]{1,96}',self.identity['task_id'])
            or not re.fullmatch(H,self.identity['recipe_sha256'])
            or not re.fullmatch(NONCE,self.identity['run_token'])
            or not 10<=permit['prior_epoch']<permit['target_epoch']==20
            or permit['epoch_hold_feature_authorization']!=AUTH
            or permit['recipe_sha256']!=permit['continuation_protocol_sha256']):
            raise ValueError('wrong single-attempt owner hold identity')

    def prepare(self):
        self.dir.mkdir(mode=0o700,exist_ok=False)
        self.lock=self.dir/'control.lock'
        with self.lock.open('x') as f:
            f.flush();os.fsync(f.fileno())
        (self.dir/'verified').mkdir(mode=0o700)
        durable(self.path,{**self.identity,'completed_epoch':self.p['prior_epoch'],
                          'active_epoch':None,'phase':'READY'})

    @contextlib.contextmanager
    def _locked(self):
        fd=os.open(self.dir/'control.lock',os.O_RDWR|os.O_NOFOLLOW)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):raise ValueError('malformed epoch control lock')
            fcntl.flock(fd,fcntl.LOCK_EX)
            yield
        finally:os.close(fd)

    @staticmethod
    def _private_json(P):
        s=P.lstat()
        if not stat.S_ISREG(s.st_mode) or s.st_uid!=os.getuid() or s.st_mode & 0o022 or s.st_size>16384:
            raise ValueError('epoch request/state must be owner-written bounded regular JSON')
        return read(P)

    def _state(self):
        s=self._private_json(self.path)
        if {k:s.get(k) for k in self.identity}!=self.identity:
            raise ValueError('wrong owner-run boundary state')
        return s

    def _valid_request(self,q,completed,now):
        expected=set(self.identity)|{'scope','owner_authorization','request_nonce',
                'target_epoch','issued_unix','expires_unix'}
        low=max(self.p['prior_epoch'],completed)
        if (set(q)!=expected or q['scope']!=SCOPE or {k:q[k] for k in self.identity}!=self.identity
            or not re.fullmatch(SENTINEL,str(q['owner_authorization']))
            or not re.fullmatch(NONCE,str(q['request_nonce']))
            or type(q['target_epoch']) is not int or not low<q['target_epoch']<=self.p['target_epoch']
            or type(q['issued_unix']) is not int or type(q['expires_unix']) is not int
            or not q['issued_unix']<=now<q['expires_unix']<=q['issued_unix']+MAX_TTL):
            raise ValueError('hold request invalid, already crossed, expired, or different run')
        return q

    def submit(self,packet,expected_sha,*,now=None):
        now=int(time.time()) if now is None else now
        packet=Path(packet)
        with self._locked():
            q=self._private_json(check(packet,expected_sha))
            s=self._state()
            if s['phase'] not in ('READY','RUNNING'):
                raise ValueError('epoch request not accepting after boundary/terminal')
            q=self._valid_request(q,s['completed_epoch'],now)
            if self.request.exists():raise FileExistsError('one owner request already installed; cannot replace silently')
            # Store byte-for-byte independent request identity, not reserialized canon.
            import hashlib, tempfile
            data=packet.read_bytes()
            if hashlib.sha256(data).hexdigest()!=expected_sha or json.loads(data)!=q:
                raise ValueError('owner request changed while being read')
            fd,pending=tempfile.mkstemp(prefix='.owner-hold-',dir=self.dir)
            try:
                with os.fdopen(fd,'wb') as w:
                    w.write(data);w.flush();os.fchmod(w.fileno(),0o400);os.fsync(w.fileno())
                os.link(pending,self.request,follow_symlinks=False)
            finally:os.unlink(pending)
            try:
                check(self.request,expected_sha)
                fd=os.open(self.dir,os.O_DIRECTORY)
                try:os.fsync(fd)
                finally:os.close(fd)
            except BaseException:
                self.request.unlink()
                raise
            return dict(epoch=q['target_epoch'],request_sha256=expected_sha,
                        task_id=self.identity['task_id'],existing_queue_changed=False)

    def _pending(self,completed):
        if not self.request.exists() and not self.request.is_symlink():return None
        value=self._private_json(self.request)
        now=int(time.time())
        if type(value.get('expires_unix')) is int and value['expires_unix']<=now:
            # Validate shape/ancestry/target as of original acceptance before rejecting as stale.
            old=value.get('issued_unix')
            if type(old) is not int:self._valid_request(value,completed,now)
            self._valid_request(value,completed,old)
            p=self.dir/('expired-'+value['request_nonce']+'.json')
            durable(p,dict(outcome='REJECTED_EXPIRED_OWNER_EPOCH_REQUEST',
                           request_sha256=sha(self.request),observed_unix=now))
            os.rename(self.request,self.dir/('expired-'+value['request_nonce']+'-original.json'))
            fd=os.open(self.dir,os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)
            return None
        return self._valid_request(value,completed,now)

    def first_epoch(self,epoch):
        with self._locked():
            s=self._state()
            if s['phase']!='READY' or epoch!=s['completed_epoch']+1:
                raise ValueError('attempt already started or wrong first epoch')
            self._pending(s['completed_epoch'])
            durable(self.path,{**s,'phase':'RUNNING','active_epoch':epoch},replace=True)

    def boundary(self,epoch,saved,verified,checkpoint,*,final_pair=None,window=None):
        """Called after real detached reader, once, before constructing any next-epoch iterator."""
        with self._locked():
            s=self._state()
            if (s['phase']!='RUNNING' or s['active_epoch']!=epoch or s['completed_epoch']+1!=epoch
                or (epoch==self.p['target_epoch'])!=(final_pair is not None)):
                raise ValueError('wrong epoch publication phase')
            stamp=Path(checkpoint).lstat()
            if (type(saved.get('bytes')) is not int or saved['bytes']<1 or saved['epoch']!=epoch
                or list((stamp.st_dev,stamp.st_ino,stamp.st_size,stamp.st_mtime_ns))!=saved['stamp']
                or not re.fullmatch(H,str(saved['sha256'])) or saved['bytes']!=stamp.st_size
                or verified.get('outcome')!='INDEPENDENT_EPOCH_CPU_LOAD_VERIFIED'
                or verified.get('epoch')!=epoch or verified.get('absolute_update')!=epoch*STEPS_PER_EPOCH
                or verified.get('checkpoint_sha256')!=saved['sha256'] or verified.get('stamp')!=saved['stamp']
                or verified.get('reader_sha256')!=self.p['boundary_reader_sha256']
                or verified.get('task_id')!=self.identity['task_id']
                or verified.get('run_token')!=self.identity['run_token']):
                raise ValueError('no same epoch verified, unchanged post-save inode')
            q=self._pending(s['completed_epoch'])
            hit=q is not None and q['target_epoch']==epoch
            auto=window is not None
            if auto:
                validate_window(self.p)
                if (final_pair is not None or window.get('admitted') is not False or window!=window_decision(
                  self.p,epoch+1,window['observed_full_epoch_s'],window['phase_remaining_s'],window['observed_unix'])):
                    raise ValueError('only an authenticated day-window non-admission can stop after a saved epoch')
            if hit or auto:
                vr=self.dir/'verified'/f'epoch-{epoch:02d}.json'
                if self._private_json(vr)!=verified:raise ValueError('unsealed reader receipt')
                stop={**self.identity,'outcome':STOP if hit else WINDOW_STOP,
                      'request_sha256':sha(self.request) if hit else None,
                      'request_nonce':q['request_nonce'] if hit else None,
                      'owner_authorization':q['owner_authorization'] if hit else self.p['day_window']['day_owner'],
                      'epoch':epoch,'absolute_update':epoch*STEPS_PER_EPOCH,'next_epoch':epoch+1,
                      'compact_sha256':saved['sha256'],'checkpoint':str(checkpoint),
                      'checkpoint_bytes':saved['bytes'],'checkpoint_kind':saved['kind'],
                      'independent_readback_sha256':sha(vr),'no_next_update':True,
                      'no_auto_resume':True,'H600_read':False,'test1000_read':False,
                      'e20_pair':final_pair}
                if not hit:stop['window_admission']=window
                durable(self.receipt,stop)
            final=epoch==self.p['target_epoch']
            state={**s,'phase':(STOP if hit else WINDOW_STOP if auto else 'COMPLETE_FIT' if final else 'RUNNING'),
                   'completed_epoch':epoch,'active_epoch':None if hit or auto or final else epoch+1,
                   'checkpoint_sha256':saved['sha256']}
            durable(self.path,state,replace=True)
            return stop if hit or auto else None

def released_hold(block,p):
    """No late phase may infer a stop just from a reader file or wrapper exit."""
    ctl=EpochControl(block/'epoch-control',p)
    f=block/'fit-release.json'
    z=read(f)
    if z.get('outcome')!=STOP:return None
    a=read(check(ctl.receipt,z['intentional_stop_sha256']))
    s=ctl._state()
    q=read(check(ctl.request,a['request_sha256']))
    r=read(check(ctl.dir/'verified'/f"epoch-{a['epoch']:02d}.json",a['independent_readback_sha256']))
    if (z.get('gpu_released') is not True or z.get('exit_code')!=0 or not (z.get('invocation') or {}).get('invocation')
        or z.get('actual_gpu_lock_s',0)<=0 or z.get('actual_cpu_core_s',0)<=0 or z.get('actual_wall_s',0)<=0
        or any((q.get(k),a.get(k),s.get(k))!=(v,v,v) for k,v in ctl.identity.items())
        or q['scope']!=SCOPE or q['target_epoch']!=a['epoch'] or a.get('outcome')!=STOP or s['phase']!=STOP
        or s['active_epoch'] is not None or z['epoch']!=s['completed_epoch'] or z['epoch']!=a['epoch']
        or z['updates']!=a['absolute_update'] or a['absolute_update']!=a['epoch']*STEPS_PER_EPOCH
        or a['checkpoint']!=str(block/'fit/latest.ckpt') or s['checkpoint_sha256']!=a['compact_sha256']
        or r.get('outcome')!='INDEPENDENT_EPOCH_CPU_LOAD_VERIFIED' or r['epoch']!=a['epoch']
        or r['checkpoint_sha256']!=a['compact_sha256'] or r['reader_sha256']!=p['boundary_reader_sha256']
        or not a['no_next_update'] or not a['no_auto_resume'] or a['H600_read'] or a['test1000_read']):
        raise ValueError('invalid intentional epoch stop or GPU release')
    st=(block/'fit/latest.ckpt').lstat()
    if [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]!=r['stamp']:
        raise ValueError('accepted stop resume inode is no longer the independently read one')
    return a

def released_window(block,p):
    """No deadline hold is assigned to a stale/missing checkpoint or unsafe GPU terminal."""
    validate_window(p)
    ctl=EpochControl(block/'epoch-control',p)
    f=block/'fit-release.json'
    z=read(f)
    if z.get('outcome')!=WINDOW_STOP:return None
    a=read(check(ctl.receipt,z['intentional_stop_sha256']))
    s=ctl._state(); e=a['epoch']
    r=read(check(ctl.dir/'verified'/f"epoch-{e:02d}.json",a['independent_readback_sha256']))
    w=a['window_admission'];cp=block/'fit/latest.ckpt';st=cp.lstat()
    if (z.get('gpu_released') is not True or z.get('exit_code')!=0 or not (z.get('invocation') or {}).get('invocation')
        or a['outcome']!=WINDOW_STOP or s['phase']!=WINDOW_STOP or s['active_epoch'] is not None
        or any(a.get(k)!=v or s.get(k)!=v for k,v in ctl.identity.items())
        or not p['prior_epoch']<e<p['target_epoch'] or a['next_epoch']!=e+1
        or w['admitted'] is not False or w!=window_decision(p,e+1,w['observed_full_epoch_s'],w['phase_remaining_s'],w['observed_unix'])
        or w['hard_unix']!=p['day_window']['hard_unix'] or w['preferred_unix']!=p['day_window']['preferred_unix']
        or w['extension_grant']!=p['day_window']['extension_owner']
        or a['request_sha256'] is not None or a['request_nonce'] is not None
        or not a['no_next_update'] or not a['no_auto_resume'] or a['H600_read']
        or r['outcome']!='INDEPENDENT_EPOCH_CPU_LOAD_VERIFIED' or r['epoch']!=e
        or r['reader_sha256']!=p['boundary_reader_sha256']
        or r['fit_invocation']!=z['invocation']['invocation'] or z['updates']!=700*e
        or [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]!=r['stamp']
        or a['checkpoint']!=str(cp) or a['compact_sha256']!=r['checkpoint_sha256']
        or s['checkpoint_sha256']!=r['checkpoint_sha256'] or z['epoch']!=e or a['absolute_update']!=700*e):
        raise ValueError('unauthenticated day window checkpoint or actual device release')
    return a
