"""Crash-idempotent N3 handoff into native R5; never runs GPU or treats JSON as shell."""
import contextlib
import fcntl
import hashlib
import json
import os
import stat
import subprocess
import tempfile
from pathlib import Path

from decision import parse


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def checked_read(path):
    p = Path(path)
    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise ValueError('not a direct regular receipt')
        return f.read()


def pin(path, expected):
    raw = checked_read(path)
    if digest(raw) != expected:
        raise ValueError('pinned bytes changed for '+str(path))
    return parse(raw)


def put(path, obj):
    p = Path(path)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix='.'+p.name+'.')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(obj, f, sort_keys=True, allow_nan=False)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, p)
        parent = os.open(p.parent, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(parent)
        finally: os.close(parent)
    finally:
        with contextlib.suppress(FileNotFoundError): os.unlink(tmp)


def exact_existing(queue, spec):
    matches = [r for r in queue['tasks'] if
               r['spec']['id'] == spec['id'] or r['spec']['directory'] == spec['directory']]
    if not matches:
        return None
    if len(matches) != 1 or matches[0]['spec'] != spec:
        raise ValueError('native queue ID/directory collision, refusing takeover')
    return matches[0]


def enroll(*, state_path, spec_path, spec_sha, state_dir, verified, native_q, check_priority,
           after_add_hook=None):
    """Call only after signature/artifact/cap verification. native_q is pinned argv, not shell."""
    state_dir, spec_path = Path(state_dir), Path(spec_path)
    spec = pin(spec_path, spec_sha)
    if spec.get('authorized') is not True or verified.get('task_id') != spec['id']:
        raise ValueError('scope mismatch')
    kind=(verified.get('schema'),verified.get('status'))
    lanes={('N3_R5_GROUP_ADMISSION_V1','ADMITTED_R5'):'admissions',
           ('N3_R5_SMOKE_ADMISSION_V1','ADMITTED_SMOKE'):'smoke-permits'}
    if (verified.get('prepared_spec_sha256')!=spec_sha
        or verified.get('prepared_spec_path')!=str(spec_path) or kind not in lanes):
        raise ValueError('unbound nomination')
    intent = state_dir/(spec['id']+'.intent.json')
    ack = state_dir/(spec['id']+'.ack.json')
    admission = state_dir/lanes[kind]/(spec['id']+'.json')
    admission.parent.mkdir(mode=0o700,exist_ok=True)
    with (state_dir/'admission.lock').open('a+') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        prior = parse(checked_read(intent)) if intent.exists() else None
        if prior and prior != verified:
            raise ValueError('inconsistent durable enrollment intent')
        q = json.loads(checked_read(state_path))
        existing = exact_existing(q, spec)
        if existing:
            if not prior or not admission.exists() or parse(checked_read(admission)) != verified:
                raise ValueError('native row exists without matching local admission: no adoption')
            put(ack, dict(task_id=spec['id'], spec_sha256=spec_sha, observed_status=existing['status']))
            return 'ADOPTED_EXISTING'
        if ack.exists():
            raise ValueError('previous native ack exists but row vanished')
        hold = check_priority(q)
        if hold:
            return hold
        if not prior:
            put(intent,verified)
        if admission.exists():
            if parse(checked_read(admission)) != verified:
                raise ValueError('immutable admission changed')
        else:
            # The fixed launcher checks this immutable identity before starting its first update.
            put(admission,verified)
        # Revalidate bytes late; q itself serializes append under existing control.lock.
        if pin(spec_path,spec_sha) != spec:
            raise ValueError('native spec changed')
        code = subprocess.run([*native_q,'add',str(spec_path)], check=False).returncode
        if after_add_hook is not None:
            after_add_hook() # Crash injection only in the private test.
        q = json.loads(checked_read(state_path))
        existing = exact_existing(q,spec)
        if existing is None:
            return 'WAIT_NATIVE_ADD_REJECTED' if code else 'ERROR_NATIVE_APPEND_NOT_VISIBLE'
        put(ack,dict(task_id=spec['id'],spec_sha256=spec_sha,observed_status=existing['status']))
        return 'ACCEPTED_NATIVE'
