"""Local systemd event transport; it observes native receipts, never owns a GPU or timer."""
import subprocess
import json
import re
from pathlib import Path

MATCH = ('_SYSTEMD_USER_UNIT=mmd-training-queue.service','+','SYSLOG_IDENTIFIER=mmd-n3-wake')
CMD = ('/usr/bin/journalctl','--user','--no-pager','-o','json')


def capture_newest(match=None):
    if match is None:match=MATCH
    raw=subprocess.run([*CMD,'-n','1',*match],check=True,capture_output=True,text=True).stdout
    for line in raw.splitlines()[::-1]:
        if line.startswith('{'):
            c=json.loads(line).get('__CURSOR')
            if isinstance(c,str) and c:
                return c
    return None


def read_stream(cursor,match=None):
    if match is None:match=MATCH
    # When no retained history exists, include all events after the earliest available.
    start=['--after-cursor='+cursor] if cursor else ['--lines=all']
    return subprocess.Popen([*CMD,*start,'--follow',*match],stdout=subprocess.PIPE,text=True)


def trigger(o, ids, units=()):
    if o.get('USER_UNIT') in units:
        return True # advisory only; causality verified against actual disk plus native state
    if o.get('SYSLOG_IDENTIFIER')=='mmd-n3-wake':
        # Message is only an advisory wake. Admission re-reads durable pinned bytes.
        return o.get('MESSAGE') in ('analysis-sealed','priority-plan-committed','fixture')
    if o.get('_SYSTEMD_USER_UNIT')!='mmd-training-queue.service':
        return False
    msg=o.get('MESSAGE')
    if not isinstance(msg,str):
        return False
    words=msg.split()
    return bool(len(words)>=3 and (words[0] in ids if ids is not None else re.fullmatch(r'[A-Za-z0-9_.-]+',words[0])) and words[1].startswith('outcome=')
                and words[2].startswith('safe='))


def follow(reconcile, ids, on_cursor=None, units=()):
    # Capture first, then full reconciliation. The journal range covers the race.
    match=list(MATCH)
    for unit in units:match+=['+', 'USER_UNIT='+unit]
    cursor=capture_newest(match)
    reconcile('startup')
    stream=read_stream(cursor,match)
    try:
        assert stream.stdout is not None
        for line in stream.stdout:
            try:o=json.loads(line)
            except (ValueError,TypeError):continue
            if trigger(o,ids,units):
                reconcile('terminal-or-explicit-local-event')
                if on_cursor:on_cursor(o.get('__CURSOR'))
        rc=stream.wait()
    finally:
        # Only the private journal reader is terminated. R5/its tasks are untouched.
        try:
            if stream.poll() is None:
                stream.terminate()
                try: stream.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    stream.kill(); stream.wait()
        finally:
            if stream.stdout is not None:stream.stdout.close()
    # A restart always performs full reconcile, not a fake scientific terminal.
    raise RuntimeError('local journal event stream exited: '+str(rc))
