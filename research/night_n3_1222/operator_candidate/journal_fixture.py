"""Test exact cursor-after-boot reconciliation with real isolated systemd process."""
import json, subprocess, time
import event_bridge as e
from pathlib import Path
tag='mmd-n3-private-cursor-fixture'
e.MATCH=('_SYSTEMD_USER_UNIT='+tag+'.service',)
cmd=['systemd-run','--user','--quiet','--wait','-u',tag+' --invalid'] # not used, exact argv constructed below
def event(word):
    subprocess.run(['systemd-run','--user','--quiet','--wait','--collect','-u',tag,
                    '--property=RuntimeMaxSec=infinity','/bin/echo',word],check=True)
event('old-before-cursor')
c=e.capture_newest()
assert isinstance(c,str) and c
# Represents native commit during startup reconciliation, before follow subscribes.
event('sealed-during-cursor-reconcile-gap')
with e.read_stream(c) as p:
    try:
        for line in p.stdout:
            js=json.loads(line)
            if js.get('MESSAGE')=='sealed-during-cursor-reconcile-gap':
                assert js.get('_SYSTEMD_USER_UNIT')==tag+'.service'
                print('REAL JOURNAL CURSOR GAP PASS',flush=True); break
        else:
            raise AssertionError('lost event after current cursor')
    finally:
        p.terminate();p.wait()
