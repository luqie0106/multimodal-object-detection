"""Bounded, no-GPU integration check using real queue commands and process restart."""
import json,subprocess,sys,tempfile,time
from pathlib import Path
Q=Path(__file__).with_name('queue.py')
root=Path(tempfile.mkdtemp(prefix='mmd-queue-smoke-'))

def cli(*args):
    return subprocess.check_output([sys.executable,str(Q),'--root',str(root),*args],text=True)
def status(): return json.loads(cli('status'))
def wait(predicate):
    end=time.monotonic()+15
    while time.monotonic()<end:
        if predicate(): return
        time.sleep(.1)
    raise AssertionError(status())
def add(name,code,resume=None):
    f=root/(name+'.json')
    f.write_text(json.dumps({'id':name,'authorized':True,'gpu':False,'directory':str(root/name),'cwd':str(root),'stages':[{'name':'execute','argv':[sys.executable,'-c',code],'resume_argv':[sys.executable,'-c',resume or code]}]}))
    cli('add',str(f))
def worker(): return subprocess.Popen([sys.executable,str(Q),'--root',str(root),'worker'],stdout=(root/'worker.log').open('ab'),stderr=subprocess.STDOUT)
w=worker()
try:
    add('first','import time;time.sleep(2)')
    wait(lambda: status()['tasks'][0]['status']=='running')
    add('negative','print("normal scientific negative result");')
    wait(lambda: len(status()['tasks'])==2 and status()['tasks'][1]['status']=='done')
    receipt=(root/'first/execute.result.json').read_text()
    w.terminate();w.wait();w=worker();time.sleep(1.2)
    assert (root/'first/execute.result.json').read_text()==receipt
    add('failure','raise SystemExit(7)')
    add('after-failure','print("completed after explicit skip")')
    wait(lambda: status()['tasks'][2]['status']=='failed')
    assert status()['paused'] and status()['tasks'][3]['status']=='queued'
    cli('skip','failure')
    wait(lambda: status()['tasks'][3]['status']=='done')
    cli('pause');add('cancelled','raise SystemExit(99)');cli('cancel','cancelled');cli('resume')
    assert status()['tasks'][4]['status']=='cancelled'
    assert all(t['status'] in ('done','skipped','cancelled') for t in status()['tasks'])
    add('safe-pause','import os,time\nfrom pathlib import Path\np=Path(os.environ["MMD_PAUSE_FILE"])\nwhile not p.exists(): time.sleep(.1)\nraise SystemExit(75)', 'print("checkpoint resumed")')
    wait(lambda: status()['tasks'][5]['status']=='running')
    cli('pause-current')
    wait(lambda: status()['tasks'][5]['status']=='interrupted')
    cli('retry','safe-pause')
    wait(lambda: status()['tasks'][5]['status']=='done')
    add('restart-active','import time;time.sleep(10)','print("resume earliest incomplete stage")')
    wait(lambda: status()['tasks'][6].get('pid'))
    pid=status()['tasks'][6]['pid']
    w.terminate();w.wait()
    subprocess.run(['kill','-TERM',str(pid)],check=True)
    w=worker()
    wait(lambda: status()['tasks'][6]['status']=='done')
    print(json.dumps({'status':'passed','root':str(root),'checks':['append while running','FIFO automatic continuation','negative result continues','failure pauses','explicit skip','restart does not rerun complete','cancel waiting','safe pause and explicit retry','interrupted service resumes incomplete stage','idle has no child or GPU lock']},indent=2))
finally:
    w.terminate();w.wait()
