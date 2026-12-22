"""Uses actual deployed R5 binary with disposable state root. No worker and no GPU."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from admission import checked_read, digest, enroll, put

def main():
    queue_source=sys.argv[1]
    d=Path(tempfile.mkdtemp(prefix='n3-private-r5-',dir='/tmp'))
    qdir=d/'native'
    qdir.mkdir()
    aut=d/'auto'
    aut.mkdir()
    s=qdir/'state.json'
    put(s, {'paused':False,'tasks':[]})
    cli=[sys.executable,queue_source,'--root',str(qdir)]


    def make(task):
        return dict(id=task,directory=str(d/task),cwd=str(d),gpu=False,authorized=True,
                    stages=[{'name':'private-never-exec','argv':['/bin/false']}])

    def make_file(task):
        spec=d/(task+'.json')
        put(spec,make(task))
        return spec

    def gate(q):
        return 'WAIT_PRODUCTION' if any(r['spec']['id']=='private-prod' and r['status']=='queued'
                                        for r in q['tasks']) else None

    prod=make_file('private-prod')
    subprocess.run([*cli,'add',str(prod)],check=True)
    spec=make_file('dot-night-1222-n3-reppoints-b')
    sha=digest(checked_read(spec))
    kwargs=dict(state_path=s,spec_path=spec,spec_sha=sha,state_dir=aut,
                verified=dict(task_id=spec.stem,prepared_spec_sha256=sha,schema='N3_R5_GROUP_ADMISSION_V1', status='ADMITTED_R5',prepared_spec_path=str(spec)),
                native_q=cli,check_priority=gate)
    assert enroll(**kwargs)=='WAIT_PRODUCTION'
    assert not list(aut.glob('*.intent.json'))
    subprocess.run([*cli,'cancel',prod.stem],check=True)
    def cut():raise InterruptedError('death immediately after committed native q add')
    try:
        enroll(**kwargs,after_add_hook=cut)
    except InterruptedError:
        pass
    else:
        raise AssertionError('missing cut')
    assert not list(aut.glob('*.ack.json'))
    assert enroll(**kwargs)=='ADOPTED_EXISTING'
    assert enroll(**kwargs)=='ADOPTED_EXISTING'
    rows=json.loads(s.read_text())['tasks']
    assert [r['status'] for r in rows]==['cancelled','queued']
    assert rows[-1]['spec']['id']==spec.stem
    # Re-pinned modified spec with same ID/direct path cannot adopt existing.
    other=d/'different.json'
    changed=make(spec.stem)
    changed['stages'][0]['argv']=['/bin/true']
    put(other,changed)
    new=digest(checked_read(other))
    try:
        enroll(**dict(kwargs,spec_path=other,spec_sha=new,verified=dict(kwargs['verified'],prepared_spec_sha256=new,prepared_spec_path=str(other))))
    except ValueError:
        pass
    else:
        raise AssertionError('collision permitted')
    print(f'R5 PRIVATE native append / production gate / cut after append / rerun twice / collision PASS {d}')

if __name__ == '__main__':
    main()
