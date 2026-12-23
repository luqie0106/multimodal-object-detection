"""Render guarded N3 R5 specs. This script never writes queue state."""
import argparse,json,re
from pathlib import Path
H=Path.home(); R=H/'projects/mmd';D=H/'.local/share/mmd-q-ssd-20261221/cli-night-1222/n3-reppoints'
AUTH='Sentinel_f7544aad2c0c8191aed145035d4a9ce9: N3a approved, N3b conditional; no running time cutoff'
def spec(m,p,after,attempt=0,scratch_task_id=None,prestart_repair=False):
    assert 0<=attempt<=99
    if prestart_repair: assert (m,p,attempt)==('smoke','a',1) and not after and scratch_task_id is None
    entry='r5-entry-v6.sh' if prestart_repair else 'r5-entry-v5.sh'
    group='dot-night-1222-n3-reppoints-'+p
    idx=f'{attempt:02d}'
    if m=='smoke':
        task='dot-night-1222-n3-rp9-cuda-admit-'+p+(f'-r{idx}' if attempt else '')
        d=D/m/p/f'attempt-r{idx}'/'train';terminal=d.parent/'admission.json';modes=('pilot1','pilot2')
    else:
        task=group+(f'-r{idx}' if attempt else '')
        d=D/m/p/f'attempt-r{idx}'/'train';terminal=d.parent/'gpu-terminal.json';modes=('fit','export')
        base='dot-night-1222-n3-rp9-cuda-admit-'+p
        prior=scratch_task_id or base
        assert re.fullmatch(re.escape(base)+r'(?:-r[0-9]{2})?',prior)
        assert not (set(after)&{base}-{prior}), 'spec must not depend on an earlier deferred scratch task'
        if prior not in after:after=[*after,prior]
    rows=[]
    for a in modes:
        sid=p.upper()+'-'+a
        def cmd(argument):return ['/bin/bash',str(D/'code'/entry),p,m,argument,task,sid,idx]
        v={'name':sid,'argv':cmd(a),'resume_argv':cmd(a if m=='smoke' else a+'-resume')}
        if m=='formal':v['restart_checkpoint']={'receipt':a+'-rolling.json','generation_prefix':'step-','exit_codes':[-9]}
        rows.append(v)
    return {'id':task,'authorized':True,'authorization':AUTH,'directory':str(d),'cwd':str(R),'gpu':True,
            'after':after,'requires_artifacts':[],'env':dict(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),
            'stages':rows,'terminal_receipt':str(terminal),'complete_outcomes':['COMPLETE']}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('smoke','formal'));p.add_argument('phase',choices=('a','b'))
    p.add_argument('--after',action='append',default=[]);p.add_argument('--attempt',type=int,default=0);p.add_argument('--scratch-task-id');p.add_argument('--prestart-repair',action='store_true');z=p.parse_args()
    print(json.dumps(spec(z.mode,z.phase,z.after,z.attempt,z.scratch_task_id,z.prestart_repair),indent=2))
