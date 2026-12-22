"""Render train lane (not scheduler). Coordinator binds prior R5 IDs and owns q add."""
import argparse, json
from pathlib import Path
H=Path.home(); R=H/'projects/mmd'; D=H/'.local/share/mmd-q-ssd-20261221/cli-night-1222/n3-reppoints'
AUTH='Sentinel_f7544aad2c0c8191aed145035d4a9ce9: N3a approved, N3b conditional, no running time cutoff'
def spec(m,p,after):
    if m=='smoke':
        task='dot-night-1222-n3-rp9-cuda-admit-'+p
        d=D/m/p/'r5'; terminal=D/m/p/'admission.json'; modes=('pilot1','pilot2')
    else:
        task='dot-night-1222-n3-reppoints-'+p
        d=D/m/p/'train';terminal=D/m/p/'gpu-terminal.json';modes=('fit','export')
        prior='dot-night-1222-n3-rp9-cuda-admit-'+p
        if prior not in after:after=[*after,prior]
    stage=[]
    for a in modes:
        sid=p.upper()+'-'+a
        def command(argument):
            return ['/bin/bash',str(D/'code/r5-entry.sh'),p,m,argument,task,sid]
        q={'name':sid,'argv':command(a),'resume_argv':command(a if m=='smoke' else a+'-resume')}
        if m=='formal':q['restart_checkpoint']={'receipt':a+'-rolling.json','generation_prefix':'step-','exit_codes':[-9]}
        stage.append(q)
    return {'id':task,'authorized':True,'authorization':AUTH,'directory':str(d),'cwd':str(R),'gpu':True,
            'after':after,'requires_artifacts':[],'env':dict(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),
            'stages':stage,'terminal_receipt':str(terminal),'complete_outcomes':['COMPLETE']}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('smoke','formal'));p.add_argument('phase',choices=('a','b'));p.add_argument('--after',action='append',default=[]);z=p.parse_args()
    print(json.dumps(spec(z.mode,z.phase,z.after),indent=2))
