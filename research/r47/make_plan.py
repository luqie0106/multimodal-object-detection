"""Write the finite, serial CPU task plan. Does not launch a workload."""
import argparse
import json
from pathlib import Path


def plan():
    python='{root}/.r45-envs/ltdetr/bin/python'
    stages=[]
    def stage(name, script, args, seconds=1800, family=None):
        row=dict(name=name, argv=[python,'-B','{root}/'+script,*args], max_seconds=seconds)
        if family: row['numeric_family']=family
        stages.append(row)
    def infer(name, role, selection, modes, cache=None, seconds=1800,family=None):
        args=['--root','{root}','--output','{out}/'+name+'/results',
              '--selection',selection,'--role',role,'--modes',','.join(modes),
              '--device','cpu','--budget-minutes',str(seconds//60)]
        if cache: args+=['--cache-dir','{out}/'+cache]
        stage(name,'research/r47/diagnose.py',args,seconds, family=family or 'h600-final')
    def score(name,diagnostics,role,mode):
        args=[
            '--root','{root}','--diagnostics','{out}/'+diagnostics+'/results',
            '--output','{out}/'+name+'/results','--role',role,'--mode',mode]
        if mode!='actual':
            baseline=diagnostics.rsplit('-',1)[0]+'-actual-score'
            args+=['--actual-score','{out}/'+baseline+'/results/score_subset.json']
        stage(name,'research/r47/score_subset.py',args,3600)
    # Validate all interventions on Final100 and bias sensitivity on Best79.
    for role,tag,modes in [('Final100','final', ['actual','off8','off16','off32','biasfix']),
                           ('Best79','best',['actual','biasfix'])]:
        name='admission-'+tag
        for mode in modes:
            arm=name+'-'+mode
            infer(arm,role,'fixed8',[mode],cache='feature-cache-'+name,family=name)
            score(arm+'-score',arm,role,mode)
    stage('rpsb','research/rpsb/preflight.py',[
        '--root','{root}','--output','{out}/rpsb/results'],1800)
    stage('depth','research/r47/depth_geometry.py',[
        '--dataset','{root}/datasets/Train2000','--output','{out}/depth/results',
        '--r46-cpu02','{root}/runs/ops/r46/cpu-02/results',
        '--r46-cpu03','{root}/runs/ops/r46/cpu-03/results'],900)
    # A fresh same-backend actual is the paired baseline. Each arm is scored
    # before the next inference arm starts. No Best79 H600 expansion is queued.
    for mode in ['actual','off8','off16','off32','biasfix']:
        name='h600-final-'+mode
        infer(name,'Final100','h600',[mode],cache='feature-cache',seconds=10800 if mode=='actual' else 7200)
        score(name+'-score',name,'Final100',mode)
    return dict(schema='mmd-r47-systemd-cpu-plan-v1',
        r45_updates='/mnt/mmdtraining/r45-large-1616-01/formal/updates.jsonl',
        r45_stage='/mnt/mmdtraining/r45-large-1616-01/logs/current_stage.txt',
        max_wall_seconds=36000,stages=stages,
        limits=dict(start_cores=[6,7],expansion_cores=[6,7,10,11],
            expansion_requires='8 R45 updates <=102% baseline, spare cores >80% idle, load<4, available memory>7GiB',
            pause='available memory<3.5GiB, stale R45>180s, or median 8 updates>105% baseline',
            resume='6 healthy samples, memory>5GiB, median<=103%',
            stop='R45 leaves train, 15min sustained pressure, RSS>5GiB, or finite wall budget'),
        scope='CPU only; no training or optimizer step; no Test1000; frozen pool and checkpoints')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:
        json.dump(plan(),f,indent=2)
        f.write('\n')
