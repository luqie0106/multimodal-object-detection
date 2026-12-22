"""Compact execution facts only. Preserve every earlier snapshot and original log."""
import time,sys,subprocess,hashlib,json
from pathlib import Path
D=Path(__file__).resolve().parents[1]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def command(*args):
    return subprocess.check_output(args,text=True).strip()
def main():
    mount=command('findmnt','-T',str(D),'-no','SOURCE')
    assert mount=='/dev/nvme0n1p3[/MMD-Astra-Q-20261221]'
    out=dict(time=command('date','-Iseconds'),mount=mount,available_bytes=int(command('df','--output=avail','-B1',str(D)).splitlines()[-1]),
             interpreter=sys.executable,project=command('git','rev-parse','HEAD'),source={},units={},checkpoints={})
    for p in sorted((D/'src').glob('*')):
        if p.suffix in ('.sh','.py'):out['source'][p.name]=digest(p)
    for p in sorted(D.glob('af22-*.log')):
        name=p.stem
        fields=('ActiveState','SubState','Result','ExecMainStartTimestamp','ExecMainExitTimestamp',
                'ExecMainStatus','MemoryPeak','CPUUsageNSec','Nice','CPUWeight','IOSchedulingClass')
        rec=dict(v.split('=',1) for v in command('systemctl','--user','show',name+'.service',
            *['--property='+f for f in fields]).splitlines())
        if rec.get('ExecMainExitTimestamp'):
            rec['log_sha256']=digest(p)
        else:
            rec.pop('ExecMainStatus',None)
        rec['entry']=p.read_text(errors='replace').splitlines()[0][:140] if p.stat().st_size else None
        if name=='af22-replay2':rec['note']='empty file after failed local sed, exit 0 is not a replay'
        out['units'][name]=rec
    for p in (D/'out').glob('*/epoch-*.pt'):
        out['checkpoints'][str(p.relative_to(D))]=digest(p)
    with (D/'out'/sys.argv[1]).open('x') as f:json.dump(out,f,indent=2,sort_keys=True)
if __name__=='__main__':main()
