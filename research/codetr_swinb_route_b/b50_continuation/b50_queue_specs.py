"""Create four reviewable native FIFO specs, never add or start them."""
import os
from pathlib import Path
import sys

from b50_formal_preflight import BASE, G, LR_AUTH, SCOPE, proof, read, check
from b50_continue import tick

D=Path(__file__).resolve().parent


def prepare(p,pin):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('CPU preparation only')
    q=read(check(p,pin))
    for name,h in q['source'].items():check(p.parent/name,h)
    if (q['scope'],q['owner_approval'],q['target_updates'],q['fit_time_gpus'],q['fit_block_gpu_s'])!=(SCOPE,LR_AUTH,35000,30000,7500):
        raise ValueError('single approved absolute dose / exact hard ceilings required')
    proof(q)
    s=D/'formal-native-fifo'
    s.mkdir(mode=0o700)
    for e in (20,30,40,50):
        block=BASE/f'block-{e}'
        f=s/f'e{e}';f.mkdir()
        head=['/usr/bin/env','CUDA_VISIBLE_DEVICES=','PYTHONDONTWRITEBYTECODE=1','/usr/bin/python3','-Bu']
        dispatch=head+[str(D/'dispatch_b50_block.py'),str(e)]
        prep=head+[str(D/'b50_formal_preflight.py'),str(p),pin,str(e)]
        spec=dict(id=f'astra-codetr-b50-e{e}-20261218a',authorized=True,authorization=LR_AUTH,cwd=str(BASE.parent.parent.parent),
            gpu=True,directory=str(f/'fifo'),terminal_receipt=str(block/'forward-release.json'),
            stages=[dict(name=f'B50-E{e}-bind-exact-prior',argv=prep),
                    dict(name=f'B50-E{e}-resume-train',argv=dispatch+['fit',str(block)]),
                    dict(name=f'B50-E{e}-H600-dual-forward',argv=dispatch+['forward',str(block)])])
        tick(f/'queue.release.json',spec)
    print(s)

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('authorized owner manifest and canonical SHA required')
    prepare(Path(sys.argv[1]).resolve(strict=True),sys.argv[2])
