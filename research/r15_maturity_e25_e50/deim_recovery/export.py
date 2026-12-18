"""Only add exact legacy import closure, delegate all numeric operations to first implementation."""
import argparse, importlib.util, os, sys
from pathlib import Path
import hashlib, json
D=Path(__file__).resolve().parent
R=Path.home()/'projects/mmd'
EARLIER=R/'runs/research/r15-maturity-e25-e50-20261218a'
RF_BILL='122de48a68f5e1d08521773b52ef6498fa76770f3581dd0759e0d2dd757c7ad0'
def dig(q):return hashlib.sha256(q.read_bytes()).hexdigest()
def bind():
    p=json.loads((D/'deployment.json').read_text()) if (D/'deployment.json').exists() else None
    if p:
        assert dig(EARLIER/'export.py')==p['original_export_sha256']
        assert dig(EARLIER/'service.json')==RF_BILL
    q=D/'deps'
    pins=json.loads((D/'imports.json').read_text())
    assert {x.name for x in q.iterdir()}==set(pins)
    for n,h in pins.items():
        assert not (q/n).is_symlink() and dig(q/n)==h and dig(R/n)==h
    ext=D/'pinned_binary'
    binary=dict((n,h) for h,n in (x.split('  ',1) for x in (D/'binary-sha256s.txt').read_text().splitlines()))
    live={f'./{x.relative_to(ext)}' for x in ext.rglob('*') if x.is_file()}
    assert live==set(binary) and all(not (ext/n).is_symlink() and dig(ext/n)==h for n,h in binary.items())
    sys.path.insert(0,str(ext))
    sys.path.insert(0,str(q))
    sys.path.insert(1,str(R/'runs/ops/recovery-memory-v1-20261218a'))
    s=importlib.util.spec_from_file_location('frozen_first_export',EARLIER/'export.py')
    x=importlib.util.module_from_spec(s);s.loader.exec_module(x)
    return x
def main(a):
    x=bind()
    if a.cpu_closure:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
        s,j,rep,m,im=x.family('deim')
        sys.path.insert(0,str(x.BASE/'source'))
        import r15_deimv2 as src
        src.ROOT=R
        p=rep['identity']['recipe']
        src.runtime(p)
        import torch
        from engine.core import YAMLConfig
        assert not torch.cuda.is_initialized()
        for n in ('e06_inference_eval','make_results_zip','multimodal_config'):
            assert Path(sys.modules[n].__file__).resolve().parent==D/'deps'
        print(json.dumps(dict(outcome='PASS_REAL_PINNED_IMPORT_CLOSURE_CPU_ONLY',
                    engine_runtime=p['runtime'],imports=json.loads((D/'imports.json').read_text()),
                    gpu=False,mature_frames=len(im),e100='not tested in this CPU phase')))
    else:
        try: return x.run(a)
        except Exception as e:
            if a.out.exists() and not (a.out/'terminal.json').exists():
                x.atom(a.out/'terminal.json',dict(status='ENGINEERING_STOP',error=repr(e),epoch=a.epoch,family='deim'))
            raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('family',choices=['deim'])
    p.add_argument('--epoch',type=int,choices=[25,50,100]);p.add_argument('--out',type=Path)
    p.add_argument('--deadline',type=float);p.add_argument('--cpu-closure',action='store_true')
    a=p.parse_args()
    sys.exit(main(a))
