set -eo pipefail
cd "$HOME/projects/mmd"
job="$PWD/runs/research/c3r-20261214a"
source runs/research/kiro-round14-s3-20261213a/env.sh
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
/usr/bin/time -v -o "$job/score-retry.time" "$CPU_PY" -Bu - "$job/src/gates.py" <<'PY'
import sys,pickle,numpy as np
from pathlib import Path
class Compat(pickle.Unpickler):
    def find_class(self,module,name):
        if module in ('numpy._core.numeric','numpy._core.multiarray'):
            module=module.replace('numpy._core.','numpy.core.')
        return super().find_class(module,name)
p=Path(sys.argv[1])
src=p.read_text()
old="with (out/'H.pkl').open('rb') as f:bank=pickle.load(f)"
assert src.count(old)==1
src=src.replace(old,"with (out/'H.pkl').open('rb') as f:bank=Compat(f).load()")
print("CPU-only retry; NumPy",np.__version__,"; compatibility limited to H.pkl module paths",flush=True)
sys.argv=[str(p),'authorized-gates']
exec(compile(src,str(p),'exec'),{'__file__':str(p),'__name__':'__main__','Compat':Compat})
PY
