"""R44 production bindings; old R43/round8 seals remain immutable."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.r43_production.common import ROOT,read,save,sha,checked,official,validate_export
OPS=ROOT/'runs/ops/r44-production'
RECIPE=ROOT/'research/r44_production/recipes.json'


def frozen(require_adaptation=False):
    f=read(RECIPE);seal=read(OPS/'freeze.json');checked(RECIPE,seal['recipe_sha256'])
    for p,h in seal['sources'].items():checked(ROOT/p,h)
    if require_adaptation:
        a=read(OPS/'adaptation/report.json');assert a['exit_code']==0 and a['recipe_sha256']==seal['recipe_sha256']
        assert a['source_sha256']==sha(ROOT/'research/r44_production/adapt.py')
        assert a['feature_source_sha256']==sha(ROOT/'research/r44_production/fusion.py')
    return f,seal


def cases(f):
    return {v:{**f['contexts'][r['base_version']],**r} for v,r in f['versions'].items()}
