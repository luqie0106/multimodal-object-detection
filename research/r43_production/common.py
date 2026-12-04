"""Immutable C4 production bindings and cached native export validation."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from r38_round8_production_contracts import read, save, sha, checked, official

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT/'runs/ops/r43-production'
RECIPE = ROOT/'research/r43_production/recipes.json'
INCOMING = ROOT/'runs/incoming/r43-c4'


def frozen():
    f=read(RECIPE)
    seal=read(OPS/'freeze.json')
    checked(RECIPE,seal['recipe_sha256'])
    assert f['state']=='frozen-before-Test1000-inference'
    for name,h in seal['sources'].items(): checked(ROOT/name,h)
    return f,seal


def validate_export():
    f,seal=frozen();out=OPS/'cache/C4-Test1000';r=read(out/'report.json')
    identity,ids,stems=official()
    assert r['status']=='complete' and r['split']=='Test1000' and r['images']==1000
    assert r['recipe_sha256']==seal['recipe_sha256'] and r['checkpoint_sha256']==f['checkpoint']['sha256']
    assert r['contract']==f['native_contract'] and r['image_stems']==stems
    assert r['loaded_ema_sha256']==f['checkpoint']['loaded_ema_sha256']
    checked(out/'candidates.json.gz',r['candidate_sha256']);checked(out/'index.json',r['index_sha256'])
    rows=read(out/'candidates.json.gz');idx=read(out/'index.json')
    from r32_route2_export import fp,rows_ok
    assert list(rows)==stems and list(idx)==stems
    for n,s in zip(ids,stems):
        rows_ok(rows[s]);assert idx[s]['rows_sha256']==fp(rows[s]) and idx[s]['input_sha256']==identity['files'][n]['sha256']
    assert sum(map(len,rows.values()))==r['rows']
    return r,rows
