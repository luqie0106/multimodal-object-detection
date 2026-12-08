"""Freeze all new recipes/source and preserve the current production champions."""
import os
import time
from research.r44_production.common import ROOT,OPS,RECIPE,read,save,sha,checked,official,cases


def main():
    assert os.name=='nt';OPS.mkdir(parents=True,exist_ok=True)
    assert not (OPS/'freeze.json').exists()
    from research.r44_production.contracts import checks
    save(OPS/'contract-checks.json',checks())
    f=read(RECIPE);assert f['state']=='frozen-before-Test1000-fusion'
    old=read(ROOT/'research/r43_production/recipes.json');oldseal=read(ROOT/'runs/ops/r43-production/freeze.json')
    checked(ROOT/'research/r43_production/recipes.json',oldseal['recipe_sha256'])
    mac=read(ROOT/'runs/ops/r43-production/mac-delivery-receipt.json');assert mac['exit_code']==0
    receipt=read(ROOT/'runs/research/mmd-r44/receipt-01/evidence/receipt.json');assert receipt['exit_code']==0
    preserved={}
    for v in ('V28','V29','V30','V31','V32','V33'):
        p=ROOT/'runs/ops/r43-production/delivery'/v;d=read(p/'final_validation.json')
        for n,key in [('results.zip','results_sha256'),('project_version.zip','project_sha256')]:checked(p/n,d[key]);preserved[str(p.relative_to(ROOT)/n)]=d[key]
    for c,r in f['contexts'].items():
        for k in ('replace_x','additions','c4_nms','streams','total_weight'):assert r[k]==old['versions'][c][k],(c,k)
        assert r['best_weight']==r['additions']['Best'] and r['proxy_total_weight']==r['total_weight']-4
    rows=cases(f);assert len(rows)==6
    identity,ids,stems=official()
    sources={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'research/r44_production').glob('*')) if p.is_file()}
    for n in ('research/r44/run.py','research/r44/protocol.json','research/r44/expanded.py','research/round8/box_inputs.json',
              'r38_round8_compact.py','r38_r39_credit.py','postproc_eval.py','r9_cpu/d2_rt_duplicates_lib.py','r9_cpu/util.py',
              'r32_production.py','r29_astra_production.py','r32_cross_fusion.py','make_results_zip.py','e05_competition_eval.py'):
        sources[n]=sha(ROOT/n)
    save(OPS/'freeze.json',dict(recipe_sha256=sha(RECIPE),sources=sources,old_r43_seal=oldseal,
        preserved=preserved,resolved_versions={v:oldseal['resolved_versions'][r['base_version']] for v,r in rows.items()},
        research_receipt_sha256=sha(ROOT/'runs/research/mmd-r44/receipt-01/evidence/receipt.json'),
        identity_sha256=sha(ROOT/'runs/data/mmd-test1000-identity/identity.json'),test_prediction_reads=0,
        model_forwards=0,created_unix=time.time(),exit_code=0))
    print('V34-V39 recipes and sources frozen; V30/V32 and V28-V33 packages preserved; detector_forwards=0',flush=True)

if __name__=='__main__':main()
