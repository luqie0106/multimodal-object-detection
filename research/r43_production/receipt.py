"""Final production integrity and preservation receipt."""
from research.r43_production.common import ROOT,OPS,frozen,read,save,sha,checked,validate_export


def main():
    f,seal=frozen();r,_=validate_export();done=read(OPS/'delivery/complete.json');assert done['exit_code']==0
    assert list(done['versions'])==list(f['versions'])
    for v,d in done['versions'].items():
        assert d['exit_code']==0 and d['isolated_replay_images']==1000 and d['isolated_replay_exit']==d['native_import_exit']==0
        checked(OPS/'delivery'/v/'results.zip',d['results_sha256']);checked(OPS/'delivery'/v/'project_version.zip',d['project_sha256'])
    preserve={}
    for v in ('V24','V25','V26','V27'):
        p=ROOT/'runs/ops/r38-round8-production/delivery-final'/v;d=read(p/'final_validation.json')
        for n,key in (('results.zip','results_sha256'),('project_version.zip','project_sha256')):
            checked(p/n,d[key]);preserve[str(p/n)]=d[key]
    save(OPS/'delivery/receipt.json',dict(versions=done['versions'],recipe_sha256=seal['recipe_sha256'],preserved=preserve,
        gpu_admission=read(OPS/'gpu-admission.json'),c4_export=r,full_sources=seal,
        c4_test_passes=1,production_recipes_fixed_before_inference=True,automatic_submission=False,exit_code=0))
    print('C4 production delivery verified; all historical packages preserved',flush=True)


if __name__=='__main__':main()
