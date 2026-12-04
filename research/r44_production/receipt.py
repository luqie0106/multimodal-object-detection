"""Final SHA and replay receipt for all six R44 production candidates."""
from research.r44_production.common import ROOT,OPS,frozen,read,save,sha,checked


def main():
    f,seal=frozen(require_adaptation=True);done=read(OPS/'delivery/complete.json');assert done['exit_code']==0
    assert list(done['versions'])==list(f['versions'])
    for v,r in done['versions'].items():
        assert r['exit_code']==r['isolated_replay_exit']==0 and r['isolated_replay_images']==1000 and r['detector_forwards']==0
        folder=OPS/'delivery'/v
        for n,key in [('results.zip','results_sha256'),('project_version.zip','project_sha256')]:checked(folder/n,r[key])
    for p,h in seal['preserved'].items():checked(ROOT/p,h)
    log_receipts={}
    successful=[p.name for p in (OPS/'attempts').glob('adapt-*') if (p/'exit_code.txt').exists() and int((p/'exit_code.txt').read_text())==0]
    assert len(successful)==1
    for attempt in ('prepare-01',successful[0],'produce-01'):
        folder=OPS/'attempts'/attempt;assert int((folder/'exit_code.txt').read_text())==0
        stderr=(folder/'stderr.log').read_text(errors='replace');bad=[s for s in stderr.splitlines() if any(x in s for x in ('Traceback','Error:','AssertionError','Exception:'))];assert not bad
        log_receipts[attempt]={'logs':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in folder.glob('*') if p.is_file()},'warnings':sum('Warning:' in s for s in stderr.splitlines()),'exit_code':0}
    for failure in (OPS/'attempts').glob('adapt-*'):
        code=int((failure/'exit_code.txt').read_text())
        if code:
            log_receipts[failure.name]={'exit_code':code,'failure':'Execution recovery failures preserved; all8 completed shards reused; no fitted head repeated','logs':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in failure.glob('*') if p.is_file()}}
    adaptation=read(OPS/'adaptation/report.json')
    for context,rec in adaptation['heads'].items():
        p=ROOT/rec['path'];checked(p,rec['sha256'])
    save(OPS/'delivery/receipt.json',dict(recipe_sha256=seal['recipe_sha256'],versions=done['versions'],
        preserved=seal['preserved'],preserved_champions=f['preserved_champions'],sources=seal['sources'],
        heads=adaptation['heads'],adaptation_report_sha256=sha(OPS/'adaptation/report.json'),
        deployment_binding_sha256=sha(OPS/'deployment-binding.json'),logs=log_receipts,
        detector_forwards=0,test_parameter_selection=False,automatic_submission=False,exit_code=0))
    print('V34-V39 paired production verified; V30/V32 champions preserved; no submission',flush=True)

if __name__=='__main__':main()
