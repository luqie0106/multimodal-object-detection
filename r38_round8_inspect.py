"""Byte/contract-only preproduction receipt; no detector or fusion calls."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
from r38_round8_production_contracts import ROOT,OPS,FREEZE,load,checked,read,sha,save,validate_candidate


def main(authorized):
    assert authorized and os.name=='nt'
    f,s=load();records={}
    for p in ('Best','Final'):
        path=OPS/'incoming'/('best.pth' if p=='Best' else 'epoch100.pth')
        checked(path,s['checkpoints'][p]['sha256'])
        records[p]=dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))
    for n,h in {'effective_config.yml':'c5d86d5b1180c5e402c3174f955860bd9a10f32a27aaf9b8fee40810cb6023fa',
                'block.py':'d8b1419414ead3f652dd35763005befb121e9cc374925876e81ded34d9f3f0fe'}.items():
        checked(OPS/'incoming'/n,h)
    reports={}
    for p in ('C3','Best','Final'):
        path=ROOT/f['test_assets'][p]['path']
        if path.exists():
            reports[p],_=validate_candidate(p,path)
    package=None
    if len(reports)==3:
        from r38_round8_produce import package_files
        package=dict(files=len(package_files(reports)),complete=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    save(OPS/'receipts'/('admission-'+stamp+'.json'),dict(freeze_sha256=FREEZE,weights=records,
        candidates={p:dict(candidate_sha256=r['candidate_sha256'],report_sha256=sha(ROOT/f['test_assets'][p]['path']/'report.json'),rows=r['rows']) for p,r in reports.items()},
        package=package,exit_code=0,detector_forwards=0,utc=datetime.now(timezone.utc).isoformat()))
    print('Identity and contract verification passed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--authorize-production',action='store_true');a=p.parse_args();main(a.authorize_production)
