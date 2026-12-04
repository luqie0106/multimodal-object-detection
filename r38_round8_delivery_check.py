"""Lightweight Mac receipt verification of the eight delivered archives (stdlib only)."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

from r38_round8_production_contracts import FREEZE,sha,read,save


def verify(folder):
    folder=Path(folder);complete=read(folder/'complete.json')
    assert complete['exit_code']==0 and complete['freeze_sha256']==FREEZE
    frozen=read(Path(__file__).with_name('mmd_r38_round8_production.json'))
    assert sha(Path(__file__).with_name('mmd_r38_round8_production.json'))==FREEZE
    results={};last_end=None
    for v in ('V24','V25','V26','V27'):
        p=folder/v;d=read(p/'final_validation.json');m=read(p/'submission_manifest.json')
        assert d==complete['versions'][v] and d['exit_code']==0 and d['freeze_sha256']==FREEZE
        assert m['version']==v and m['recipe']==frozen['versions'][v] and m['freeze_sha256']==FREEZE
        for parent,native in complete['native_reports'].items():
            assert m['new_candidates'][parent]['candidate_sha256']==native['candidate_sha256']
            assert m['new_candidates'][parent]['checkpoint_sha256']==native['checkpoint_sha256']
        if last_end:assert d['started_utc']>=last_end, 'Versions were not produced sequentially'
        last_end=d['completed_utc']
        for name,key in [('results.zip','results'),('project_version.zip','project')]:
            assert (p/name).stat().st_size==d[key+'_bytes'] and sha(p/name)==d[key+'_sha256']
        with ZipFile(p/'project_version.zip') as z:
            assert z.testzip() is None
            assert all(n.startswith(v+'/') for n in z.namelist())
            index=json.loads(z.read(v+'/SHA256.json'))
            assert set(z.namelist())=={v+'/'+n for n in [*index,'SHA256.json']}
            for n,r in index.items():
                raw=z.read(v+'/'+n)
                assert len(raw)==r['bytes'] and hashlib.sha256(raw).hexdigest()==r['sha256'],n
            assert json.loads(z.read(v+'/submission_manifest.json'))==m
            assert len(z.namelist())==d['recursive_extracted_files']<800
            assert not any(n.endswith(('.zip','.gz','.pth','.pt','.joblib')) for n in z.namelist())
            models=json.loads(z.read(v+'/model_records.json'))
            assert set(models)==set(frozen['versions'][v]['additions']) if d.get('packaging_only') else set(models)==set(complete['native_reports'])
            for parent,model in models.items():assert model['checkpoint_sha256']==complete['native_reports'][parent]['checkpoint_sha256']
            assert hashlib.sha256(z.read(v+'/mmd_r38_round8_production.json')).hexdigest()==FREEZE
            stems=complete['native_reports']['C3']['image_stems']
            assert len(stems)==len(set(stems))==1000
        count=0
        with ZipFile(p/'results.zip') as z:
            assert z.testzip() is None and len(z.namelist())==1000
            assert set(z.namelist())=={s+'.txt' for s in stems}
            for n in z.namelist():
                lines=z.read(n).decode().splitlines();assert len(lines)<=100
                prev=1.
                for line in lines:
                    parts=line.split();assert len(parts)==6
                    c=int(parts[0]);values=list(map(float,parts[1:]));assert str(c)==parts[0] and 0<=c<12
                    assert all(math.isfinite(x) and 0<=x<=1 for x in values)
                    x,y,w,h,score=values;assert w>0 and h>0 and score<=prev
                    assert max(w/2-x,h/2-y,x+w/2-1,y+h/2-1)<=2*2**-23+.75e-8
                    prev=score;count+=1
        assert count==d['boxes'] and count<=100000
        results[v]=dict(results_sha256=d['results_sha256'],project_sha256=d['project_sha256'],
            project_files=d['project_files'],images=1000,boxes=count,passed=True)
    receipt=dict(schema='mmd-r38-round8-mac-delivery-v1',versions=results,freeze_sha256=FREEZE,
        complete_sha256=sha(folder/'complete.json'),utc=datetime.now(timezone.utc).isoformat(),
        sequential_completion_verified=True,automatic_submission=False,exit_code=0)
    save(folder/'mac_receipt.json',receipt)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',required=True,type=Path);a=p.parse_args();verify(a.folder)
