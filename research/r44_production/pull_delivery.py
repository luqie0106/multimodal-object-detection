"""Mac receive/verify the requested six small paired delivery archives."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
from zipfile import ZipFile

REMOTE='C:/Users/96451/projects/mmd/runs/ops/r44-production/delivery'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pull(relative,out):
    dst=out/relative;dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():return
    part=dst.with_name(dst.name+'.part')
    subprocess.run(['scp','-q','-o','BatchMode=yes','-o','ConnectTimeout=15','tianxuan:'+REMOTE+'/'+relative,str(part)],check=True,timeout=120)
    part.replace(dst)


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    pull('complete.json',out);pull('receipt.json',out)
    complete=json.loads((out/'complete.json').read_text());receipt=json.loads((out/'receipt.json').read_text())
    assert complete['exit_code']==receipt['exit_code']==0
    assert complete['recipe_sha256']==receipt['recipe_sha256']
    names=[f'{v}/{n}' for v in complete['versions'] for n in ('results.zip','project_version.zip','submission_manifest.json','final_validation.json')]
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(lambda n:pull(n,out),names))
    records={};reference_ids=None
    for v,d in complete['versions'].items():
        folder=out/v
        assert sha(folder/'results.zip')==d['results_sha256'] and sha(folder/'project_version.zip')==d['project_sha256']
        with ZipFile(folder/'project_version.zip') as z:
            assert z.testzip() is None
            names=z.namelist();assert len(names)==len(set(names))==d['project_files']
            assert all(n.startswith(v+'/') and '..' not in Path(n).parts for n in names)
            idx=json.loads(z.read(v+'/SHA256.json'))
            assert set(names)=={v+'/'+n for n in idx}|{v+'/SHA256.json'}
            for n,rec in idx.items():
                raw=z.read(v+'/'+n);assert len(raw)==rec['bytes'] and hashlib.sha256(raw).hexdigest()==rec['sha256']
            manifest=json.loads(z.read(v+'/submission_manifest.json'));replay=json.loads(z.read(v+'/replay.json'))
            assert manifest['version']==replay['version']==v and manifest['archive_sha256']==d['results_sha256']
            assert manifest['recipe_sha256']==complete['recipe_sha256']
            assert not any(n.endswith(('.zip','.gz','.pth','.pt')) for n in names)
            model_names=[n for n in names if n.endswith('.joblib')]
            assert len(model_names)==(1 if manifest['case']['method']=='ExpandedContext' else 0)
            assert manifest['head_features']==(35 if model_names else 32)
        count=0
        with ZipFile(folder/'results.zip') as z:
            assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==1000
            ids=set(z.namelist());assert all('/' not in n and n.endswith('.txt') for n in ids)
            if reference_ids is None:reference_ids=ids
            else:assert ids==reference_ids
            for n in ids:
                lines=z.read(n).decode().splitlines();assert len(lines)<=100
                count+=len(lines)
                for line in lines:
                    row=line.split();assert len(row)==6 and row[0]==str(int(row[0])) and 0<=int(row[0])<12
                    x,y,w,h,s=map(float,row[1:]);assert all(math.isfinite(a) and 0<=a<=1 for a in (x,y,w,h,s)) and w>0 and h>0
                    assert max(-(x-w/2),-(y-h/2),x+w/2-1,y+h/2-1)<=2*2**-23+.75e-8
        assert count==d['boxes']
        records[v]=dict(results_sha256=d['results_sha256'],project_sha256=d['project_sha256'],images=1000,boxes=count,
            results_bytes=(folder/'results.zip').stat().st_size,project_bytes=(folder/'project_version.zip').stat().st_size,
            project_files=d['project_files'],path=str(folder.resolve()))
    result=dict(exit_code=0,recipe_sha256=complete['recipe_sha256'],versions=records,
        checked_unix=time.time(),recommended_order=complete['recommended_order'],automatic_submission=False)
    (out/'mac-delivery-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('runs/delivery/r44-v34-v39'));main(p.parse_args().output)
