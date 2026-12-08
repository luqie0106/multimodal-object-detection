"""Packaging-only closeout: prune unused solver files, include upstream license, retain replay proof."""
import copy
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile,ZIP_DEFLATED

from r38_round8_production_contracts import ROOT,OPS,FREEZE,read,sha,save


def main():
    assert os.name=='nt'
    source=OPS/'v24-v27';out=OPS/'delivery-final';out.mkdir(exist_ok=False)
    original=read(source/'complete.json');assert original['exit_code']==0
    complete=copy.deepcopy(original);versions={}
    arc=ROOT/'runs/ops/r15-research/deimv2/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035.zip'
    assert sha(arc)=='cb9ad7c72b25ab22388c30631ded5a2ffaf54e897bdd421777d3a482923e5a9e'
    with ZipFile(arc) as z:
        license_name=next(n for n in z.namelist() if n.endswith('/LICENSE.md'));license_data=z.read(license_name)
    for v,old in original['versions'].items():
        assert old['compact_replay_exit_code']==0 and old['compact_replay_images']==1000
        src=source/v;dst=out/v;dst.mkdir()
        assert sha(src/'project_version.zip')==old['project_sha256']
        with ZipFile(src/'project_version.zip') as z:files={n[len(v)+1:]:z.read(n) for n in z.namelist()}
        index=json.loads(files.pop('SHA256.json'))
        for n,b in files.items():assert hashlib.sha256(b).hexdigest()==index[n]['sha256'] and len(b)==index[n]['bytes']
        removed=[]
        for n in list(files):
            if n.startswith('vendor/deimv2/engine/solver/'):
                removed.append(n);del files[n]
        assert len(removed)==6
        needed=set(json.loads(files['replay.json'])['additions'])
        model_records=json.loads(files['model_records.json'])
        files['model_records.json']=json.dumps({p:model_records[p] for p in needed},indent=2).encode()
        if 'C3' not in needed:
            removed.append('configs/C3.json');del files['configs/C3.json']
        if not needed & {'Best','Final'}:
            for n in ('configs/Round8.json','deimv2_rgbir_model.py','dfine_rgbir.py'):
                removed.append(n);del files[n]
        files['vendor/deimv2/LICENSE.md']=license_data
        # YAMLConfig validates the filename suffix although JSON is valid YAML.
        for n in ('configs/C3.json','configs/Round8.json'):
            if n in files:files[n.replace('.json','.yml')]=files.pop(n)
        files['native_export.py']=(ROOT/'r38_round8_compact_export.py').read_bytes()
        files['README.md']+=b'\nPackaging closeout: unused training solver sources are omitted; upstream LICENSE.md is included. Only this version\'s new-parent configs/model records are retained. Original predictions and executed replay.py/runtime.py are unchanged.\n'
        assert len(files)+1<800
        assert not any(n.endswith(('.zip','.gz','.pth','.pt','.joblib')) for n in files)
        old_manifest=read(src/'submission_manifest.json')
        shutil.copyfile(src/'results.zip',dst/'results.zip');assert sha(dst/'results.zip')==old['results_sha256']
        shutil.copyfile(src/'submission_manifest.json',dst/'submission_manifest.json')
        files['SHA256.json']=json.dumps({n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in files.items()},indent=2).encode()
        with ZipFile(dst/'project_version.zip','w',ZIP_DEFLATED) as z:
            for n,b in files.items():z.writestr(v+'/'+n,b)
        # Isolated CPU import of actual native dependency closure, without allocating a model or doing inference.
        extracted=out/'checks'/v;extracted.mkdir(parents=True)
        with ZipFile(dst/'project_version.zip') as z:z.extractall(extracted)
        check=extracted/v
        script="import sys;from pathlib import Path;sys.path.insert(0,str(Path('vendor/deimv2').resolve()));import r12_deim_transforms;r12_deim_transforms.install();"
        if needed & {'Best','Final'}:script+='import deimv2_rgbir_model;'
        script+="from engine.core import YAMLConfig;from engine.data.transforms import Compose;import json;"
        script+="[YAMLConfig(str(p)) for p in Path('configs').glob('*.yml')];print('Native module/config imports passed; model_forwards=0')"
        env=dict(os.environ);env.pop('PYTHONPATH',None);env['CUDA_VISIBLE_DEVICES']='-1';env['PYTHONDONTWRITEBYTECODE']='1'
        with (extracted/'stdout.log').open('wb') as so,(extracted/'stderr.log').open('wb') as se:
            run=subprocess.run([str(ROOT/'.r11-envs/deim/Scripts/python.exe'),'-B','-c',script],cwd=check,env=env,stdout=so,stderr=se)
        assert run.returncode==0,('Packaged native imports',v)
        assert sum(p.is_file() for p in check.rglob('*'))==len(files)<800
        # Replay functions, W binding, candidate hashes and weights retain original proven bytes.
        with ZipFile(src/'project_version.zip') as z:
            for n in ('runtime.py','replay.py','replay.json','mmd_r38_round8_production.json','submission_manifest.json'):
                assert files[n]==z.read(v+'/'+n)
        done={**old,'project_sha256':sha(dst/'project_version.zip'),'project_bytes':(dst/'project_version.zip').stat().st_size,
            'project_files':len(files),'recursive_extracted_files':len(files),'packaging_only':True,
            'original_project_sha256':old['project_sha256'],'removed_files':removed,'upstream_license_sha256':hashlib.sha256(license_data).hexdigest(),
            'native_import_check_exit':run.returncode,'model_forwards_during_packaging':0,
            'packaged_utc':datetime.now(timezone.utc).isoformat()}
        save(dst/'final_validation.json',done);versions[v]=done
        print(v, 'final compact files',len(files),'results unchanged',flush=True)
    complete['versions']=versions
    complete['packaging_closeout']=dict(source_complete_sha256=sha(source/'complete.json'),code_sha256=sha(__file__),
        original_assets_retained=True,new_detector_forwards=0,new_fusions=0,exit_code=0)
    save(out/'complete.json',complete)


if __name__=='__main__':main()
