"""Final CPU delivery audit and inclusion of the launcher's test dependencies."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

import r14_v09_submission as v09
from r4b_submission import verify_package
from make_results_zip import check_archive


def main():
    job=Path(sys.argv[1]);a=v09.arguments(job);result=a.result_dir
    record=v09.verify(a);v09.check_project(a,record)
    package=result/'project_version.zip';prefix,_=verify_package(package)
    with ZipFile(package) as z:
        files={n[len(prefix)+1:]:z.read(n) for n in z.namelist() if not n.endswith('/SHA256.json')}
    # The launcher runs the meaningful H600 parity test before production. Include
    # that test and its local source dependencies; external H600 caches stay external.
    queue=['tests/test_r14_v09.py','r14_v09_delivery_audit.py'];added=[]
    while queue:
        name=queue.pop()
        if name in files:continue
        raw=Path(name).read_bytes();files[name]=raw;added.append(name)
        for node in ast.walk(ast.parse(raw,filename=name)):
            modules=([node.module] if isinstance(node,ast.ImportFrom) and node.level==0
                     else [x.name for x in node.names] if isinstance(node,ast.Import) else [])
            for mod in filter(None,modules):
                source=mod.replace('.','/')+'.py'
                if Path(source).is_file() and source not in files:queue.append(source)
    files['SHA256.json']=json.dumps({n:{'bytes':len(b),'sha256':sha256(b).hexdigest()} for n,b in files.items()},indent=2).encode()
    prior_hash=v09.digest(package)
    if added:
        stage=result/'project_version.complete.partial'
        with ZipFile(stage,'x',ZIP_DEFLATED) as z:
            for n,b in files.items():z.writestr(prefix+'/'+n,b)
        verify_package(stage)
        package.rename(result/'project_version.initial.zip');stage.rename(package)
        (result/'final_validation.initial.json').write_bytes((result/'final_validation.json').read_bytes())
    v09.check_project(a,record);v09.final(a)
    ids=v09.read(result/'test_ids.json');stems=[Path(x).stem for x in ids]
    parsed=check_archive(result/'results.zip',stems)
    identity=v09.read(a.rf_cache/'identity.json');rf=v09.read(a.rf_cache/'report.json')
    paths,_=v09.inputs('test',a.dataset)
    for p in paths:
        if v09.digest(p)!=identity['input_sha256'][p.stem]:raise ValueError('RF Test input changed')
    if len(rf['records'])!=1000 or {r['stem'] for r in rf['records']}!=set(stems):raise ValueError('RF artifact coverage differs')
    for item in rf['records']:
        if v09.digest(a.rf_cache/'images'/f"{item['stem']}.pt")!=item['artifact_sha256']:raise ValueError('RF saved artifact changed')
    native=v09.read(a.rf_cache/'native_contract_audit.json')
    if v09.digest(a.rf_cache/'native_contract_audit.json')!=rf['native_contract_audit_sha256']:raise ValueError('Native audit changed')
    stages={p.parent.name:int(p.read_text(encoding='utf-8-sig').strip()) for p in (job/'attempt-001').glob('*/exit_code.txt')}
    if any(stages.get(n)!=0 for n in ['tests','preflight','collect','validate','pack','verify','audit','project','final']):raise ValueError('Required production stage failed')
    v09.dump(result/'delivery_audit.json',{'passed':True,'exit_code':0,'images':len(parsed),'boxes':sum(map(len,parsed.values())),
        'all_raw_rf_artifact_hashes_verified':1000,'all_test_input_hashes_verified':1000,
        'native_six_image_exact':native['passed'],'required_stage_exit_codes':stages,
        'results_sha256':v09.digest(result/'results.zip'),'project_sha256':v09.digest(package),
        'prior_project_sha256':prior_hash,'package_dependency_additions':added,'manual_submission_only':True})
    records={p.relative_to(job).as_posix():{'sha256':v09.digest(p),'bytes':p.stat().st_size}
             for p in sorted(job.rglob('*')) if p.is_file() and 'delivery-audit/' not in p.as_posix()}
    v09.dump(job/'delivery-files.json',records)
    bundle=job.parent/(job.name+'-delivery.zip')
    with ZipFile(bundle,'x',ZIP_STORED) as z:
        for p in sorted(job.rglob('*')):
            if p.is_file() and 'delivery-audit/' not in p.as_posix():z.write(p,p.relative_to(job))
    v09.dump(job/'delivery-bundle.json',{'path':str(bundle),'sha256':v09.digest(bundle),'bytes':bundle.stat().st_size})
    print('V09 delivery audit passed; 1000 inputs and RF artifacts verified; package complete',flush=True)


if __name__=='__main__':main()
