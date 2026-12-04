"""Seal recipes and executed source bytes before GPU access; reuse old production assets."""
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import time
from zipfile import ZipFile
from research.r43_production.common import ROOT,OPS,RECIPE,INCOMING,read,save,sha,checked,official


def main():
    assert os.name=='nt'
    OPS.mkdir(parents=True,exist_ok=True)
    f=read(RECIPE)
    assert not (OPS/'freeze.json').exists()
    checked(ROOT/f['checkpoint']['path'],f['checkpoint']['sha256'])
    for n in ('admission.json','checkpoint-audit.json','source-audit.json'):
        assert read(INCOMING/n)['exit_code']==0
    old=read(checked(ROOT/'mmd_r38_round8_production.json',f['legacy_freeze_sha256']))
    src=read(checked(ROOT/old['production_sources']['path'],old['production_sources']['sha256']))
    from r38_round8_production_contracts import validate_candidate
    parents={}
    for name in ('C3','Best','Final'):
        r,_=validate_candidate(name,ROOT/old['test_assets'][name]['path'])
        parents[name]=dict(path=old['test_assets'][name]['path'],checkpoint_sha256=r['checkpoint_sha256'],
            candidate_sha256=r['candidate_sha256'],report_sha256=sha(ROOT/old['test_assets'][name]['path']/'report.json'))
    checked(ROOT/src['postprocessing']['head']['path'],src['postprocessing']['head']['sha256'])
    for version in ('V24','V25','V26','V27'):
        p=ROOT/'runs/ops/r38-round8-production/delivery-final'/version
        done=read(p/'final_validation.json')
        for name,key in (('results.zip','results_sha256'),('project_version.zip','project_sha256')):checked(p/name,done[key])
    identity,ids,stems=official()
    arc=OPS/'DEIM-09d35d53d39ee3145a1e61e3a989b28b9468d1dd.zip'
    if not arc.exists():
        batch=OPS/'source-sftp.txt'
        batch.write_text(f'get -a "/root/autodl-tmp/r39-assets/{arc.name}" "{arc.as_posix()}.part"\n')
        subprocess.run(['sftp','-o','BatchMode=yes','-o','ConnectTimeout=20','-i',str(Path.home()/'.ssh/autodl_route2'),
                        '-P','23509','-b',str(batch),'root@region-41.seetacloud.com'],check=True)
        checked(str(arc)+'.part',f['source_archive_sha256']).replace(arc)
    checked(arc,f['source_archive_sha256'])
    source=OPS/'source/DEIM';source.mkdir(parents=True,exist_ok=True)
    archive_files={}
    with ZipFile(arc) as z:
        for n in z.namelist():
            parts=PurePosixPath(n).parts
            if len(parts)<2 or n.endswith('/'):continue
            rel=PurePosixPath(*parts[1:]);assert '..' not in rel.parts
            if rel.parts[0] not in ('engine','configs') and str(rel)!='LICENSE':continue
            p=source/str(rel);p.parent.mkdir(parents=True,exist_ok=True);b=z.read(n)
            if p.exists():assert p.read_bytes()==b
            else:p.write_bytes(b)
            archive_files[str(rel)]=sha(p)
    cfg=INCOMING/'train/effective_config.yml'
    d=read(cfg);assert d['HGNetv2']['name']=='B5' and d['HGNetv2']['pretrained'] is False
    assert d['eval_spatial_size']==[1024,1024] and d['num_classes']==12
    assert archive_files['engine/deim/dfine_decoder.py']==sha(INCOMING/'source/upstream_dfine_decoder.py')
    sources={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'research/r43_production').glob('*')) if p.is_file()}
    for n in ('r38_round8_compact.py','r38_round8_production_contracts.py','r38_r39_credit.py','postproc_eval.py',
              'r9_cpu/d2_rt_duplicates_lib.py','r9_cpu/util.py','r32_production.py','r29_astra_production.py',
              'r12_deim_transforms.py','r32_cross_fusion.py','make_results_zip.py','e05_competition_eval.py'):
        sources[n]=sha(ROOT/n)
    resolved={}
    for v,case in f['versions'].items():
        rows=[dict(r) for r in src['ordered_baseline']]
        if case['replace_x']:rows[18]=dict(id='C4',checkpoint='C4',weight=4)
        rows += [dict(id=n,checkpoint=n,weight=w) for n,w in case['additions'].items()]
        assert len(rows)==case['streams'] and abs(sum(r['weight'] for r in rows)-case['total_weight'])<1e-10
        resolved[v]=rows
    save(OPS/'freeze.json',dict(recipe_sha256=sha(RECIPE),sources=sources,parents=parents,
        config_sha256=sha(cfg),source_archive_sha256=sha(arc),source_files=archive_files,
        resolved_versions=resolved,test_images_read=0,model_forwards=0,created_unix=time.time(),exit_code=0))
    print('Six production recipes/source identities frozen; old native caches verified; model forwards=0',flush=True)


if __name__=='__main__':main()
