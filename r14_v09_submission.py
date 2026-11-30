"""Frozen V09 production. Reuse all V08 raw banks; only RF collect uses CUDA."""
import argparse
from copy import copy
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

import r13_v08_submission as v08
from e05_competition_eval import Box, CLASSES, valid_box
from make_results_zip import write_archive, check_archive
from postproc_eval import fuse, submit
from r4b_collect_candidates import digest, inputs
from r4b_submission import verify_package
from r7_f2_code_package import check_local_dependencies
from r9_cpu.d2_rt_duplicates_lib import nms

ROOT=Path(__file__).resolve().parent
VERSION='mmd-r14-v09-f3y3p5-rt2-deim2-rffinal4'
POLICY={'f3_scale':3.5/11,'yolo_budget':3.5,'rt_weight':2,'deim_weight':2,'rf_weight':4,
        'rt_nms_iou':.7,'deim_nms_iou':.7,'rf_nms_iou':.7,'wbf_iou':.75,'total_weight':11.5,
        'conf_type':'avg','allows_overflow':False,'top':100,'confidence':.001}
RF_SHA='ba464af687a5f6738c31817462f98e9d407ac4db3390b416a22be0232d313896'
RF_STATE='c304d84af866f949c78089fbfb315b4f538b315b10db51c1c7d8df49b8850ab5'
RF_RUN='mmd-r12-rf-M-1024-b2-a8-20261127-221714-train'
V08_DIR=Path('runs/val/mmd-r13-v08-jobs/job-20261128-202110/V08')
REFERENCE=Path('runs/val/mmd-r12-rf-native/job-20261128-210723/result/report.json')
EXTRA=('r14_v09_submission.py','r14_v09_rf_native.py','run_mmd_r14_v09_windows.ps1','mmd_r14_v09.json',
       'r12_rfdetr.py','r12_rf_runtime.py','r12_rf_export_recovery.py','mmd_r12_rfdetr.json','mmd_r12_rf_source.json')


def read(path):return json.loads(Path(path).read_bytes())


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def recipe():
    r=read(ROOT/'mmd_r14_v09.json')
    if (r['protocol']!='mmd-r14-v09-frozen-v1' or r['version']!=VERSION or r['policy']!=POLICY
            or r['selected_candidate']!='B' or r['rf']['checkpoint_sha256']!=RF_SHA
            or r['rf']['loaded_state_sha256']!=RF_STATE):raise ValueError('Frozen V09 recipe differs')
    return r


def stop(a):
    if a.stop_file.exists():raise SystemExit(75)


def arguments(job, test_identity=None, source_job=None):
    r10=Path('runs/val/mmd-r10-rtdetr-full-jobs/job-20261127-082551')
    return SimpleNamespace(job=job,result_dir=job/'V09',rf_cache=(source_job or job)/'rf-test-native',stop_file=job/'stop.requested',
        v08_result=V08_DIR,v06_result=r10/'F3-RTfull',
        test_zip=None if test_identity is not None else Path('datasets/Test1000.zip'),test_identity=test_identity,
        training_exit=Path((r10/'training_exit_path.txt').read_text(encoding='utf-8-sig').strip()),
        rt_run='mmd-r10-rtdetr-full-20261127-082551-train',rt_kind='full',rt_cache=r10/'test-candidates',
        deim_cache=V08_DIR.parent/'deim-test-candidates',deim_run=v08.DEIM_RUN,profile='L-1024-b2',
        config=Path('mmd_r7_rtdetr_b2_1024_amp.json'),rt_initial_weights=Path('weights/pretrained/rtdetr-l.pt'),
        train_dataset=Path('datasets/Train2000'),dataset=Path('datasets/Test1000'),
        f3_result=Path('runs/val/mmd-r8-f3/job-20261127-011345/F3'),
        old_cache_root=Path('runs/val/mmd-test1000-candidates-v1/candidates'),
        r1_cache_root=Path('runs/val/mmd-r7-f2/r1-20261125-223518-r1/test/candidates'),
        new_cache_root=Path('runs/val/mmd-r8-f3/e1-20261126-180534/candidates'),
        r0_checkpoint=Path('runs/rgbdt/mmd-r8-e1-R0-full-20261126-180534-train/weights/last.pt'),
        b2long_checkpoint=Path('runs/rgbdt/mmd-r8-e1-B2Long-full-20261126-180534-train/weights/last.pt'),
        r1_checkpoint=Path('runs/rgbdt/mmd-r7-r1-full-20261125-223518-r1-train/weights/last.pt'),
        recipe=Path('mmd_r9b_enhanced.json'))


def historical_v08(a):
    pinned=recipe()['reuse_v08'];r=a.v08_result
    for n,key in [('results.zip','results_sha256'),('project_version.zip','project_sha256'),('submission_manifest.json','manifest_sha256')]:
        if digest(r/n)!=pinned[key]:raise ValueError('Frozen V08 changed: '+n)
    prefix,_=verify_package(r/'project_version.zip')
    m=read(r/'submission_manifest.json')
    with ZipFile(r/'project_version.zip') as z:
        for n in ['submission_manifest.json','test_ids.json','independent_audit.json']:
            if z.read(prefix+'/'+n)!=(r/n).read_bytes():raise ValueError('V08 packaged provenance mismatch: '+n)
        for n,h in m['code_sha256'].items():
            if sha256(z.read(prefix+'/'+n)).hexdigest()!=h:raise ValueError('V08 historical code mismatch: '+n)
    if m['policy']!=v08.POLICY:raise ValueError('V08 historical policy differs')
    return m


def rf_reference():
    r=read(REFERENCE)
    if digest(REFERENCE)!='b7678d2e28ef47ff5424a505c5d624e6fb0480acd46a3d90dd0c2759fa042a56':raise ValueError('Native reference changed')
    if r['checkpoint_sha256']!=RF_SHA or r['ema_identity']['loaded_state_sha256']!=RF_STATE:raise ValueError('Native reference identity differs')
    if digest(ROOT/'runs/rgbdt'/RF_RUN/'last.ckpt')!=RF_SHA:raise ValueError('RF Final checkpoint changed')
    return r


def source_files():
    files=v08.project_sources()
    for name in EXTRA:files[name]=(ROOT/name).read_bytes()
    # Retain the existing pinned RF runtime source for an auditable native path.
    installed=ROOT/'.r12-envs/rfdetr/Lib/site-packages/rfdetr'
    for p in sorted(installed.rglob('*.py')):
        files['vendor/'+p.relative_to(installed.parent).as_posix()]=p.read_bytes()
    for p in sorted(installed.parent.glob('rfdetr-*.dist-info/licenses/*')):
        if p.is_file():files['vendor/licenses/'+p.name]=p.read_bytes()
    files['rf_environment.json']=(ROOT/'.r12-envs/rfdetr/environment.json').read_bytes()
    check_local_dependencies(files)
    return files


def code_identity():return {n:sha256(b).hexdigest() for n,b in sorted(source_files().items())}


def sources(a,load=True):
    historical=historical_v08(a)
    v08.production(a)
    data=v08.sources(a,load=load)
    checked,banks,stems,ids,image_hash,rp,rr,dp,dr=data
    if rp!=historical['rt_candidate'] or dp!=historical['deim_candidate']:raise ValueError('Reused V08 candidate identities changed')
    return data


def rf_cache(a,stems,image_hash):
    r=read(a.rf_cache/'report.json');identity=read(a.rf_cache/'identity.json')
    expected={'protocol':'mmd-r14-v09-rf-native-test-v1','scope':'test','images':1000,'image_stems':stems,
        'image_list_sha256':image_hash,'checkpoint_sha256':RF_SHA,'loaded_state_sha256':RF_STATE,
        'classes':list(CLASSES),'raw_nms':False,'max_rows':300,'collector_sha256':digest(ROOT/'r14_v09_rf_native.py')}
    if any(r.get(k)!=v for k,v in expected.items()):raise ValueError('RF Test candidate protocol/identity differs')
    if r['identity_sha256']!=digest(a.rf_cache/'identity.json') or identity['recipe_sha256']!=digest(ROOT/'mmd_r14_v09.json'):raise ValueError('RF export identity changed')
    if digest(a.rf_cache/'candidates.json.gz')!=r['candidate_sha256']:raise ValueError('RF candidate hash differs')
    with gzip.open(a.rf_cache/'candidates.json.gz','rt') as f:raw=json.load(f)
    if set(raw)!=set(stems) or len(raw)!=1000:raise ValueError('RF Test1000 coverage differs')
    bank={}
    for s in stems:
        rows=[]
        if len(raw[s])>300:raise ValueError('RF raw300 exceeded')
        for row in raw[s]:
            if len(row)!=6 or isinstance(row[0],bool) or row[0]!=int(row[0]):raise ValueError('RF candidate row/class invalid')
            b=Box(int(row[0]),tuple(map(float,row[1:5])),float(row[5]))
            if not valid_box(b) or not all(math.isfinite(v) for v in (*b.xywh,b.confidence)):raise ValueError('RF candidate geometry/confidence invalid')
            rows.append(b)
        bank[s]=rows
    audit=read(a.rf_cache/'native_contract_audit.json')
    if not audit['passed'] or audit['checkpoint_sha256']!=RF_SHA:raise ValueError('RF native contract audit missing')
    return r,bank


def preflight(a):
    if getattr(a,'test_identity',None) is not None:
        from r14_test_identity import load, verify_payloads
        verify_payloads(load(a.test_identity,a.dataset),a.dataset)
    recipe();rf_reference();data=sources(a);code=code_identity()
    if (a.rf_cache/'report.json').exists():rf_cache(a,data[2],data[4])
    dump(a.job/'preflight.json',{'passed':True,'images':len(data[2]),'raw_yolo_banks':len(data[1]),
        'v08_reused':True,'rf_checkpoint_sha256':RF_SHA,'code_sha256':code,'recipe':recipe()})


def fused(yolo,weights,rt,deim,rf):
    return submit(fuse([*yolo,nms(rt,.7),nms(deim,.7),nms(rf,.7)],.75,[*[w*3.5/11 for w in weights],2,2,4]),0)


def provenance(a,data,rp):
    checked,_,stems,ids,image_hash,rt,_,deim,_=data
    record = {'protocol':'mmd-r14-v09-submission-v1','version':VERSION,'images':1000,'scope':'Test1000',
        'recipe':recipe(),'policy':POLICY,'recipe_sha256':digest(ROOT/'mmd_r14_v09.json'),
        'experiment_id':a.job.name,'v08_manifest_sha256':digest(a.v08_result/'submission_manifest.json'),
        'members':[{**r,'v09_weight':r['weight']*3.5/11} for r in v08.base.f3.registration()['variants']['F3']['members']],
        'rt_candidate':rt,'deim_candidate':deim,'rf_candidate':rp,'image_list_sha256':image_hash,
         'code_sha256':code_identity(),'manual_submission_only':True}
    if getattr(a,'test_identity',None) is not None:
        from r14_test_identity import load, IDENTITY_SHA256
        identity=load(a.test_identity,a.dataset)
        record.update(execution_protocol='mmd-v09-sealed-test-identity-v1',
            dataset_identity={'sha256':IDENTITY_SHA256,'source_archive':identity['source_archive'],
                              'image_list_sha256':identity['image_list_sha256']})
    return record


def pack(a):
    if a.result_dir.exists():verify(a);return
    data=sources(a);_,banks,stems,ids,image_hash,_,rr,_,dr=data
    rp,rf=rf_cache(a,stems,image_hash);specs=v08.base.f3.registration()['variants']['F3']['members'];rows={}
    for s in stems:
        stop(a);rows[s]=fused([banks[v08.base.candidate_id(r)][s] for r in specs],[r['weight'] for r in specs],rr[s],dr[s],rf[s])
    stage=a.result_dir.with_name('V09.build-'+uuid4().hex[:8]);stage.mkdir(parents=True)
    dump(stage/'test_ids.json',ids);write_archive(rows,stage/'results.zip');parsed=check_archive(stage/'results.zip',stems)
    dump(stage/'submission_manifest.json',{**provenance(a,data,rp),'boxes':sum(map(len,parsed.values())),
        'archive_sha256':digest(stage/'results.zip'),'test_ids_sha256':digest(stage/'test_ids.json')})
    stage.rename(a.result_dir);verify(a)


def verify(a):
    data=sources(a,load=False);rp,_=rf_cache(a,data[2],data[4]);r=read(a.result_dir/'submission_manifest.json')
    expected=provenance(a,data,rp)
    if getattr(a,'historical_package',False):
        from r14_test_identity import load, historical_v09_code
        if a.test_identity is None or 'execution_protocol' in r:
            raise ValueError('Historical verification requires explicit sealed identity and original V09')
        expected['code_sha256']=historical_v09_code(a.result_dir,load(a.test_identity,a.dataset))
        del expected['execution_protocol'],expected['dataset_identity']
    if any(r.get(k)!=v for k,v in expected.items()):raise ValueError('V09 frozen provenance differs')
    if (read(a.result_dir/'test_ids.json')!=data[3] or digest(a.result_dir/'test_ids.json')!=r['test_ids_sha256']
            or digest(a.result_dir/'results.zip')!=r['archive_sha256']):raise ValueError('V09 official IDs/archive changed')
    parsed=check_archive(a.result_dir/'results.zip',data[2])
    if sum(map(len,parsed.values()))!=r['boxes']:raise ValueError('V09 box count differs')
    return r


def audit(a):
    # Independent assembly: read frozen configuration, not fused()/pack().
    verify(a);data=sources(a);_,banks,stems,_,h,_,rt,_,deim=data;_,rf=rf_cache(a,stems,h)
    specs=v08.base.f3.registration()['variants']['F3']['members'];p=recipe()['policy']
    with ZipFile(a.result_dir/'results.zip') as z:
        for s in stems:
            streams=[banks[v08.base.candidate_id(r)][s] for r in specs]
            streams += [nms(rt[s],p['rt_nms_iou']),nms(deim[s],p['deim_nms_iou']),nms(rf[s],p['rf_nms_iou'])]
            weights=[r['weight']*p['f3_scale'] for r in specs]+[p['rt_weight'],p['deim_weight'],p['rf_weight']]
            rows=submit(fuse(streams,p['wbf_iou'],weights),0)
            text=''.join(f'{b.category} '+' '.join(f'{x:.8f}' for x in (*b.xywh,b.confidence))+'\n' for b in rows).encode()
            if z.read(s+'.txt')!=text:raise ValueError('Independent V09 replay differs: '+s)
    dump(a.result_dir/'independent_audit.json',{'images':1000,'all_rows_match':True,'policy':p,
        'archive_sha256':digest(a.result_dir/'results.zip'),'rf_checkpoint_sha256':RF_SHA,'exit_code':0})


def project(a):
    r=verify(a);files=source_files()
    if getattr(a,'test_identity',None) is not None:
        files['test1000_identity.json']=a.test_identity.read_bytes()
    for n in ['submission_manifest.json','test_ids.json','independent_audit.json']:files[n]=(a.result_dir/n).read_bytes()
    files['README.md']=(f'# {VERSION}\n\nFrozen B: twelve raw F3 views x3.5/11 + RTfull2 + DEIM Native2 + RF Final4. '
        'Class NMS .70 then WBF .75, avg/no-overflow, original conf/top100 contract.\n'
        'Use run_mmd_r14_v09_windows.ps1 or r14_v09_submission.py. Only collect uses the pinned RF native AMP runtime. '
        'RF uses official validation loader, padded NestedTensor and original-size postprocessor; never ordinary predict(). '
        'Existing V08 raw candidates, datasets and checkpoints are external and hash-bound; no model/data tensors included. '
        'RF package source is retained under vendor/ for audit; use the existing pinned 1.12.1 environment. '
        'No platform submission.\n').encode()
    files['SHA256.json']=json.dumps({n:{'bytes':len(b),'sha256':sha256(b).hexdigest()} for n,b in files.items()},indent=2).encode()
    path=a.result_dir/'project_version.zip'
    if path.exists():check_project(a,r);return
    stage=path.with_suffix('.partial-'+uuid4().hex[:8])
    with ZipFile(stage,'x',ZIP_DEFLATED) as z:
        for n,b in files.items():z.writestr(VERSION+'/'+n,b)
    verify_package(stage);stage.rename(path);check_project(a,r)


def check_project(a,r):
    prefix,_=verify_package(a.result_dir/'project_version.zip')
    if prefix!=VERSION:raise ValueError('V09 package prefix differs')
    with ZipFile(a.result_dir/'project_version.zip') as z:
        for n,h in r['code_sha256'].items():
            if sha256(z.read(prefix+'/'+n)).hexdigest()!=h:raise ValueError('Packaged source differs: '+n)
        for n in ['submission_manifest.json','test_ids.json','independent_audit.json']:
            if z.read(prefix+'/'+n)!=(a.result_dir/n).read_bytes():raise ValueError('Packaged provenance differs: '+n)


def final(a):
    r=verify(a);audit=read(a.result_dir/'independent_audit.json');check_project(a,r)
    if not audit['all_rows_match'] or audit['archive_sha256']!=r['archive_sha256'] or audit['policy']!=POLICY:raise ValueError('Audit identity mismatch')
    dump(a.result_dir/'final_validation.json',{'version':VERSION,'images':1000,'boxes':r['boxes'],'policy':POLICY,
        'results_sha256':r['archive_sha256'],'project_sha256':digest(a.result_dir/'project_version.zip'),
        'rf_checkpoint_sha256':RF_SHA,'independent_replay':True,'exit_code':0,'manual_submission_only':True})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['source-identity','preflight','collect','validate','pack','verify','audit','project','final'])
    p.add_argument('--job',type=Path)
    identity=p.add_mutually_exclusive_group()
    identity.add_argument('--test-identity',type=Path)
    identity.add_argument('--test-zip',type=Path)
    p.add_argument('--source-job',type=Path,help='Existing RF cache for a distinct new CPU production job')
    p.add_argument('--historical-package',action='store_true',help='Read-only verify of pinned original V09 package')
    a=p.parse_args()
    if a.historical_package and (a.mode!='verify' or a.test_identity is None):
        p.error('--historical-package requires verify and --test-identity')
    if a.mode=='source-identity':recipe();print(json.dumps(code_identity(),sort_keys=True,separators=(',',':')));return
    if a.job is None:p.error('--job required')
    args=arguments(a.job,a.test_identity,a.source_job)
    args.historical_package=a.historical_package
    if a.test_zip is not None:args.test_zip=a.test_zip
    if a.mode=='collect':
        from r14_v09_rf_native import collect
        collect(args)
    elif a.mode=='validate':
        data=sources(args,load=False);rf_cache(args,data[2],data[4])
    else:globals()[a.mode](args)
    print('V09 '+a.mode+' complete',flush=True)


if __name__=='__main__':main()
