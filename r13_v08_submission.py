"""Frozen V08 production: reuse V06 raw banks, export only final DEIM native.

Only collect initializes CUDA, in the existing independent DEIM environment.
All other modes are CPU-only. No training, parameter search or platform submit.
"""
import argparse
from copy import copy
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

import r10_joint_submission as base
from e05_competition_eval import Box, CLASSES, valid_box
from r4b_collect_candidates import digest, inputs, save_candidates
from r9_cpu.d2_rt_duplicates_lib import nms
from postproc_eval import fuse, submit
from make_results_zip import write_archive, check_archive
from r4b_submission import verify_package
from r7_f2_code_package import check_local_dependencies

ROOT=Path(__file__).resolve().parent
VERSION='mmd-r13-v08-f3-rtfull-deim1400-native-nms070-w4'
V06_PROJECT_SHA256='ef9de5647f6c943977e6db0b2e047bc7b0823d80c38e3f16bc9b872e094aba47'
DEIM_RUN='mmd-r12-deim-L-1024-b2-20261127-221714-train'
DEIM_SHA256='7b4be3a3e29f2fef492c1d01bdfe7aaa11808d0d1c011180712f15905ca4874c'
SOURCE_COMMIT='09d35d53d39ee3145a1e61e3a989b28b9468d1dd'
SOURCE_ARCHIVE=f'DEIM-{SOURCE_COMMIT}.zip'
SOURCE_SHA256='dd55f0a9f15cae0d72c0a65ac0a370ef652099b51fd52beba477c664c68223b5'
POLICY={'f3_scale':7/11,'yolo_budget':7,'rt_weight':4,'rt_nms_iou':.70,
        'deim_weight':4,'deim_nms_iou':.70,'wbf_iou':.75,'total_weight':15,
        'conf_type':'avg','allows_overflow':False,'top':100,'confidence':.001}
PREDICT={'imgsz':1024,'resize':'square scale-fill','conf':.001,'max_queries':300,
         'half':False,'single_label_per_query':False,'batch':1}
EXTRA=('r13_v08_submission.py','run_mmd_r13_v08_windows.ps1','mmd_r13_v08.json',
       'r11_deim.py','r11_deim_runtime.py','r11_deim_setup.py','r12_deim_transforms.py',
       'mmd_r11_deim.json')
CODE=tuple(sorted(set((*base.CODE,*EXTRA))))


def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def stop(a):
    if a.stop_file and a.stop_file.is_file():raise SystemExit(75)


def recipe():
    expected={'protocol':'mmd-r13-v08-frozen-v1','version':VERSION,'policy':POLICY,
              'deim_run':DEIM_RUN,'deim_checkpoint_sha256':DEIM_SHA256,'prediction_options':PREDICT}
    actual=json.loads((ROOT/'mmd_r13_v08.json').read_bytes())
    if actual!=expected:raise ValueError('V08 frozen recipe differs')
    return actual


def production(a):
    old=copy(a);old.result_dir=a.v06_result
    record=base.verify(old,historical_package_sha256=V06_PROJECT_SHA256)
    if record['rt_kind']!='full' or record['policy']!=base.POLICY:
        raise ValueError('V08 requires the frozen V06 full-data production parent')
    specs=base.f3.registration()['variants']['F3']['members']
    if len(specs)!=12 or sum(r['weight'] for r in specs)!=11:
        raise ValueError('V06 twelve raw F3 views/weight11 differ')
    return record


def deim_identity(a):
    """Read final completion identity without importing the external DEIM runtime."""
    run=ROOT/'runs/rgbdt'/a.deim_run
    if a.deim_run!=DEIM_RUN or a.profile!='L-1024-b2':raise ValueError('V08 DEIM run/profile differs')
    done=json.loads((run/'complete.json').read_bytes())
    expected={'run':DEIM_RUN,'completed_epochs':100,'train_images':1400,'validation_images':600,
              'checkpoint_sha256':DEIM_SHA256,'ema_updates':70000,'last_iter':69999}
    if any(done.get(k)!=v for k,v in expected.items()) or digest(run/'last.pth')!=DEIM_SHA256:
        raise ValueError('V08 requires exact R12 final epoch100 DEIM checkpoint')
    provenance=json.loads((run/'provenance.json').read_bytes())
    return {**expected,'profile':a.profile,'upstream_commit':SOURCE_COMMIT,'weights':'final epoch100 EMA module',
        'training_complete_sha256':digest(run/'complete.json'),'training_provenance_sha256':digest(run/'provenance.json'),
        'initialization':provenance['initialization'],'data_manifest_sha256':provenance['data_manifest_sha256']}


def project_sources():
    files=base.project_sources()
    for name in EXTRA:files[name]=(ROOT/name).read_bytes()
    # Pin and retain the small official source ZIP, including its license. No downloads.
    archive=ROOT/SOURCE_ARCHIVE
    if digest(archive)!=SOURCE_SHA256:raise ValueError('Pinned DEIM source ZIP differs')
    files[SOURCE_ARCHIVE]=archive.read_bytes()
    check_local_dependencies(files)
    return files


def source_identity():
    """Scheduling identity uses the exact packaged dependency closure; CPU only."""
    return {n:sha256(b).hexdigest() for n,b in sorted(project_sources().items())}


def read_native(path,stems):
    with gzip.open(path,'rt',encoding='utf-8') as f:raw=json.load(f)
    if set(raw)!=set(stems) or len(raw)!=1000:raise ValueError('DEIM cache must contain exact Test1000 IDs')
    bank={}
    for s in stems:
        boxes=[]
        if len(raw[s])>300:raise ValueError('DEIM native exceeds top300')
        for r in raw[s]:
            if (len(r)!=6 or isinstance(r[0],bool) or not isinstance(r[0],(int,float))
                    or not math.isfinite(r[0]) or r[0]!=int(r[0])):
                raise ValueError('Invalid DEIM class/row')
            b=Box(int(r[0]),tuple(map(float,r[1:5])),float(r[5]))
            if not valid_box(b) or not all(math.isfinite(x) for x in (*b.xywh,b.confidence)) or b.confidence<.001:
                raise ValueError('Invalid DEIM normalized candidate')
            boxes.append(b)
        bank[s]=boxes
    if not any(bank.values()):raise ValueError('DEIM native export contains no valid candidates')
    return bank


def native_cache(a,checked,stems,image_hash):
    root=a.deim_cache;report=json.loads((root/'report.json').read_bytes())
    expected={'protocol':'mmd-r13-v08-deim-native-test-v1','scope':'test','preview':False,
        'images':1000,'image_stems':stems,'image_list_sha256':image_hash,'classes':list(CLASSES),
        'checkpoint':checked,'head':'official-flattened-query-class-top300','nms':False,
        'prediction_options':PREDICT,'collector_sha256':digest(ROOT/'r13_v08_submission.py')}
    if any(report.get(k)!=v for k,v in expected.items()):raise ValueError('DEIM Test1000 candidate identity/semantics differ')
    path=root/'candidates.json.gz'
    if digest(path)!=report['candidate_sha256']:raise ValueError('DEIM Test1000 candidate SHA256 differs')
    return report,read_native(path,stems)


def preflight(a):
    recipe();production(a);checked=deim_identity(a)
    rt=base.rt_checkpoint(a)
    _,_,stems,_,image_hash=base.baseline(a,load=False)
    base.candidates(a,rt,stems,image_hash) # Existing RTfull1024 raw is mandatory; never regenerate.
    project_sources()
    if a.deim_cache.exists():native_cache(a,checked,stems,image_hash)
    # Validate every existing F3 raw view before spending GPU time.
    base.baseline(a,load=True)
    return checked


def native_rows(logits,boxes):
    """R12 native head verbatim: flattened sigmoid top300; normalized candidate_box."""
    from r7_rtdetr import candidate_box
    if logits.shape!=(300,12) or boxes.shape!=(300,4):raise ValueError('DEIM query/class/coordinate shape differs')
    confidence,index=logits.flatten().topk(300)
    rows=[]
    for q,c,score in zip((index//12).tolist(),(index%12).tolist(),confidence.tolist()):
        if score<.001:continue
        cx,cy,w,h=boxes[q].tolist()
        b=candidate_box(int(c),(cx-w/2,cy-h/2,cx+w/2,cy+h/2),float(score))
        if b is not None:rows.append(b)
    return rows


def collect(a):
    # Full production preflight runs in fusion env in the prior stage. Here DEIM
    # exclusively verifies/loads its own checkpoint and existing image manifest.
    recipe();checked=deim_identity(a)
    images,image_hash=inputs('test',a.dataset);stems=[p.stem for p in images]
    official=json.loads((a.v06_result/'test_ids.json').read_bytes())
    if stems!=[Path(n).stem for n in official]:raise ValueError('DEIM export IDs differ from V06')
    if a.deim_cache.exists():
        native_cache(a,checked,stems,image_hash);print('Verified existing DEIM native cache; no CUDA');return
    import torch
    from PIL import Image
    from torchvision.transforms import functional as F
    import r11_deim as deim
    deim.runtime(a)
    full=deim.inspect_checkpoint(a,complete=True)
    if full['checkpoint_sha256']!=DEIM_SHA256:raise ValueError('DEIM runtime final checkpoint differs')
    run=ROOT/'runs/rgbdt'/a.deim_run
    cfg,_,p=deim.configuration(a,run)
    model=cfg.model
    ckpt=torch.load(run/'last.pth',map_location='cpu',weights_only=False)
    model.load_state_dict(ckpt['ema']['module'],strict=True)
    model=model.cuda().eval();rows={}
    for i,image in enumerate(images,1):
        stop(a)
        with Image.open(image) as im:
            tensor=F.to_tensor(F.resize(im.convert('RGB'),[p['imgsz'],p['imgsz']])).unsqueeze(0).cuda()
        with torch.inference_mode():result=model(tensor)
        rows[image.stem]=native_rows(result['pred_logits'][0].float().sigmoid(),result['pred_boxes'][0].float())
        if i%100==0:print(f'V08 DEIM native {i}/1000',flush=True)
    # Publish only a complete bank; interrupted builds remain as original evidence.
    stage=a.deim_cache.with_name(a.deim_cache.name+'.build-'+uuid4().hex[:8])
    stage.mkdir(parents=True,exist_ok=False)
    save_candidates(stage/'candidates.json.gz',rows)
    from importlib.metadata import version
    dump(stage/'report.json',{'protocol':'mmd-r13-v08-deim-native-test-v1','scope':'test','preview':False,
        'images':1000,'image_stems':stems,'image_list_sha256':image_hash,'classes':list(CLASSES),
        'checkpoint':checked,'head':'official-flattened-query-class-top300','nms':False,
        'prediction_options':PREDICT,'collector_sha256':digest(ROOT/'r13_v08_submission.py'),
        'environment':{n:version(n) for n in ('torch','torchvision','Pillow','transformers')},
        'upstream_archive_sha256':SOURCE_SHA256,
        'candidate_sha256':digest(stage/'candidates.json.gz')})
    staged=copy(a);staged.deim_cache=stage;native_cache(staged,checked,stems,image_hash)
    stage.rename(a.deim_cache)


def validate(a):
    checked=preflight(a)
    _,_,stems,_,image_hash=base.baseline(a,load=False)
    report,_=native_cache(a,checked,stems,image_hash)
    return report


def fused(yolo,weights,rt,deim):
    return submit(fuse([*yolo,nms(rt,.70),nms(deim,.70)],.75,[*[w*7/11 for w in weights],4,4]),0)


def identity(a,checked,rt_report,deim_report,image_hash):
    return {'protocol':'mmd-r13-v08-submission-v1','version':VERSION,'scope':'Test1000','images':1000,
        'policy':POLICY,'recipe':recipe(),'v06_manifest_sha256':digest(a.v06_result/'submission_manifest.json'),
        'v06_archive_sha256':digest(a.v06_result/'results.zip'),'v06_project_sha256':V06_PROJECT_SHA256,
        'members':[{**r,'v08_weight':r['weight']*7/11} for r in base.f3.registration()['variants']['F3']['members']],
        'rt_candidate':rt_report,'deim_checkpoint':checked,'deim_candidate':deim_report,
        'image_list_sha256':image_hash,'experiment_id':a.result_dir.parent.name,
        'code_sha256':{n:digest(ROOT/n) for n in CODE},'deim_source_archive_sha256':SOURCE_SHA256,
        'selection':'Frozen R13 H600 rule transfer; Test1000 only final inference/format/audit; no selection, training or automatic submission. V08 does not gate full training alone.'}


def sources(a,load=True):
    checked=deim_identity(a);rt=base.rt_checkpoint(a)
    _,banks,stems,ids,image_hash=base.baseline(a,load=load)
    rp,rr=base.candidates(a,rt,stems,image_hash);dp,dr=native_cache(a,checked,stems,image_hash)
    return checked,banks,stems,ids,image_hash,rp,rr,dp,dr


def pack(a):
    if a.result_dir.exists():verify(a);print('Verified existing V08 archive; no re-fusion');return
    recipe();production(a)
    checked,banks,stems,ids,image_hash,rp,rr,dp,dr=sources(a)
    specs=base.f3.registration()['variants']['F3']['members'];rows={}
    for s in stems:
        stop(a);rows[s]=fused([banks[base.candidate_id(r)][s] for r in specs],[r['weight'] for r in specs],rr[s],dr[s])
    stage=a.result_dir.with_name(a.result_dir.name+'.build-'+uuid4().hex[:8]);stage.mkdir(parents=True,exist_ok=False)
    dump(stage/'test_ids.json',ids);write_archive(rows,stage/'results.zip')
    parsed=check_archive(stage/'results.zip',stems)
    dump(stage/'submission_manifest.json',{**identity(a,checked,rp,dp,image_hash),
        'boxes':sum(map(len,parsed.values())),'archive_sha256':digest(stage/'results.zip'),
        'test_ids_sha256':digest(stage/'test_ids.json')})
    staged=copy(a);staged.result_dir=stage;verify(staged)
    stage.rename(a.result_dir)


def verify(a):
    recipe();production(a)
    checked,_,stems,ids,image_hash,rp,_,dp,_=sources(a,load=False)
    record=json.loads((a.result_dir/'submission_manifest.json').read_bytes())
    expected=identity(a,checked,rp,dp,image_hash)
    if any(record.get(k)!=v for k,v in expected.items()):raise ValueError('V08 frozen identity/policy changed')
    if (json.loads((a.result_dir/'test_ids.json').read_bytes())!=ids
            or digest(a.result_dir/'test_ids.json')!=record['test_ids_sha256']
            or digest(a.result_dir/'results.zip')!=record['archive_sha256']):raise ValueError('V08 archive/official IDs changed')
    parsed=check_archive(a.result_dir/'results.zip',stems)
    if sum(map(len,parsed.values()))!=record['boxes']:raise ValueError('V08 archive box count differs')
    return record


def audit(a):
    """Independent row serialization replay; does not call fused or pack."""
    verify(a)
    _,banks,stems,_,_,_,rr,_,dr=sources(a)
    specs=base.f3.registration()['variants']['F3']['members']
    with ZipFile(a.result_dir/'results.zip') as z:
        for s in stems:
            stop(a)
            rows=submit(fuse([*[banks[base.candidate_id(r)][s] for r in specs],nms(rr[s],.70),nms(dr[s],.70)],
                             .75,[*[r['weight']*7/11 for r in specs],4,4]),0)
            text=''.join(f"{b.category} "+' '.join(f'{v:.8f}' for v in (*b.xywh,b.confidence))+'\n' for b in rows).encode()
            if z.read(s+'.txt')!=text:raise ValueError('Independent V08 replay differs: '+s)
    dump(a.result_dir/'independent_audit.json',{'protocol':'mmd-r13-v08-independent-replay-v1','images':len(stems),
        'archive_sha256':digest(a.result_dir/'results.zip'),'policy':POLICY,'all_rows_match':True})


def check_audit(a,record):
    r=json.loads((a.result_dir/'independent_audit.json').read_bytes())
    if (r.get('all_rows_match') is not True or r.get('images')!=1000 or r.get('policy')!=POLICY
            or r.get('archive_sha256')!=record['archive_sha256']):raise ValueError('V08 audit does not identify verified results')


def project(a):
    record=verify(a);check_audit(a,record)
    output=a.result_dir/'project_version.zip'
    if output.exists():check_project(a,record);print('Verified existing project package');return
    files=project_sources()
    for n in ['submission_manifest.json','test_ids.json','independent_audit.json']:files[n]=(a.result_dir/n).read_bytes()
    files['README.md']=(f'# {VERSION}\n\nV06 twelve F3 raw views x7/11 + RTfull1024 NMS.70 w4 + final DEIM1400 EMA RGB1024 native top300 NMS.70 w4. WBF.75/avg/conf>.001/top100.\n'
        'Run r13_v08_submission.py --help. DEIM collect uses the independent .r11-envs/deim runtime; CPU production verification uses fusion. Official source ZIP is included; model weights/data/candidates are external and SHA-pinned in the manifest. No installation, training, parameter selection or platform submission.\n').encode()
    files['SHA256.json']=json.dumps({n:{'bytes':len(v),'sha256':sha256(v).hexdigest()} for n,v in files.items()},indent=2).encode()
    stage=output.with_suffix('.partial-'+uuid4().hex[:8])
    with ZipFile(stage,'x',ZIP_DEFLATED) as z:
        for n,v in files.items():z.writestr(VERSION+'/'+n,v)
    verify_package(stage);stage.rename(output);check_project(a,record)


def check_project(a,record):
    path=a.result_dir/'project_version.zip';prefix,_=verify_package(path)
    with ZipFile(path) as z:
        if prefix!=VERSION:raise ValueError('V08 package prefix differs')
        for n,h in record['code_sha256'].items():
            if sha256(z.read(prefix+'/'+n)).hexdigest()!=h:raise ValueError('V08 packaged source differs: '+n)
        for n in ['submission_manifest.json','test_ids.json','independent_audit.json']:
            if z.read(prefix+'/'+n)!=(a.result_dir/n).read_bytes():raise ValueError('V08 packaged provenance differs: '+n)
        if sha256(z.read(prefix+'/'+SOURCE_ARCHIVE)).hexdigest()!=SOURCE_SHA256:raise ValueError('V08 packaged upstream differs')


def final(a):
    record=verify(a);check_audit(a,record);check_project(a,record)
    dump(a.result_dir/'final_validation.json',{'protocol':'mmd-r13-v08-final-validation-v1','version':VERSION,
        'images':1000,'boxes':record['boxes'],'results_sha256':record['archive_sha256'],
        'project_sha256':digest(a.result_dir/'project_version.zip'),'policy':POLICY,
        'independent_replay':True,'exit_code':0,'manual_submission_only':True})


def main():
    if sys.argv[1:]==['source-identity']:
        recipe();print(json.dumps(source_identity(),sort_keys=True,separators=(',',':')));return
    p=argparse.ArgumentParser(description=__doc__,epilog='source-identity (without arguments) prints the CPU scheduling dependency manifest.')
    p.add_argument('mode',choices=('preflight','collect','validate','pack','verify','audit','project','final'))
    p.add_argument('--v06-result',type=Path,required=True);p.add_argument('--test-zip',type=Path,required=True)
    p.add_argument('--rt-training-exit',dest='training_exit',type=Path,required=True);p.add_argument('--rt-run',required=True)
    p.add_argument('--rt-cache',type=Path,required=True);p.add_argument('--deim-cache',type=Path,required=True)
    p.add_argument('--result-dir',type=Path,required=True);p.add_argument('--stop-file',type=Path)
    p.add_argument('--deim-run',default=DEIM_RUN);p.add_argument('--profile',default='L-1024-b2')
    p.add_argument('--data-root',type=Path,default=ROOT/'runs/data/mmd-r11-coco')
    p.add_argument('--upstream',type=Path,default=ROOT/'external/DEIM');p.add_argument('--registry',type=Path,default=ROOT/'weights/pretrained/deim/registry.json')
    p.add_argument('--config',type=Path,default=Path('mmd_r7_rtdetr_b2_1024_amp.json'))
    p.add_argument('--rt-initial-weights',type=Path,default=Path('weights/pretrained/rtdetr-l.pt'))
    p.add_argument('--train-dataset',type=Path,default=Path('datasets/Train2000'));p.add_argument('--dataset',type=Path,default=Path('datasets/Test1000'))
    p.add_argument('--f3-result',type=Path,default=Path('runs/val/mmd-r8-f3/job-20261127-011345/F3'))
    p.add_argument('--old-cache-root',type=Path,default=Path('runs/val/mmd-test1000-candidates-v1/candidates'))
    p.add_argument('--r1-cache-root',type=Path,default=Path('runs/val/mmd-r7-f2/r1-20261125-223518-r1/test/candidates'))
    p.add_argument('--new-cache-root',type=Path,default=Path('runs/val/mmd-r8-f3/e1-20261126-180534/candidates'))
    p.add_argument('--r0-checkpoint',type=Path,default=Path('runs/rgbdt/mmd-r8-e1-R0-full-20261126-180534-train/weights/last.pt'))
    p.add_argument('--b2long-checkpoint',type=Path,default=Path('runs/rgbdt/mmd-r8-e1-B2Long-full-20261126-180534-train/weights/last.pt'))
    p.add_argument('--r1-checkpoint',type=Path,default=Path('runs/rgbdt/mmd-r7-r1-full-20261125-223518-r1-train/weights/last.pt'))
    p.add_argument('--recipe',type=Path,default=Path('mmd_r9b_enhanced.json'))
    a=p.parse_args();a.rt_kind='full';a.name=a.deim_run;a.smoke_preview=False
    globals()[a.mode](a);print('V08 '+a.mode+' completed')


if __name__=='__main__':main()
