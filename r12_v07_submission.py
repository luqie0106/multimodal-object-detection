"""V07 fixed F3 + RTfull1024/1280 w2/w2. Only collect performs new CUDA inference."""
import argparse
from copy import copy
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import r10_joint_submission as base
from e05_competition_eval import CLASSES, valid_box
from r4b_collect_candidates import digest, inputs, save_candidates
from r7_11m_complement import load_rows
from r9_cpu.d2_rt_duplicates_lib import nms
from postproc_eval import fuse, submit
from make_results_zip import write_archive, check_archive
from r4b_submission import verify_package
from r7_f2_code_package import check_local_dependencies

ROOT=Path(__file__).resolve().parent
VERSION='mmd-r12-v07-f3-rtfull-1024-1280-w2-w2'
V06_PROJECT_SHA256='ef9de5647f6c943977e6db0b2e047bc7b0823d80c38e3f16bc9b872e094aba47'
POLICY={'rt_sizes':[1024,1280],'rt_weights':[2,2],'rt_nms_iou':.70,'wbf_iou':.75,
        'conf_type':'avg','allows_overflow':False,'top':100,'confidence':.001}
EXTRA=('r12_v07_submission.py','run_mmd_r12_v07_windows.ps1')
CODE=tuple(sorted(set((*base.CODE,*EXTRA))))
PREDICT={'imgsz':1280,'conf':.001,'max_det':300,'batch':1,'half':False,'rect':False,
         'device':'0','save':False,'verbose':False}


def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def stop(a):
    if a.stop_file and a.stop_file.is_file():raise SystemExit(75)


def production(a):
    old=copy(a);old.result_dir=a.v06_result
    record=base.verify(old,historical_package_sha256=V06_PROJECT_SHA256)
    if record['rt_kind']!='full' or record['policy']!=base.POLICY:raise ValueError('V07 requires frozen V06 F3+RTfull w4 production material')
    return record


def high_cache(a,checked,stems,image_hash):
    path=a.high_cache;report=json.loads((path/'report.json').read_bytes())
    expected={'protocol':'mmd-r12-v07-rtfull1280-raw-v1','scope':'test','preview':False,'images':1000,
        'image_stems':stems,'image_list_sha256':image_hash,'classes':list(CLASSES),'checkpoint_sha256':checked['checkpoint_sha256'],
        'prediction_options':PREDICT,'nms':False,'collector_sha256':digest(ROOT/'r12_v07_submission.py')}
    if any(report.get(k)!=v for k,v in expected.items()):raise ValueError('RTfull1280 candidate provenance differs')
    cache=path/'candidates.json.gz'
    if digest(cache)!=report['candidate_sha256']:raise ValueError('RTfull1280 candidate SHA256 differs')
    rows=load_rows(cache,stems)
    if any(len(v)>300 or any(not valid_box(b) for b in v) for v in rows.values()):raise ValueError('Invalid raw RTfull1280 candidates')
    return report,rows


def project_sources():
    files=base.project_sources()
    for name in EXTRA:files[name]=(ROOT/name).read_bytes()
    check_local_dependencies(files)
    return files


def preflight(a):
    production(a);checked=base.rt_checkpoint(a)
    _,_,stems,_,image_hash=base.baseline(a,load=False)
    base.candidates(a,checked,stems,image_hash) # Existing RT1024 is mandatory: never regenerate it.
    project_sources()
    if a.high_cache.exists():high_cache(a,checked,stems,image_hash)
    return checked


def collect(a):
    checked=preflight(a)
    images,image_hash=inputs('test',a.dataset);stems=[p.stem for p in images]
    if a.high_cache.exists():high_cache(a,checked,stems,image_hash);print('Verified existing RTfull1280; no inference');return
    from ultralytics import RTDETR
    from r7_rtdetr import candidate_box
    model=RTDETR(checked['path'])
    if model.names!=dict(enumerate(CLASSES)):raise ValueError('RTfull class order differs')
    rows={}
    for i,image in enumerate(images,1):
        stop(a);result=model.predict(str(image),**PREDICT)[0]
        if Path(result.path).stem!=image.stem:raise ValueError('RTfull1280 result image ID differs')
        rows[image.stem]=[b for c,xyxy,conf in zip(result.boxes.cls.tolist(),result.boxes.xyxyn.tolist(),result.boxes.conf.tolist())
                         if (b:=candidate_box(int(c),xyxy,float(conf))) is not None]
        if i%100==0:print(f'V07 RTfull1280 {i}/1000',flush=True)
    a.high_cache.mkdir(parents=True,exist_ok=False)
    save_candidates(a.high_cache/'candidates.json.gz',rows)
    dump(a.high_cache/'report.json',{'protocol':'mmd-r12-v07-rtfull1280-raw-v1','scope':'test','preview':False,'images':1000,
        'image_stems':stems,'image_list_sha256':image_hash,'classes':list(CLASSES),'checkpoint_sha256':checked['checkpoint_sha256'],
        'prediction_options':PREDICT,'nms':False,'collector_sha256':digest(ROOT/'r12_v07_submission.py'),
        'candidate_sha256':digest(a.high_cache/'candidates.json.gz')})
    high_cache(a,checked,stems,image_hash)


def fused(yolo,weights,low,high):
    return submit(fuse([*yolo,nms(low,.70),nms(high,.70)],.75,[*weights,2,2]),0)


def identity(a,checked,low,high,image_hash):
    return {'protocol':'mmd-r12-v07-submission-v1','version':VERSION,'scope':'Test1000','images':1000,'policy':POLICY,
        'members':base.f3.registration()['variants']['F3']['members'],
        'v06_manifest_sha256':digest(a.v06_result/'submission_manifest.json'),
        'v06_archive_sha256':digest(a.v06_result/'results.zip'),'v06_score_reported':.542,
        'rt_checkpoint':checked,'rt1024_candidate':low,'rt1280_candidate':high,'image_list_sha256':image_hash,
        'experiment_id':a.result_dir.parent.name,'code_sha256':{n:digest(ROOT/n) for n in CODE},
        'selection':'Frozen H600 RT1400 2/2 multiscale transfer to V06 RTfull; no Test1000 model/parameter selection; no new training'}


def pack(a):
    checked=preflight(a);_,banks,stems,ids,image_hash=base.baseline(a)
    low,lr=base.candidates(a,checked,stems,image_hash);high,hr=high_cache(a,checked,stems,image_hash)
    specs=base.f3.registration()['variants']['F3']['members'];pred={}
    for s in stems:
        stop(a);pred[s]=fused([banks[base.candidate_id(row)][s] for row in specs],[row['weight'] for row in specs],lr[s],hr[s])
    a.result_dir.mkdir(parents=True,exist_ok=False);dump(a.result_dir/'test_ids.json',ids)
    write_archive(pred,a.result_dir/'results.zip');parsed=check_archive(a.result_dir/'results.zip',stems)
    dump(a.result_dir/'submission_manifest.json',{**identity(a,checked,low,high,image_hash),'boxes':sum(map(len,parsed.values())),
        'archive_sha256':digest(a.result_dir/'results.zip'),'test_ids_sha256':digest(a.result_dir/'test_ids.json')})
    verify(a)


def verify(a):
    production(a);checked=base.rt_checkpoint(a);_,_,stems,ids,image_hash=base.baseline(a,load=False)
    low,_=base.candidates(a,checked,stems,image_hash);high,_=high_cache(a,checked,stems,image_hash)
    record=json.loads((a.result_dir/'submission_manifest.json').read_bytes());expected=identity(a,checked,low,high,image_hash)
    if any(record.get(k)!=v for k,v in expected.items()):raise ValueError('V07 policy/source identity changed')
    if json.loads((a.result_dir/'test_ids.json').read_bytes())!=ids or digest(a.result_dir/'test_ids.json')!=record['test_ids_sha256'] or digest(a.result_dir/'results.zip')!=record['archive_sha256']:
        raise ValueError('V07 archive/official IDs changed')
    parsed=check_archive(a.result_dir/'results.zip',stems)
    if sum(map(len,parsed.values()))!=record['boxes']:raise ValueError('V07 box count differs')
    return record


def audit(a):
    """Separate CPU replay of every ZIP row from the frozen source candidates."""
    verify(a);checked=base.rt_checkpoint(a)
    _,banks,stems,_,image_hash=base.baseline(a)
    _,low=base.candidates(a,checked,stems,image_hash);_,high=high_cache(a,checked,stems,image_hash)
    specs=base.f3.registration()['variants']['F3']['members']
    with ZipFile(a.result_dir/'results.zip') as archive:
        for stem in stems:
            stop(a)
            original=[banks[base.candidate_id(row)][stem] for row in specs]
            result=submit(fuse([*original,nms(low[stem],.70),nms(high[stem],.70)],.75,[*[row['weight'] for row in specs],2,2]),0)
            expected=''.join(f"{b.category} "+' '.join(f"{v:.8f}" for v in (*b.xywh,b.confidence))+'\n' for b in result).encode('utf-8')
            if archive.read(stem+'.txt')!=expected:raise ValueError('Independent V07 replay differs: '+stem)
    dump(a.result_dir/'independent_audit.json',{'protocol':'mmd-r12-v07-independent-replay-v1','images':len(stems),
        'archive_sha256':digest(a.result_dir/'results.zip'),'policy':POLICY,'all_rows_match':True})


def project(a):
    record=verify(a)
    audit_record=json.loads((a.result_dir/'independent_audit.json').read_bytes())
    if audit_record.get('all_rows_match') is not True or audit_record.get('images')!=1000 or audit_record.get('archive_sha256')!=record['archive_sha256'] or audit_record.get('policy')!=POLICY:
        raise ValueError('V07 independent audit does not identify the verified archive/policy')
    files=project_sources()
    for name in ('submission_manifest.json','test_ids.json','independent_audit.json'):files[name]=(a.result_dir/name).read_bytes()
    files['README.md']=(f'# {VERSION}\n\nFrozen F3 raw members + RTfull1024/1280, independently NMS.70, weights2/2, WBF.75/avg/conf>.001/top100. No platform submission.\n').encode()
    files['SHA256.json']=json.dumps({n:{'bytes':len(b),'sha256':sha256(b).hexdigest()} for n,b in files.items()},indent=2).encode()
    output=a.result_dir/'project_version.zip';staged=output.with_suffix('.partial')
    with ZipFile(staged,'x',ZIP_DEFLATED) as z:
        for n,b in files.items():z.writestr(f'{VERSION}/{n}',b)
    verify_package(staged);staged.replace(output)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('preflight','collect','pack','verify','audit','project'))
    p.add_argument('--v06-result',type=Path,required=True);p.add_argument('--test-zip',type=Path,required=True)
    p.add_argument('--rt-training-exit',dest='training_exit',type=Path,required=True);p.add_argument('--rt-run',required=True)
    p.add_argument('--rt-cache',type=Path,required=True);p.add_argument('--high-cache',type=Path,required=True)
    p.add_argument('--result-dir',type=Path,required=True);p.add_argument('--stop-file',type=Path)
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
    a=p.parse_args();a.rt_kind='full';globals()[a.mode](a);print('V07 '+a.mode+' completed')


if __name__=='__main__':main()
