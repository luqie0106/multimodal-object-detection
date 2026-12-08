"""Seal/admit one actual YOLO26 two-epoch recovery + candidate-mapping smoke."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace

from r4b_collect_candidates import digest, runtime_files
from r7_11m_complement import load_rows
from make_results_zip import check_archive
from train_bt import atomic_write
import r8_yolo26 as y


def fingerprint():
    root=Path(__file__).resolve().parent
    files=set(runtime_files(root)) | {Path(n) for n in ('r8_yolo26.py','r8_yolo26_gate.py','mmd_r8_yolo26.json',
                                                       'run_mmd_r8_yolo26_windows.ps1','train_bt.py')}
    return sha256(''.join(f'{p.as_posix()} {digest(root/p)}\n' for p in sorted(files)).encode()).hexdigest()


def record_from_log(path):
    lines=path.read_text(encoding='utf-8-sig').splitlines()
    matches=[s.removeprefix('R8_YOLO26_CHECKPOINT ') for s in lines if s.startswith('R8_YOLO26_CHECKPOINT ')]
    if len(matches)!=1: raise ValueError(f'Missing unique checkpoint inspection: {path}')
    return json.loads(matches[0])


def verify_smoke(job, weights_sha):
    for stage,code in (('smoke-phase-1','75'),('smoke-phase-2','75'),('checkpoint-phase-1','0'),('checkpoint-phase-2','0'),('smoke-export','0')):
        if (job/stage/'exit_code.txt').read_text().strip()!=code: raise ValueError(f'Unsuccessful smoke stage {stage}')
    one=record_from_log(job/'checkpoint-phase-1/stdout.log')
    two=record_from_log(job/'checkpoint-phase-2/stdout.log')
    if (one['completed_epochs']!=1 or two['completed_epochs']!=2 or one['run']!=two['run']
            or one['initial_weights_sha256']!=weights_sha or two['initial_weights_sha256']!=weights_sha
            or not 0<one['optimizer_updates']<two['optimizer_updates']
            or not 0<one['updates']<two['updates'] or two['elapsed_seconds']<=one['elapsed_seconds']):
        raise ValueError('Smoke must prove fresh epoch1 and restored advancing epoch2')
    args=SimpleNamespace(name=two['run'],weights=y.WEIGHTS_DEFAULT,weights_sha256=weights_sha,dataset=Path('datasets/Train2000'))
    current=y.inspect_checkpoint(args,(y.TRAIN_PROJECT/two['run']).resolve())
    if current!=two: raise ValueError('Smoke checkpoint changed since successful inspection')
    export=job/'candidate-preview';report=json.loads((export/'report.json').read_bytes())
    if (report.get('protocol')!='r8-yolo26-o2m-candidates-v1' or report.get('preview') is not True
            or report.get('images')!=24 or report.get('checkpoint_sha256')!=two['checkpoint_sha256']
            or report.get('head')!='one2many' or report.get('mapping_audit',{}).get('passed') is not True
            or report.get('mapping_audit',{}).get('box_count',0)<1
            or digest(export/'candidates.json.gz')!=report['candidate_sha256']
            or digest(export/'results.zip')!=report['archive_sha256']):
        raise ValueError('Need 24-image one-to-many preview with nonempty coordinate mapping proof')
    rows=load_rows(export/'candidates.json.gz',report['image_stems'])
    check_archive(export/'results.zip',report['image_stems'])
    if not any(rows.values()): raise ValueError('Empty preview cannot prove candidate mapping')
    return {'protocol':'r8-yolo26-smoke-v1','run':two['run'],'weights_sha256':weights_sha,
            'source_sha256':fingerprint(),'checkpoint_sha256':two['checkpoint_sha256'],
            'first':one,'resumed':two,'preview_sha256':digest(export/'report.json'),
            'timing':{'first_epoch_seconds':one['elapsed_seconds'],
                      'resumed_epoch_seconds':two['elapsed_seconds']-one['elapsed_seconds'],
                      'rough_150ep_fit_hours':(two['elapsed_seconds']-one['elapsed_seconds'])*150/3600,
                      'limit':'Warmup smoke extrapolation, excludes final validation/export/scoring; no wallclock stop'}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('seal','admit'))
    p.add_argument('--smoke-job-dir',type=Path,required=True)
    p.add_argument('--weights-sha256',required=True)
    a=p.parse_args(); record=verify_smoke(a.smoke_job_dir,a.weights_sha256)
    marker=a.smoke_job_dir/'smoke_success.json'
    if a.mode=='seal':
        if marker.exists():raise FileExistsError(marker)
        atomic_write(marker,(json.dumps(record,indent=2)+'\n').encode())
    elif json.loads(marker.read_bytes())!=record:
        raise ValueError('Smoke admission no longer matches current code/weights/export/checkpoint')
    print(f'YOLO26 smoke {a.mode} passed: {marker}',flush=True)

if __name__=='__main__':main()
