"""Frozen F2-replace + the completed R7 RT route; no training or scoring."""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

from e05_competition_eval import CLASSES, valid_box
from make_results_zip import IMAGE_SUFFIXES, check_archive, write_archive
from postproc_eval import fuse, submit
from r4b_collect_candidates import digest, inputs, runtime_files, FROZEN_CONFIG
from r4b_submission import TRAIN_FILES, verify_package
from r7_f2_recipe import registration
from r7_f2_runtime import (verify_test1000 as verify_f2, load_f1_cache, load_new_members,
                           completed_checkpoint, candidate_id)
from r7_f2_code_package import F2_FILES, check_local_dependencies, F1_ARCHIVE
from r7_11m_complement import load_rows

ROOT = Path(__file__).resolve().parent
SOURCE_JOB = '20261126-101940'
RUN_NAME = f'mmd-r7-rtdetr-{SOURCE_JOB}-night'
VARIANTS = ('replace-r0-w1', 'add-w1', 'add-w0.5')
PROTOCOL = 'mmd-r8-f2-rt-submission-v1'
EXTRA_FILES = ('r8_rt_submission.py', 'run_mmd_r8_rt_submit_windows.ps1',
               'r7_rtdetr.py', 'r7_rtdetr_configured.py', 'mmd_r7_rtdetr_b2_1024_amp.json')


def frozen_plan():
    plan = registration()
    if json.loads((ROOT / 'r7_f2_v1.json').read_bytes()) != plan:
        raise ValueError('Frozen F2 registration changed')
    return plan


def members_for(variant):
    if variant not in VARIANTS:
        raise ValueError('Choose one of the three E0 variants explicitly')
    rows = [dict(r) for r in frozen_plan()['variants']['F2-replace']['members']]
    rt = {'channel': 'rt_1024', 'source': 'rt', 'model': 'rtdetr', 'imgsz': 1024,
          'flip': False, 'grid': 0, 'weight': .5 if variant == 'add-w0.5' else 1}
    if variant == 'replace-r0-w1':
        return [rt if r['channel'] == 'r0_1024' else r for r in rows]
    return rows + [rt]


def rt_checkpoint(a):
    """The same configured CPU inspector used by the R7 export, never a best.pt search."""
    from r7_rtdetr_configured import configure
    recipe, _ = configure(a.config)
    if recipe != {'batch':2, 'imgsz':1024, 'workers':2, 'epochs':100, 'nbs':16, 'amp':True}:
        raise ValueError('RT recipe must remain the running 1024/b2/AMP/100 configuration')
    import r7_rtdetr as rt
    run = ROOT / 'runs/rgbdt' / RUN_NAME
    args = SimpleNamespace(name=RUN_NAME, dataset=a.train_dataset, weights=a.rt_initial_weights)
    checked = rt.inspect_checkpoint(args, run.resolve(), complete=True)
    if json.loads((run / 'r7_rtdetr_complete.json').read_bytes()) != checked:
        raise ValueError('RT completion marker differs from epoch100 last.pt')
    if a.training_exit.read_text(encoding='utf-8-sig').strip() != '0':
        raise ValueError('RT training attempt did not exit successfully')
    return checked


def selection(a, checked):
    if not a.confirm_selection or a.variant not in VARIANTS:
        raise ValueError('Explicit --variant and --confirm-selection from the user are required')
    e0 = json.loads(a.e0_result.read_bytes())
    if (e0.get('protocol') != 'mmd-r8-e0-v2' or a.variant not in e0.get('delta_pp', {})
            or e0.get('provenance', {}).get('complete', {}).get('checkpoint_sha256') != checked['checkpoint_sha256']):
        raise ValueError('Require E0 v2 from the same RT last.pt; F2 H600 scores are not selection evidence')
    return {'variant': a.variant, 'user_confirmed': True, 'e0_sha256': digest(a.e0_result),
            'e0_delta_pp': e0['delta_pp'][a.variant], 'e0_decision': e0.get('decision'),
            'selection_scope': 'E0 F1 exploratory holdout + explicit user confirmation; no F2 H600 selection'}


def baseline(a, *, load=True):
    record = verify_f2(a.f2_result, a.test_zip, a.old_cache_root, a.r1_cache_root,
                       a.r1_checkpoint, a.dataset)
    if record['variant'] != 'F2-replace':
        raise ValueError('Baseline must be the submitted F2-replace')
    images, image_hash = inputs('test', a.dataset)
    stems = [p.stem for p in images]
    with ZipFile(a.test_zip) as z:
        ids = sorted(n for n in z.namelist() if n.startswith('visible/') and PurePosixPath(n).suffix.lower() in IMAGE_SUFFIXES)
    plan = frozen_plan()
    banks = {}
    if load:
        ckhash, _ = completed_checkpoint(a.r1_checkpoint)
        _, banks = load_new_members(a.r1_checkpoint, ckhash, 'test', a.r1_cache_root, images, image_hash, plan)
        for row in plan['variants']['F2-replace']['members']:
            if row['source'] != 'r1_full':
                _, banks[row['channel']] = load_f1_cache(a.old_cache_root, row['channel'], 'test', images, image_hash, stems)
    return record, banks, stems, ids, image_hash


def rt_candidates(a, checked, stems, image_hash):
    report_path = a.rt_cache / 'report.json'
    report = json.loads(report_path.read_bytes())
    expected = {'protocol':'r7-rtdetr-candidates-v1', 'scope':'test', 'preview':False,
                'images':1000, 'image_stems':stems, 'image_list_sha256':image_hash,
                'checkpoint_sha256':checked['checkpoint_sha256'], 'classes':list(CLASSES),
                'nms':False, 'collector_sha256':digest(ROOT / 'r7_rtdetr.py'),
                'prediction_options':{'imgsz':1024,'conf':.001,'max_det':300,'batch':1,'half':False,'rect':False}}
    if any(report.get(k) != v for k,v in expected.items()):
        raise ValueError('RT Test1000 candidate provenance differs')
    cache = a.rt_cache / 'candidates.json.gz'
    if digest(cache) != report['candidate_sha256'] or digest(a.rt_cache / 'results.zip') != report['archive_sha256']:
        raise ValueError('RT candidate/export bytes differ from sidecar')
    rows = load_rows(cache, stems)
    if any(not valid_box(b) for boxes in rows.values() for b in boxes):
        raise ValueError('Invalid RT candidate box')
    return report, rows


def project_sources():
    paths = {*runtime_files(ROOT), *map(Path, (*TRAIN_FILES, *F2_FILES, *EXTRA_FILES)), FROZEN_CONFIG.relative_to(ROOT)}
    files = {p.as_posix():(ROOT / p).read_bytes() for p in sorted(paths)}
    check_local_dependencies(files)
    prefix, _ = verify_package(F1_ARCHIVE)
    with ZipFile(F1_ARCHIVE) as z:
        if z.read(f'{prefix}/mmd_r4b_frozen.json') != FROZEN_CONFIG.read_bytes():
            raise ValueError('Archived F1 config differs')
        files['requirements.txt'] = z.read(f'{prefix}/requirements.txt')
    files['submission/mmd-r4b-f1-v1-code.zip'] = F1_ARCHIVE.read_bytes()
    return files


def preflight(a):
    checked = rt_checkpoint(a)
    selection(a, checked)
    baseline(a, load=False)
    project_sources()  # Missing project dependencies fail BEFORE the GPU pass.
    return checked


def collect(a):
    checked = preflight(a)
    _, _, stems, _, image_hash = baseline(a, load=False)
    if a.rt_cache.exists():
        rt_candidates(a, checked, stems, image_hash)
        print(f'Verified existing RT Test1000 cache: {a.rt_cache}', flush=True)
        return
    import r7_rtdetr as rt
    args = SimpleNamespace(name=RUN_NAME, dataset=a.train_dataset, test_dataset=a.dataset,
                           weights=a.rt_initial_weights, scope='test', smoke_preview=False,
                           output=a.rt_cache, stop_file=a.stop_file)
    rt.collect(args, (ROOT / 'runs/rgbdt' / RUN_NAME).resolve())
    rt_candidates(a, checked, stems, image_hash)


def fuse_rows(specs, banks, rt_rows, stems):
    return {s: submit(fuse([rt_rows[s] if r['source']=='rt' else banks[candidate_id(r)][s] for r in specs],
                           .75, [r['weight'] for r in specs]), 0) for s in stems}


def pack(a):
    checked = rt_checkpoint(a)
    approval = selection(a, checked)
    base, banks, stems, ids, image_hash = baseline(a)
    report, rt_rows = rt_candidates(a, checked, stems, image_hash)
    specs = members_for(a.variant)
    predictions = fuse_rows(specs, banks, rt_rows, stems)
    a.result_dir.mkdir(parents=True, exist_ok=False)
    (a.result_dir / 'test_ids.json').write_text(json.dumps(ids, indent=2)+'\n')
    write_archive(predictions, a.result_dir / 'results.zip')
    parsed = check_archive(a.result_dir / 'results.zip', stems)
    by_name = {r['channel']:r for r in base['members']}
    manifest = {'protocol':PROTOCOL,'scope':'Test1000','source_job':SOURCE_JOB,'variant':a.variant,
                'images':1000,'boxes':sum(map(len,parsed.values())), 'settings':frozen_plan()['settings'],
                'members':specs, 'weights':[r['weight'] for r in specs], 'selection':approval,
                'baseline_manifest_sha256':digest(a.f2_result / 'submission_manifest.json'),
                'baseline_archive_sha256':base['archive_sha256'], 'image_list_sha256':image_hash,
                'test_ids_sha256':digest(a.result_dir / 'test_ids.json'),
                'archive_sha256':digest(a.result_dir / 'results.zip'),
                'rt_checkpoint':checked, 'rt_candidate':report,
                'candidate_provenance':[report if r['source']=='rt' else by_name[candidate_id(r)] for r in specs]}
    (a.result_dir / 'submission_manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    verify(a)


def verify(a):
    """Re-open official IDs, checkpoints, every sidecar and final ZIP; no fusion or inference."""
    checked = rt_checkpoint(a)
    approval = selection(a, checked)
    base, _, stems, ids, image_hash = baseline(a, load=False)
    report, _ = rt_candidates(a, checked, stems, image_hash)
    m = json.loads((a.result_dir / 'submission_manifest.json').read_bytes())
    specs = members_for(a.variant)
    by_name = {r['channel']:r for r in base['members']}
    expected = {'protocol':PROTOCOL,'scope':'Test1000','source_job':SOURCE_JOB,'variant':a.variant,
                'images':1000,'settings':frozen_plan()['settings'],'members':specs,
                'weights':[r['weight'] for r in specs], 'selection':approval,
                'baseline_manifest_sha256':digest(a.f2_result / 'submission_manifest.json'),
                'baseline_archive_sha256':base['archive_sha256'], 'image_list_sha256':image_hash,
                'rt_checkpoint':checked,'rt_candidate':report,
                'candidate_provenance':[report if r['source']=='rt' else by_name[candidate_id(r)] for r in specs]}
    if any(m.get(k)!=v for k,v in expected.items()):
        raise ValueError('Submission manifest differs from selected frozen F2 + RT variant')
    if json.loads((a.result_dir/'test_ids.json').read_bytes()) != ids or digest(a.result_dir/'test_ids.json') != m['test_ids_sha256']:
        raise ValueError('Official Test1000 IDs differ')
    if digest(a.result_dir/'results.zip') != m['archive_sha256']:
        raise ValueError('Result archive digest differs')
    parsed = check_archive(a.result_dir/'results.zip',stems)
    if sum(map(len,parsed.values())) != m['boxes']:
        raise ValueError('Result box count differs')
    return m


def project(a):
    verify(a)
    files = project_sources()
    files['submission_manifest.json'] = (a.result_dir/'submission_manifest.json').read_bytes()
    files['test_ids.json'] = (a.result_dir/'test_ids.json').read_bytes()
    files['e0_selection_evidence.json'] = a.e0_result.read_bytes()
    files['README.md'] = (f'# R8 F2 + RT: {a.variant}\n\n'
                         'Use r8_rt_submission.py --help and the bundled Windows launcher. '
                         'RT checkpoint: current job epoch100 last.pt, train1400, never RT-full. '
                         'Original F2 members/weights/settings are frozen. Cached Test1000 export is shared by all three variants. '
                         'Use pack/verify/project for CPU-only recovery; collect is the only GPU entry. '
                         'Datasets and model tensors are supplied separately; see manifest for SHA-256 identities.\n').encode()
    files['SHA256.json'] = json.dumps({n:{'bytes':len(b),'sha256':sha256(b).hexdigest()} for n,b in files.items()},indent=2).encode()
    output = a.result_dir/'project_version.zip'
    if output.exists():
        verify_package(output)
        with ZipFile(output) as z:
            prefix = z.namelist()[0].split('/')[0]
            if {n.split('/',1)[1]:z.read(n) for n in z.namelist()} != files:
                raise ValueError('Existing project package differs; preserve it and use a new recovery directory')
        return
    staged = output.with_suffix('.partial')
    if staged.exists():
        raise FileExistsError(f'Preserve previous partial package before retry: {staged}')
    with ZipFile(staged,'x',ZIP_DEFLATED) as z:
        for n,b in files.items(): z.writestr(f'{PROTOCOL}/{n}',b)
    verify_package(staged)
    staged.replace(output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('preflight','collect','pack','verify','project'))
    p.add_argument('--variant',choices=VARIANTS,required=True)
    p.add_argument('--confirm-selection',action='store_true')
    p.add_argument('--e0-result',type=Path,required=True)
    p.add_argument('--training-exit',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'mmd_r7_rtdetr_b2_1024_amp.json')
    p.add_argument('--rt-initial-weights',type=Path,default=ROOT/'weights/pretrained/rtdetr-l.pt')
    p.add_argument('--train-dataset',type=Path,default=Path('datasets/Train2000'))
    p.add_argument('--dataset',type=Path,default=Path('datasets/Test1000'))
    p.add_argument('--test-zip',type=Path,required=True)
    p.add_argument('--f2-result',type=Path,default=Path('runs/val/mmd-r7-f2/job-20261126-094847/F2-replace'))
    p.add_argument('--old-cache-root',type=Path,default=Path('runs/val/mmd-test1000-candidates-v1/candidates'))
    p.add_argument('--r1-cache-root',type=Path,default=Path('runs/val/mmd-r7-f2/r1-20261125-223518-r1/test/candidates'))
    p.add_argument('--r1-checkpoint',type=Path,default=Path('runs/rgbdt/mmd-r7-r1-full-20261125-223518-r1-train/weights/last.pt'))
    p.add_argument('--rt-cache',type=Path,default=Path(f'runs/val/mmd-r8-rt-submit/source-{SOURCE_JOB}/candidate-export'))
    p.add_argument('--result-dir',type=Path)
    p.add_argument('--stop-file',type=Path)
    a=p.parse_args()
    if a.mode in ('pack','verify','project') and a.result_dir is None: p.error('--result-dir is required')
    globals()[a.mode](a)
    print(f'RT submission {a.mode} completed',flush=True)


if __name__=='__main__': main()
