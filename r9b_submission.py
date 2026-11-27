"""Frozen F2 + RT-1400 R9-B preparation. Only 'collect' can run inference.

All baseline/cache/checkpoint/official ID contracts reuse the R8/R7 verifiers.
No model selection from Test1000 and no online submission.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import r8_rt_submission as old
from r4b_collect_candidates import digest
from r4b_submission import verify_package
from r7_f2_code_package import check_local_dependencies
from make_results_zip import write_archive, check_archive
from r9b_fusion import fuse_rows

ROOT = Path(__file__).resolve().parent
RECIPES = ('mmd_r9b_default.json', 'mmd_r9b_enhanced.json')
EXTRA = ('r9b_submission.py', 'r9b_fusion.py', 'run_mmd_r9b_submit_windows.ps1',
         'r9_cpu/d2_rt_duplicates_lib.py', 'r9_cpu/util.py', *RECIPES)
CODE = (*EXTRA, 'r8_rt_submission.py', 'r7_rtdetr.py', 'r7_rtdetr_configured.py',
        'r7_f2_runtime.py', 'r7_f2_recipe.py', 'postproc_eval.py', 'e05_competition_eval.py')
RT_SHA = 'ecd11482b80825d7e14c2d2ea321190b61b8dc925961bbd657560bd48bbbe202'


def recipe(a):
    plan = json.loads(a.recipe.read_bytes())
    rows = old.frozen_plan()['variants']['F2-replace']['members']
    if (plan['schema'] != 'mmd-r9b-submission-v1' or plan['baseline'] != 'F2-replace'
            or plan['members'] != rows or plan['rt_checkpoint_sha256'] != RT_SHA
            or plan['rt_nms_iou'] != .7 or plan['rt_weight'] not in (1, 4)
            or plan['wbf'] != {'iou': .75, 'conf_type': 'avg', 'allows_overflow': False, 'top': 100}
            or plan['calibration'] is not None or plan['rt_pre_fusion_top_k'] is not None):
        raise ValueError('Recipe differs from frozen R9-B deployment contracts')
    name = 'default' if plan['rt_weight'] == 1 else 'enhanced'
    if plan['version'] != f'mmd-r9b-f2-rt1400-nms070-{name}-v1':
        raise ValueError('Recipe version/weight differs')
    if digest(ROOT / 'r7_f2_v1.json') != plan['f2_registration_sha256']:
        raise ValueError('F2 registration bytes changed')
    return plan


def checked(a):
    plan = recipe(a)
    checkpoint = old.rt_checkpoint(a)
    if checkpoint['checkpoint_sha256'] != plan['rt_checkpoint_sha256']:
        raise ValueError('R9-B requires the original RT-1400 epoch100 checkpoint')
    return plan, checkpoint


def project_sources():
    files = old.project_sources()
    for name in EXTRA:
        files[name] = (ROOT / name).read_bytes()
    check_local_dependencies(files)
    return files


def preflight(a):
    plan, checkpoint = checked(a)
    old.baseline(a, load=False)
    project_sources()
    if a.rt_cache.exists():
        _, _, stems, _, image_hash = old.baseline(a, load=False)
        old.rt_candidates(a, checkpoint, stems, image_hash)
    return plan, checkpoint


def collect(a):
    _, checkpoint = preflight(a)
    _, _, stems, _, image_hash = old.baseline(a, load=False)
    if a.rt_cache.exists():
        old.rt_candidates(a, checkpoint, stems, image_hash)
        print('Verified existing raw RT candidates; no inference', flush=True)
        return
    import r7_rtdetr as rt
    args = SimpleNamespace(name=old.RUN_NAME, dataset=a.train_dataset, test_dataset=a.dataset,
        weights=a.rt_initial_weights, scope='test', smoke_preview=False, output=a.rt_cache,
        stop_file=a.stop_file)
    rt.collect(args, (ROOT / 'runs/rgbdt' / old.RUN_NAME).resolve())
    old.rt_candidates(a, checkpoint, stems, image_hash)


def pack(a):
    plan, checkpoint = checked(a)
    base, banks, stems, ids, image_hash = old.baseline(a)
    report, rt = old.rt_candidates(a, checkpoint, stems, image_hash)
    specs = plan['members']
    predictions = {s: fuse_rows([banks[old.candidate_id(row)][s] for row in specs],
        [row['weight'] for row in specs], rt[s], rt_weight=plan['rt_weight'], nms_iou=plan['rt_nms_iou']) for s in stems}
    a.result_dir.mkdir(parents=True, exist_ok=False)
    (a.result_dir / 'test_ids.json').write_text(json.dumps(ids, indent=2) + '\n')
    write_archive(predictions, a.result_dir / 'results.zip')
    parsed = check_archive(a.result_dir / 'results.zip', stems)
    manifest = {'protocol': 'mmd-r9b-submission-v1', 'version': plan['version'], 'scope': 'Test1000',
        'images': len(stems), 'boxes': sum(map(len, parsed.values())), 'recipe': plan,
        'experiment_id': a.result_dir.parent.name,
        'recipe_sha256': digest(a.recipe), 'baseline_manifest_sha256': digest(a.f2_result / 'submission_manifest.json'),
        'baseline_archive_sha256': base['archive_sha256'], 'image_list_sha256': image_hash,
        'archive_sha256': digest(a.result_dir / 'results.zip'), 'test_ids_sha256': digest(a.result_dir / 'test_ids.json'),
        'rt_checkpoint': checkpoint, 'rt_candidate': report,
        'baseline_candidate_provenance': base['members'],
        'code_sha256': {n: digest(ROOT / n) for n in CODE},
        'selection_scope': 'F1 H600 exploratory evidence; deployment uses submitted F2 parents. No F2 H600 fitting or Test1000 selection.'}
    (a.result_dir / 'submission_manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    verify(a)


def verify(a):
    plan, checkpoint = checked(a)
    base, _, stems, ids, image_hash = old.baseline(a, load=False)
    report, _ = old.rt_candidates(a, checkpoint, stems, image_hash)
    m = json.loads((a.result_dir / 'submission_manifest.json').read_bytes())
    expected = {'protocol': 'mmd-r9b-submission-v1', 'version': plan['version'], 'scope': 'Test1000',
        'images': 1000, 'recipe': plan, 'recipe_sha256': digest(a.recipe),
        'experiment_id': a.result_dir.parent.name,
        'baseline_manifest_sha256': digest(a.f2_result / 'submission_manifest.json'),
        'baseline_archive_sha256': base['archive_sha256'], 'image_list_sha256': image_hash,
        'rt_checkpoint': checkpoint, 'rt_candidate': report, 'baseline_candidate_provenance': base['members'],
        'code_sha256': {n: digest(ROOT / n) for n in CODE}}
    if any(m.get(k) != v for k, v in expected.items()):
        raise ValueError('R9-B manifest, source candidates, code or recipe changed')
    if (json.loads((a.result_dir / 'test_ids.json').read_bytes()) != ids
            or digest(a.result_dir / 'test_ids.json') != m['test_ids_sha256']
            or digest(a.result_dir / 'results.zip') != m['archive_sha256']):
        raise ValueError('Official IDs or result archive digest differs')
    rows = check_archive(a.result_dir / 'results.zip', stems)
    if sum(map(len, rows.values())) != m['boxes']:
        raise ValueError('Result box count differs')
    return m


def project(a):
    verify(a)
    files = project_sources()
    for name in ('submission_manifest.json', 'test_ids.json'):
        files[name] = (a.result_dir / name).read_bytes()
    files['README.md'] = (f'# {recipe(a)["version"]}\n\n'
        'F2-replace + RT-1400 epoch100 last.pt. RT raw300 -> class-aware NMS .70 (no cap) -> '
        'append to frozen twelve F2 views -> WBF .75/avg -> top100. '
        'Use r9b_submission.py collect only for missing raw RT export; pack/verify/project are CPU-only. '
        'No datasets or model tensors in this project ZIP; supply official data and manifest-pinned checkpoints separately. '
        'No online submission. H600 training-parent transfer remains unconfirmed.\n').encode()
    files['SHA256.json'] = json.dumps({n: {'bytes': len(b), 'sha256': sha256(b).hexdigest()} for n, b in files.items()}, indent=2).encode()
    output = a.result_dir / 'project_version.zip'
    if output.exists():
        verify_package(output)
        with ZipFile(output) as z:
            prefix = z.namelist()[0].split('/')[0]
            if {n.split('/', 1)[1]: z.read(n) for n in z.namelist()} != files:
                raise ValueError('Existing project ZIP differs; preserve it and use a new job')
        return
    staged = output.with_suffix('.partial')
    with ZipFile(staged, 'x', ZIP_DEFLATED) as z:
        for n, b in files.items():
            z.writestr(f'{recipe(a)["version"]}/{n}', b)
    verify_package(staged)
    staged.replace(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('preflight', 'collect', 'pack', 'verify', 'project'))
    p.add_argument('--recipe', type=Path, default=ROOT / RECIPES[0])
    p.add_argument('--training-exit', type=Path, default=Path('runs/val/mmd-r7-rtdetr-jobs/job-20261126-101940/train-attempt-1/exit_code.txt'))
    p.add_argument('--config', type=Path, default=ROOT / 'mmd_r7_rtdetr_b2_1024_amp.json')
    p.add_argument('--rt-initial-weights', type=Path, default=ROOT / 'weights/pretrained/rtdetr-l.pt')
    p.add_argument('--train-dataset', type=Path, default=Path('datasets/Train2000'))
    p.add_argument('--dataset', type=Path, default=Path('datasets/Test1000'))
    p.add_argument('--test-zip', type=Path, required=True)
    p.add_argument('--f2-result', type=Path, default=Path('runs/val/mmd-r7-f2/job-20261126-094847/F2-replace'))
    p.add_argument('--old-cache-root', type=Path, default=Path('runs/val/mmd-test1000-candidates-v1/candidates'))
    p.add_argument('--r1-cache-root', type=Path, default=Path('runs/val/mmd-r7-f2/r1-20261125-223518-r1/test/candidates'))
    p.add_argument('--r1-checkpoint', type=Path, default=Path('runs/rgbdt/mmd-r7-r1-full-20261125-223518-r1-train/weights/last.pt'))
    p.add_argument('--rt-cache', type=Path, default=Path('runs/val/mmd-r9b-submit/source-20261126-101940/candidate-export'))
    p.add_argument('--result-dir', type=Path)
    p.add_argument('--stop-file', type=Path)
    a = p.parse_args()
    if a.mode in ('pack', 'verify', 'project') and a.result_dir is None:
        p.error('--result-dir required')
    globals()[a.mode](a)
    print(f'R9B {a.mode} completed', flush=True)


if __name__ == '__main__':
    main()
