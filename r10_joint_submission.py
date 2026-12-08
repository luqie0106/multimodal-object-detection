"""Fixed F3 + RT deployment. Only collect may use CUDA; no online submission."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import r8_f3 as f3
import r9b_submission as r9
from r4b_collect_candidates import digest, inputs
from r7_f2_recipe import registration as f2_registration
from r7_f2_runtime import completed_checkpoint, load_new_members, load_f1_cache, candidate_id
from r7_f2_code_package import check_local_dependencies
from r4b_submission import verify_package
from r9b_fusion import fuse_rows
from make_results_zip import write_archive, check_archive

ROOT = Path(__file__).resolve().parent
POLICY = {'rt_nms_iou': .70, 'rt_weight': 4, 'wbf_iou': .75,
          'conf_type': 'avg', 'allows_overflow': False, 'top': 100}
EXTRA = ('r10_joint_submission.py', 'r10_rtdetr_full.py', 'r8_f3.py', 'r14_test_identity.py',
         'run_mmd_r10_rtdetr_windows.ps1', 'mmd_r10_rtdetr_full.json',
         'run_mmd_r10_joint_cpu.ps1')
CODE = tuple(sorted(set((*EXTRA, *r9.CODE))))


def checkpoints(a):
    return {'r0_full': a.r0_checkpoint, 'b2long_full': a.b2long_checkpoint}


def baseline(a, load=True):
    test_identity = getattr(a, 'test_identity', None)
    record = f3.verify_test1000(a.f3_result, a.test_zip, a.old_cache_root,
        a.r1_cache_root, a.new_cache_root, checkpoints(a), a.dataset, a.r1_checkpoint,
        test_identity=test_identity)
    images, image_hash = inputs('test', a.dataset)
    stems = [p.stem for p in images]
    ids = json.loads((a.f3_result / 'test_ids.json').read_bytes())
    banks = {}
    plan = f3.registration()
    if load:
        historical_source_sha256 = None
        if test_identity is not None:
            from r14_test_identity import load as load_identity, historical_f3_sha
            historical_source_sha256 = historical_f3_sha(load_identity(test_identity, a.dataset))
        _, banks = f3.load_full(checkpoints(a), a.new_cache_root, images, image_hash, plan, historical_source_sha256)
        r1_hash, _ = completed_checkpoint(a.r1_checkpoint)
        _, r1 = load_new_members(a.r1_checkpoint, r1_hash, 'test', a.r1_cache_root,
                                  images, image_hash, f2_registration())
        banks.update(r1)
        for row in plan['variants']['F3']['members']:
            if row.get('source') not in ('f3_full', 'r1_full'):
                _, banks[row['channel']] = load_f1_cache(a.old_cache_root, row['channel'],
                                                        'test', images, image_hash, stems)
    return record, banks, stems, ids, image_hash


def rt_checkpoint(a):
    if a.rt_kind == '1400':
        if a.rt_run != r9.old.RUN_NAME:
            raise ValueError('RT1400 requires the frozen R7 completed run')
        return r9.checked(a)[1]
    import r10_rtdetr_full as full
    full.configure()
    import r7_rtdetr as rt
    run = (ROOT / 'runs/rgbdt' / a.rt_run).resolve()
    if not a.rt_run.startswith('mmd-r10-rtdetr-full-'):
        raise ValueError('Full deployment requires a distinct R10 full run')
    args = SimpleNamespace(name=a.rt_run, dataset=a.train_dataset, weights=a.rt_initial_weights)
    checked = rt.inspect_checkpoint(args, run, complete=True)
    if json.loads((run / 'r7_rtdetr_complete.json').read_bytes()) != checked:
        raise ValueError('RTfull completion marker differs from epoch100 last.pt')
    if a.training_exit.read_text(encoding='utf-8-sig').strip() != '0':
        raise ValueError('RTfull training attempt must exit zero')
    return checked


def candidates(a, checked, stems, image_hash):
    # R7 collector stays unchanged: identical raw300 protocol for both parents.
    return r9.old.rt_candidates(a, checked, stems, image_hash)


def project_sources():
    files = r9.project_sources()
    for name in EXTRA:
        files[name] = (ROOT / name).read_bytes()
    check_local_dependencies(files)
    return files


def preflight(a):
    checked = rt_checkpoint(a)
    _, _, stems, _, image_hash = baseline(a, load=False)
    project_sources()
    if a.rt_cache.exists():
        candidates(a, checked, stems, image_hash)
    return checked


def collect(a):
    checked = preflight(a)
    _, _, stems, _, image_hash = baseline(a, load=False)
    if a.rt_cache.exists():
        candidates(a, checked, stems, image_hash)
        print('Verified existing raw RT cache; no inference')
        return
    import r7_rtdetr as rt
    args = SimpleNamespace(name=a.rt_run, dataset=a.train_dataset, test_dataset=a.dataset,
        weights=a.rt_initial_weights, scope='test', smoke_preview=False, output=a.rt_cache,
        stop_file=a.stop_file)
    rt.collect(args, (ROOT / 'runs/rgbdt' / a.rt_run).resolve())
    candidates(a, checked, stems, image_hash)


def version(a):
    return f'mmd-r10-f3-rt{a.rt_kind}-nms070-w4-v1'


def identity(a, base, checked, rt_report, image_hash):
    return {'protocol': 'mmd-r10-joint-submission-v1', 'version': version(a),
        'scope': 'Test1000', 'images': 1000, 'policy': POLICY,
        'members': f3.registration()['variants']['F3']['members'],
        'f3_manifest_sha256': digest(a.f3_result / 'submission_manifest.json'),
        'f3_archive_sha256': base['archive_sha256'], 'image_list_sha256': image_hash,
        'rt_kind': a.rt_kind, 'rt_run': a.rt_run, 'rt_checkpoint': checked,
        'rt_candidate': rt_report, 'code_sha256': {n: digest(ROOT / n) for n in CODE},
        'experiment_id': a.result_dir.parent.name,
        'selection_scope': 'Frozen R9-B H600 policy transfer; Train2000 overlaps H600. '
        'No Test1000 fitting or checkpoint selection; deployment value remains unverified.'}


def pack(a):
    checked = rt_checkpoint(a)
    base, banks, stems, ids, image_hash = baseline(a)
    report, rt = candidates(a, checked, stems, image_hash)
    specs = f3.registration()['variants']['F3']['members']
    predictions = {}
    for s in stems:
        if a.stop_file is not None and a.stop_file.is_file():
            raise SystemExit(75)
        predictions[s] = fuse_rows([banks[candidate_id(row)][s] for row in specs],
            [row['weight'] for row in specs], rt[s], rt_weight=4, nms_iou=.70)
    a.result_dir.mkdir(parents=True, exist_ok=False)
    (a.result_dir / 'test_ids.json').write_text(json.dumps(ids, indent=2) + '\n')
    write_archive(predictions, a.result_dir / 'results.zip')
    parsed = check_archive(a.result_dir / 'results.zip', stems)
    record = {**identity(a, base, checked, report, image_hash),
        'experiment_id': a.result_dir.parent.name,
        'boxes': sum(map(len, parsed.values())),
        'archive_sha256': digest(a.result_dir / 'results.zip'),
        'test_ids_sha256': digest(a.result_dir / 'test_ids.json')}
    (a.result_dir / 'submission_manifest.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    verify(a)


def historical_sources(result_dir, package_sha256):
    """Validate explicit historical provenance against its trusted packaged source."""
    package = result_dir / 'project_version.zip'
    if digest(package) != package_sha256:
        raise ValueError('Historical production project package SHA256 differs')
    prefix, _ = verify_package(package)
    with ZipFile(package) as archive:
        manifest_bytes = (result_dir / 'submission_manifest.json').read_bytes()
        if archive.read(f'{prefix}/submission_manifest.json') != manifest_bytes:
            raise ValueError('Historical packaged/external submission manifests differ')
        if archive.read(f'{prefix}/test_ids.json') != (result_dir / 'test_ids.json').read_bytes():
            raise ValueError('Historical packaged/external image IDs differ')
        record = json.loads(manifest_bytes)
        original = ast.parse(archive.read(f'{prefix}/r10_joint_submission.py').decode('utf-8'))
        assignments = {n.targets[0].id: n.value for n in original.body
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
        names = ast.literal_eval(assignments['EXTRA'])
        if set(record['code_sha256']) != set(names):
            raise ValueError('Historical manifest source set differs from its original EXTRA contract')
        if record['policy'] != ast.literal_eval(assignments['POLICY']):
            raise ValueError('Historical manifest policy differs from its original source')
        actual = {name: sha256(archive.read(f'{prefix}/{name}')).hexdigest() for name in names}
        if actual != record['code_sha256']:
            raise ValueError('Historical manifest source hashes differ from its project package')
    return actual


def verify(a, *, historical_package_sha256=None):
    checked = rt_checkpoint(a)
    base, _, stems, ids, image_hash = baseline(a, load=False)
    report, _ = candidates(a, checked, stems, image_hash)
    record = json.loads((a.result_dir / 'submission_manifest.json').read_bytes())
    expected = identity(a, base, checked, report, image_hash)
    if historical_package_sha256 is not None:
        expected['code_sha256'] = historical_sources(a.result_dir, historical_package_sha256)
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError('Joint deployment policy or source provenance changed')
    if (json.loads((a.result_dir / 'test_ids.json').read_bytes()) != ids or
            digest(a.result_dir / 'test_ids.json') != record['test_ids_sha256'] or
            digest(a.result_dir / 'results.zip') != record['archive_sha256']):
        raise ValueError('Official IDs or archive bytes differ')
    parsed = check_archive(a.result_dir / 'results.zip', stems)
    if sum(map(len, parsed.values())) != record['boxes']:
        raise ValueError('Archive box count differs')
    return record


def project(a):
    verify(a)
    files = project_sources()
    for name in ('submission_manifest.json', 'test_ids.json'):
        files[name] = (a.result_dir / name).read_bytes()
    files['README.md'] = (f'# {version(a)}\n\n'
        'Frozen F3 twelve raw views + RT raw300 -> class-aware NMS .70 -> '
        'WBF .75/avg with RT weight4 -> top100. pack/verify/project are CPU only. '
        'Supply manifest-pinned checkpoints and official datasets separately. '
        'Train2000 H600 scores are diagnostics, not generalization evidence. '
        'No platform submission.\n').encode()
    files['SHA256.json'] = json.dumps({n: {'bytes': len(b), 'sha256': sha256(b).hexdigest()}
                                      for n, b in files.items()}, indent=2).encode()
    output = a.result_dir / 'project_version.zip'
    staged = output.with_suffix('.partial')
    with ZipFile(staged, 'x', ZIP_DEFLATED) as z:
        for n, b in files.items():
            z.writestr(f'{version(a)}/{n}', b)
    verify_package(staged)
    staged.replace(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('preflight', 'collect', 'pack', 'verify', 'project'))
    p.add_argument('--rt-kind', choices=('1400', 'full'), required=True)
    p.add_argument('--rt-run')
    p.add_argument('--rt-training-exit', dest='training_exit', type=Path,
        default=Path('runs/val/mmd-r7-rtdetr-jobs/job-20261126-101940/train-attempt-1/exit_code.txt'))
    p.add_argument('--rt-cache', type=Path,
        default=Path('runs/val/mmd-r9b-submit/source-20261126-101940/candidate-export'))
    p.add_argument('--config', type=Path, default=Path('mmd_r7_rtdetr_b2_1024_amp.json'))
    p.add_argument('--rt-initial-weights', type=Path, default=Path('weights/pretrained/rtdetr-l.pt'))
    p.add_argument('--train-dataset', type=Path, default=Path('datasets/Train2000'))
    p.add_argument('--dataset', type=Path, default=Path('datasets/Test1000'))
    p.add_argument('--test-zip', type=Path, required=True)
    p.add_argument('--f3-result', type=Path, default=Path('runs/val/mmd-r8-f3/job-20261127-011345/F3'))
    p.add_argument('--old-cache-root', type=Path, default=Path('runs/val/mmd-test1000-candidates-v1/candidates'))
    p.add_argument('--r1-cache-root', type=Path, default=Path('runs/val/mmd-r7-f2/r1-20261125-223518-r1/test/candidates'))
    p.add_argument('--new-cache-root', type=Path, default=Path('runs/val/mmd-r8-f3/e1-20261126-180534/candidates'))
    p.add_argument('--r0-checkpoint', type=Path, default=Path('runs/rgbdt/mmd-r8-e1-R0-full-20261126-180534-train/weights/last.pt'))
    p.add_argument('--b2long-checkpoint', type=Path, default=Path('runs/rgbdt/mmd-r8-e1-B2Long-full-20261126-180534-train/weights/last.pt'))
    p.add_argument('--r1-checkpoint', type=Path, default=Path('runs/rgbdt/mmd-r7-r1-full-20261125-223518-r1-train/weights/last.pt'))
    p.add_argument('--recipe', type=Path, default=Path('mmd_r9b_enhanced.json'))
    p.add_argument('--result-dir', type=Path)
    p.add_argument('--stop-file', type=Path)
    a = p.parse_args()
    if a.rt_kind == 'full' and not a.rt_run:
        p.error('--rt-run required for full')
    if a.rt_kind == '1400':
        a.rt_run = a.rt_run or r9.old.RUN_NAME
    if a.mode in ('pack', 'verify', 'project') and a.result_dir is None:
        p.error('--result-dir required')
    globals()[a.mode](a)
    print(f'R10 joint {a.mode} completed')


if __name__ == '__main__':
    main()
