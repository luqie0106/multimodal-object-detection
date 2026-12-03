"""Execute only frozen R34 Test1000 CPU fusion and package paired submissions."""
import argparse
import ast
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time
from zipfile import ZipFile

from r32_production import ROOT, R29, base, checked, require, sha, read, text
from r34_test_export import load_freeze

V16_PROJECT = 'e07cc97d7af53fa286b5425719a58211619d4d2eaaf0ea3c4ee339aacc03fd0a'
V16_RESULT = 'c7edb120b20e073ddf711beb821fddd668fde24b49a666bc78e212123120160d'
V16 = ROOT / 'runs/ops/r32-cross/v16-v17/delivery/V16'


def encoded(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode()


def project_files(freeze_path, f, native_report):
    from r4b_submission import verify_package
    project = checked(V16 / 'project_version.zip', V16_PROJECT)
    require(verify_package(project)[0] == 'V16', 'Wrong historical project')
    stale = {'SHA256.json', 'submission_manifest.json', 'README.md', 'freeze.json', 'asset_manifest.json'}
    with ZipFile(project) as z:
        files = {n[4:]: z.read(n) for n in z.namelist() if n[4:] not in stale}
        for n in stale:
            files['provenance/V16/' + n] = z.read('V16/' + n)
    # Preserve historical source bytes, add the explicit new runtime dependency closure.
    endpoint = read(ROOT / 'runs/ops/r34-x-full/endpoint/report.json')
    for name, digest in endpoint['identity']['sources'].items():
        checked(ROOT / name, digest)
    pending = [*f['code'], *endpoint['identity']['sources']]; visited = set()
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name); data = (ROOT / name).read_bytes()
        require(name not in files or files[name] == data, 'Historical source collision: ' + name)
        files[name] = data
        if name.endswith('.py'):
            for node in ast.walk(ast.parse(data)):
                modules = [x.name for x in node.names] if isinstance(node, ast.Import) else ([node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 else [])
                for mod in filter(None, modules):
                    dep = mod.replace('.', '/') + '.py'
                    if (ROOT / dep).is_file():
                        pending.append(dep)
    from r7_f2_code_package import check_local_dependencies
    check_local_dependencies(files)
    files['mmd_r34_production.json'] = freeze_path.read_bytes()
    files['sources/R34/report.json'] = native_report.read_bytes()
    for name in ('complete.json', 'effective_config.yml', 'provenance.json', 'epoch-100.json'):
        files['sources/R34/train/' + name] = (ROOT / 'runs/ops/r34-x-full/train' / name).read_bytes()
    files['sources/R34/h600-report.json'] = (ROOT / 'runs/ops/r34-x-full/endpoint/report.json').read_bytes()
    files['sources/R34/study.json'] = checked(Path(f['study']['path']), f['study']['sha256']).read_bytes()
    files['sources/R34/anchor-study.json'] = checked(Path(f['anchor_study']['path']), f['anchor_study']['sha256']).read_bytes()
    for name in ('mmd_r28_deimv2_x.json', 'mmd_r28_deimv2_x_b1.json', 'r32_cross_recipe.json'):
        files[name] = (ROOT / name).read_bytes()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', required=True, type=Path)
    parser.add_argument('--sha256', required=True)
    args = parser.parse_args()
    f = load_freeze(args.freeze, args.sha256)
    import r15_score as P
    P.configure_cpu_environment()
    import r32_cross_fusion as F
    import r29_astra_production as B
    from r34_production_fusion import ARMS, predict, streams
    from r34_anchor import anchor_union
    from postproc_eval import submit
    from r38_r39_credit import credited
    from r9_cpu.d2_rt_duplicates_lib import nms
    from r24_data import save, write_predictions
    from r32_cross_package import results_audit
    from r4b_submission import verify_package
    from make_results_zip import write_archive
    from threadpoolctl import threadpool_limits
    import psutil

    start = time.monotonic(); psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    F.runtime()
    require(set(v['arm'] for v in f['versions'].values()) <= set(ARMS) | {'single', 'anchor'}, 'Unknown frozen arm')
    out = Path(f['delivery_root']); out.mkdir(parents=True, exist_ok=False)
    ids, stems, weights, base_streams, base_manifest = base(R29, B)
    head = F.load_full(F.DEFAULT_HEAD)
    banks = {name: P.read_candidate_rows(checked(ROOT / r['path'], r['sha256']), stems)
             for name, r in f['cached_sources'].items()}
    native = Path(f['native_cache']); rep = read(native / 'report.json')
    require(rep['protocol'] == 'mmd-r34-test-native-v1' and rep['split'] == 'Test1000' and
            rep['freeze_sha256'] == args.sha256 and rep['checkpoint_sha256'] == f['model']['checkpoint_sha256'] and
            rep['image_stems'] == stems and rep['images'] == 1000, 'Native Test cache identity differs')
    banks['R34'] = P.read_candidate_rows(checked(native / 'candidates.json.gz', rep['candidate_sha256']), stems)
    outputs = {v: {} for v in f['versions']}
    checked(V16 / 'results.zip', V16_RESULT)
    with ZipFile(V16 / 'results.zip') as previous, threadpool_limits(limits=2):
        for s in stems:
            per = base_streams(s)
            new = {k: nms(b[s], .7) for k, b in banks.items()}
            per = [*per, new['R6'], new['R7'], new['XFinal']]
            ww = [*weights, .5, .5, 4]
            # Existing frozen production bytes are the runtime migration check.
            v16 = credited(F.proposals(per[:16], weights, new['R6'], new['R7'], new['XFinal']), new['R6'], new['R7'], head)
            require(text(v16) == previous.read(s + '.txt'), 'V16 production replay differs: ' + s)
            for v, case in f['versions'].items():
                if case['arm'] == 'single':
                    outputs[v][s] = submit(banks['R34'][s], 0)
                    continue
                if case['arm'] == 'anchor':
                    outputs[v][s] = anchor_union(banks['R34'][s], v16)
                    continue
                members, w = streams(per, ww, new['R34'], case['arm'])
                require(w == case['weights'] and len(members) == len(case['members']), 'Frozen member contract differs')
                outputs[v][s] = predict(per, ww, new['R34'], case['arm'], head)
    files = project_files(args.freeze, f, native / 'report.json')
    validations = {}
    for v, rows in outputs.items():
        stage = out / (v + '.partial'); stage.mkdir()
        write_predictions(stage / 'fused_predictions.json.gz', rows)
        write_archive(rows, stage / 'results.zip')
        audit = results_audit(stage / 'results.zip', stems)
        # Wire-byte binding to computed outputs, no second fusion or detector call.
        with ZipFile(stage / 'results.zip') as z:
            require(all(z.read(s + '.txt') == text(rows[s]) for s in stems), 'Packed output differs')
        manifest = dict(schema='mmd-r34-submission-v1', version=v, recipe=f['versions'][v],
            freeze_sha256=args.sha256, candidate_sha256=rep['candidate_sha256'],
            checkpoint_sha256=rep['checkpoint_sha256'], cached_sources=f['cached_sources'],
            full_head_sha256=None if f['versions'][v]['arm'] == 'single' else f['postprocessing']['head_sha256'],
            v16_replay_images=1000, archive_sha256=sha(stage / 'results.zip'),
            prediction_sha256=sha(stage / 'fused_predictions.json.gz'), manual_submission_only=True,
            **audit)
        package = dict(files)
        package['submission_manifest.json'] = encoded(manifest)
        package['README.md'] = (f'# {v}: R34 {f["versions"][v]["arm"]}\n\n' +
            'Production is frozen by mmd_r34_production.json; its per-version recipe is authoritative. '+
            'R34 is fixed Train2000 Final100 EMA, RGB1024 FP32, native top300. '+
            'V19-V21 use NMS70 and RealCredit fusion; V22 uses raw cutoff/top100 with no NMS or learned head; '+
            'V23 keeps NMS70 Full coordinates/scores and adds only same-class IoU<.50 V16 fallback boxes at half score, then cutoff/top100. '+
            'V16 reuses authenticated native banks and full four-window W, with R6/R7 witnesses and original full RealCredit.\n\n'+
            'All R34 H600 evidence is training-internal; it is not an independent validation gain. '+
            'Restore external weights, candidate caches, official data and recorded environments for replay. '+
            'Run r34_test_export.py then r34_production.py with --freeze and its --sha256, via run_mmd_r34_delivery.ps1. '+
            'Only the team captain uploads results.zip and this paired project_version.zip.\n').encode()
        package['SHA256.json'] = encoded({n: dict(bytes=len(b), sha256=sha256(b).hexdigest()) for n, b in package.items()})
        B.write_project(stage / 'project_version.zip', v, package)
        require(verify_package(stage / 'project_version.zip') == (v, len(package)), 'Project manifest differs')
        validation = dict(version=v, exit_code=0, **audit, results_sha256=sha(stage / 'results.zip'),
                          results_bytes=(stage / 'results.zip').stat().st_size,
                          project_sha256=sha(stage / 'project_version.zip'), project_bytes=(stage / 'project_version.zip').stat().st_size,
                          project_files=len(package), native_cache_shared=True, freeze_sha256=args.sha256)
        save(stage / 'submission_manifest.json', manifest); save(stage / 'final_validation.json', validation)
        stage.rename(out / v); validations[v] = validation
    save(out / 'complete.json', dict(versions=validations, freeze_sha256=args.sha256, v16_replay_images=1000,
         completed_utc=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic() - start, exit_code=0))
    print(out / 'complete.json')


if __name__ == '__main__':
    main()
