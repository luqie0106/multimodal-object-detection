"""One fixed P2-add3 1.5x-weight comparison. Use tx project root and its R45 production environment."""
import os
import resource
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import joblib
from threadpoolctl import threadpool_limits

root = Path.cwd()
sys.path.insert(0, str(root))
from research.r45_production import produce as P  # Linux normalization for the sealed Windows-era inputs
from research.r44_production.common import cases, RECIPE
from r38_round8_production_contracts import checked, read, save
from r38_r39_evaluate import unpack
from r9_cpu.d2_rt_duplicates_lib import nms
from r32_production import text
from r24_data import write_predictions
from r32_cross_package import results_audit
from make_results_zip import write_archive

here = Path(__file__).resolve().parent
plan_file = here / 'frozen-plan.json'
plan = read(plan_file)
past = root / plan['historical_directory']
full = root / plan['full_directory']
out = here.parent / 'delivery'
case = cases(read(RECIPE))['V38']


def load_bank(folder, sha, stems):
    rows = unpack(read(checked(folder / 'candidates.json.gz', sha)))
    assert set(rows) == set(stems) and len(rows) == 1000, folder
    return rows


def stream(raw, stems):
    return {s: nms([b for b in raw[s] if b.confidence >= .001], .7) for s in stems}


def main():
    start = time.monotonic()
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    checked(past / 'run/frozen-plan.json', plan['historical_plan_sha256'])
    registry = read(checked(past / 'run/registry.json', plan['historical_registry_sha256']))
    prior = registry['P2+ECDet2']
    prev = plan['previous_add']
    head = prior['head']
    model = joblib.load(checked(root / head['path'], head['sha256']))
    assert case['method'] == 'TransferExpanded' and model.n_features_in_ == 32 and case['c4_nms'] == .7
    full_rc = {}
    for name, sha in plan['full_ema_checkpoint_sha256'].items():
        report = full / name / 'report.json'
        rep = read(report)
        assert rep['split'] == 'Test1000' and rep['images'] == 1000 and rep['exit_code'] == 0, name
        assert rep['checkpoint_sha256'] == sha and rep['labels_read'] is False and rep['ema_used'] is True, name
        assert rep['candidate_sha256'] == prev['full_candidate_sha256'][name], name
        full_rc[name] = dict(report_sha256=P.sha(report), candidate_sha256=rep['candidate_sha256'], checkpoint_sha256=sha)

    stems, native, weights, base = P.load_base()
    streams, r45_rc = P.load_r45(root / 'runs/ops/r45-test1000-20261207/full-01', stems)
    assert all(r['candidate_sha256'] == prior['r45_candidates'][n]['candidate_sha256'] for n, r in r45_rc.items())
    streams['ECDet'] = stream(load_bank(past / 'export-01', prior['ecdet']['candidate_sha256'], stems), stems)
    P._S.update(native=native, ww=weights, prepared=base, r45=streams, jobs={})
    for key, sha in plan['historical_results_sha256'].items():
        r = registry[key]
        assert head == r['head'] and list(weights) == r['members']['base_weights']
        assert case['additions'] == r['members']['context_additions'] and r['results_sha256'] == sha
        job = r['job']
        assert job['version'] == 'V38' and not job['replace_c3'] and job['tau'] == .001
        P._S['jobs'][key] = (case, job['r45'] + job['family'], job['tau'], model)
        # Same historical Linux assets. Compare a fixed sample of TXT bytes, never ZIP timestamps.
        with ZipFile(checked(past / 'run' / key / 'results.zip', sha)) as z:
            assert all(z.read(s + '.txt') == text(P.predict((s, key))[1]) for s in stems[::50]), key
        print(key, '20/20 TXT replay matched')

    for name, rec in full_rc.items():
        raw = load_bank(full / name, rec['candidate_sha256'], stems)
        streams[name] = stream(raw, stems)
    del raw
    P._S['jobs']['prior-add'] = (case, prev['streams_after_context'], prior['job']['tau'], model)
    with ZipFile(checked(root / prev['directory'] / 'results.zip', prev['results_sha256'])) as z:
        assert all(z.read(s + '.txt') == text(P.predict((s, 'prior-add'))[1]) for s in stems[::50])
    print('P2-add3 20/20 TXT replay matched')
    print('Ready', time.monotonic() - start)
    for arm in plan['arms']:
        key, ref = arm['id'], arm['reference']
        dest = out / key
        dest.mkdir(parents=True)
        t0 = time.monotonic()
        job = registry[ref]['job']
        adds = job['r45'] + job['family']
        assert arm['mode'] == 'append' and adds == prev['streams_after_context'][:3]
        assert plan['full_weights_order'] == [[k, w * 1.5] for k, w in prev['streams_after_context'][3:]]
        adds = adds + plan['full_weights_order']
        total = sum(weights) + sum(case['additions'].values()) + sum(w for _, w in adds)
        assert total == arm['total_weight']
        P._S['jobs'][key] = (case, adds, job['tau'], model)
        bank = dict(P.predict((s, key)) for s in stems)
        path = dest / 'results.zip'
        write_archive(bank, path)
        audit = results_audit(path, stems)
        with ZipFile(path) as z:
            assert len(z.namelist()) == 1000 and all(z.read(s + '.txt') == text(bank[s]) for s in stems)
        cache = dest / 'fused_predictions.json.gz'
        write_predictions(cache, bank)
        receipt = dict(arm=arm, plan_sha256=P.sha(plan_file), source_sha256=P.sha(__file__), full_inputs=full_rc,
                       historical_results_sha256=plan['historical_results_sha256'][ref], reference_txt_checks=20,
                       reference_txt_interval=50, head=head, base_weights=weights, context_weights=case['additions'],
                       previous_add_sha256=prev['results_sha256'], previous_add_txt_checks=20,
                       rf_slot14='F', r34_slot19='R34', c4_wbf_and_native='C4', c4_and_best_native_scale=4/total,
                       streams_after_context=adds, audit=audit, results_sha256=P.sha(path), results_bytes=path.stat().st_size,
                       prediction_sha256=P.sha(cache), directory=str(dest.relative_to(root)), submitted=False, score=None,
                       elapsed_seconds=time.monotonic() - t0, total_seconds=time.monotonic() - start,
                       peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, exit_code=0)
        save(dest / 'manifest.json', receipt)
        print(key, receipt['results_sha256'], receipt['elapsed_seconds'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Python verification assertions must be enabled')
    with threadpool_limits(limits=1):
        main()
