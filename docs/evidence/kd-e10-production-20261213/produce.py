"""Historical model revival: four paired P13-swap3 competition arms. Use tx project root and its R45 production environment."""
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
    prior = registry['P13+ECDet2']
    head = prior['head']
    model = joblib.load(checked(root / head['path'], head['sha256']))
    assert case['method'] == 'TransferExpanded' and model.n_features_in_ == 32 and case['c4_nms'] == .7
    full_rc = {}
    for name, sha in plan['full_ema_checkpoint_sha256'].items():
        report = full / name / 'report.json'
        rep = read(report)
        assert rep['split'] == 'Test1000' and rep['images'] == 1000 and rep['exit_code'] == 0, name
        assert rep['checkpoint_sha256'] == sha and rep['labels_read'] is False and rep['ema_used'] is True, name
        full_rc[name] = dict(report_sha256=P.sha(report), candidate_sha256=rep['candidate_sha256'], checkpoint_sha256=sha)

    stems, native, weights, base = P.load_base()
    streams, r45_rc = P.load_r45(root / 'runs/ops/r45-test1000-20261207/full-01', stems)
    assert all(r['candidate_sha256'] == prior['r45_candidates'][n]['candidate_sha256'] for n, r in r45_rc.items())
    assert list(weights) == prior['members']['base_weights']
    assert case['additions'] == prior['members']['context_additions']
    job = prior['job']
    assert job['version'] == 'V38' and not job['replace_c3'] and job['tau'] == .001
    assert job['family'] == [['ECDet',2]] and (weights[14],case['additions']['C4']) == (4,4)
    c4 = load_bank(full/'C4Full',full_rc['C4Full']['candidate_sha256'],stems)
    rf = load_bank(full/'RFFull',full_rc['RFFull']['candidate_sha256'],stems)
    streams['ECDetFull'] = stream(load_bank(full/'ECDetFull',full_rc['ECDetFull']['candidate_sha256'],stems),stems)
    swapped = {s: [*base[s][:14], nms(rf[s], .7), *base[s][15:]] for s in stems}
    P._S.update(native={**native,'C4':c4},ww=weights,prepared=swapped,r45=streams,jobs={})
    parent_adds = job['r45'] + [['ECDetFull',2]]
    P._S['jobs']['parent'] = (case,parent_adds,job['tau'],model)
    with ZipFile(checked(root/plan['parent_directory']/'results.zip',plan['parent_results_sha256'])) as z:
        assert all(z.read(s+'.txt') == text(P.predict((s,'parent'))[1]) for s in stems[::50])
    print('P13-swap3 20/20 reference TXT matched',time.monotonic()-start)
    identity=P.sha(root/'runs/data/mmd-test1000-identity/identity.json')
    for arm in plan['arms']:
        key, label = arm['id'], arm['extra']
        dest=out/key
        if (dest/'manifest.json').exists():
            checked(dest/'results.zip',read(dest/'manifest.json')['results_sha256'])
            continue
        extra=plan['extra'][label]
        folder=root/extra['folder']
        if label in ('kd','ordinary'):
            deadline=time.monotonic()+900
            marker=out.parent/(label+'.exit_code')
            while not marker.exists() and time.monotonic()<deadline:
                time.sleep(3)
            assert marker.read_text().strip()=='0'
        rep=read(folder/'report.json')
        assert rep['identity_sha256']==identity and rep['final_ema_sha256']==extra['ema']
        assert rep['exit_code']==0 and rep['labels_read'] is False and rep['split']=='Test1000'
        assert rep['candidate_contract']['precision']=='FP32' and not rep['candidate_contract']['nms']
        if 'candidate' in extra:
            assert rep['candidate_sha256']==extra['candidate']
        extra_rc=dict(label=label,final_ema_sha256=extra['ema'],candidate_sha256=rep['candidate_sha256'],
                      images=rep['images'],rows=sum(rep['emitted_rows'].values()),identity_sha256=identity,
                      report_sha256=P.sha(folder/'report.json'),source_sha256=rep['source_sha256'],
                      contract=rep['candidate_contract'],ema_updates=rep['ema_updates'],
                      new_forward=label in ('kd','ordinary'),seconds=rep['seconds'],
                      peak_cuda_allocated_mib=rep['peak_cuda_allocated_mib'])
        dest.mkdir(parents=True)
        t0=time.monotonic()
        streams[label]=stream(load_bank(folder,rep['candidate_sha256'],stems),stems)
        adds=parent_adds+[[label,arm['weight']]]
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
                       parent_results_sha256=plan['parent_results_sha256'], extra_input=extra_rc, reference_txt_checks=20,
                       reference_txt_interval=50, head=head, base_weights=weights, context_weights=case['additions'],
                       rf_slot14='RFFull' if arm['mode'] == 'swap' else 'F', r34_slot19='R34',
                       c4_wbf_and_native='C4Full' if arm['mode'] == 'swap' else 'C4',
                       streams_after_context=adds, audit=audit, results_sha256=P.sha(path), results_bytes=path.stat().st_size,
                       prediction_sha256=P.sha(cache), directory=str(dest.relative_to(root)), submitted=False, score=None,
                       elapsed_seconds=time.monotonic() - t0, total_seconds=time.monotonic() - start,
                       peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, exit_code=0)
        save(dest / 'manifest.json', receipt)
        del streams[label]
        print(key, receipt['results_sha256'], receipt['elapsed_seconds'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Python verification assertions must be enabled')
    with threadpool_limits(limits=1):
        main()
