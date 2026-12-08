"""Linux production assembly of the frozen R45 joint recipes (Codex R45J-P1..P30) into results.zip files.

Reuses the R44 production base (20 frozen streams incl. Full=R34 at slot 19, context additions, all-600 deployment
heads) and appends the R45 components through WBF exactly like research/r45_joint/run.py did on H600 (R45 bank =
score floor .001 then class-NMS .70; WBF IoU .75 avg; make_pool/rerank_pool unchanged). No detector inference, no head
fitting, no parameter choice from Test1000. Modes: --repro VERSION (rebuild a delivered R44 results.zip byte-for-byte
from the same code path with no R45 stream) and --recipes IDS (build results.zip per recipe, validate, hash, register).
"""
import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS', '1')
_S = {}


def _linux_paths():
    """Frozen seals store Windows paths ('research\\r43_production\\common.py'). Normalise separators in the shared
    sha() used by checked(); the digest comparison itself is unchanged."""
    import r38_round8_production_contracts as C
    orig = C.sha
    C.sha = lambda path: orig(Path(str(path).replace('\\', '/')))


_linux_paths()
PRIORITY = ['R45J-P1', 'R45J-P4', 'R45J-P5', 'R45J-P3']
R45_CKPT = {'R45Final': '348aa4ad93ef6cababcab583367060dfc5017ace8be4068b5df5f9a26389dcfe',
            'R45Best': 'dcb79fd7630c4f52d358128f7c11c513bef0b1417dc4cc86407aada23685e6a0'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def fuse_tau(per, weights, tau):
    from postproc_eval import fuse
    if abs(tau - .001) < 1e-12:
        return fuse(per, .75, weights)
    from ensemble_boxes import weighted_boxes_fusion
    from e05_competition_eval import Box
    xy = [[[min(max(float(v), 0.), 1.) for v in b.xyxy] for b in rows] for rows in per]
    boxes, conf, cls = weighted_boxes_fusion(xy, [[b.confidence for b in r] for r in per], [[b.category for b in r] for r in per],
                                             weights=weights, iou_thr=.75, skip_box_thr=float(tau))
    return [Box(int(c), ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), min(float(s), 1.))
            for (x1, y1, x2, y2), s, c in zip(boxes, conf, cls)]


def predict(task):
    stem, key = task
    from research.r44_production.fusion import make_pool, rerank_pool
    from r9_cpu.d2_rt_duplicates_lib import nms
    S = _S
    case, adds, tau, head = S['jobs'][key]
    per, w = list(S['prepared'][stem]), list(S['ww'])
    for name, wt in case['additions'].items():
        per.append(nms(S['native'][name][stem], case['c4_nms'] if name == 'C4' else .7))
        w.append(float(wt))
    for name, wt in adds:
        per.append(S['r45'][name][stem])
        w.append(float(wt))
    fused = fuse_tau(per, w, tau)
    pool, kinds = make_pool(fused, nms(S['native']['C4'][stem], .9), nms(S['native']['Best'][stem], .7), sum(w), case['best_weight'])
    return stem, rerank_pool(pool, S['prepared'][stem][16], S['prepared'][stem][17], kinds, head, case['method'])


def load_base():
    import r15_score as P
    import r29_astra_production as B
    import r32_cross_fusion as F
    from r32_production import base, R29
    from r38_round8_production_contracts import validate_candidate, official, read, checked
    from r38_r39_evaluate import unpack
    from r9_cpu.d2_rt_duplicates_lib import nms
    from research.r43_production.common import validate_export
    from threadpoolctl import threadpool_limits
    # F.runtime() demands Windows + pinned library versions. Keep its code-hash pins, drop the OS/version checks;
    # equivalence on Linux is verified by the byte-for-byte R44 reproduction (--repro).
    for name, h in F.CODE.items():
        checked(ROOT / name, h)
    identity, ids, stems = official()
    old = read(ROOT / 'mmd_r38_round8_production.json')
    native = {}
    for n in ('C3', 'Best', 'Final'):
        _, rows = validate_candidate(n, ROOT / old['test_assets'][n]['path'])
        native[n] = unpack(rows)
    _, rows = validate_export()
    native['C4'] = unpack(rows)
    _, ss, weights, builder, _ = base(R29, B)
    assert ss == stems
    r34 = read(ROOT / 'mmd_r34_production.json')
    banks = {n: P.read_candidate_rows(checked(ROOT / r['path'], r['sha256']), stems) for n, r in r34['cached_sources'].items()}
    rep = read(ROOT / r34['native_cache'] / 'report.json')
    banks['R34'] = P.read_candidate_rows(checked(ROOT / r34['native_cache'] / 'candidates.json.gz', rep['candidate_sha256']), stems)
    ww = [*weights, .5, .5, 4, 4]
    with threadpool_limits(limits=2):
        prepared = {s: [*builder(s), *[nms(banks[n][s], .7) for n in ('R6', 'R7', 'XFinal', 'R34')]] for s in stems}
    return stems, native, ww, prepared


def load_r45(root, stems):
    import r15_score as P
    from r38_r39_evaluate import unpack
    from r9_cpu.d2_rt_duplicates_lib import nms
    out, receipts = {}, {}
    for name, role in (('R45Final', 'Final'), ('R45Best', 'Best')):
        d = Path(root) / role
        rep = json.loads((d / 'report.json').read_text())
        assert rep['split'] == 'Test1000' and rep['images'] == 1000 and rep['image_stems'] == stems, name
        assert rep['checkpoint_sha256'] == R45_CKPT[name] and rep['exit_code'] == 0 and rep['labels_read'] is False, name
        assert sha(d / 'candidates.json.gz') == rep['candidate_sha256'], name
        raw = unpack(P.read(d / 'candidates.json.gz'))
        out[name] = {s: nms([b for b in raw[s] if b.confidence >= .001], .7) for s in stems}
        receipts[name] = dict(candidate_sha256=rep['candidate_sha256'], checkpoint_sha256=rep['checkpoint_sha256'],
                              report_sha256=sha(d / 'report.json'))
    return out, receipts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--repro')
    ap.add_argument('--recipes', default=','.join(PRIORITY))
    ap.add_argument('--r45-root', type=Path)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    import joblib
    from r38_round8_production_contracts import read, checked
    from research.r44_production.common import RECIPE, cases
    from make_results_zip import write_archive
    from r24_data import write_predictions
    from r32_cross_package import results_audit
    from r32_production import text

    a.out.mkdir(parents=True, exist_ok=True)
    stems, native, ww, prepared = load_base()
    _S.update(native=native, ww=ww, prepared=prepared, r45={}, jobs={})
    print(f'base loaded {time.time() - t0:.0f}s', flush=True)
    rcases = cases(read(RECIPE))
    pbase = json.loads((ROOT / 'runs/ops/r45-production-20261207/inputs/production_base.json').read_text())
    heads = {}

    def head(version):
        h = pbase['versions'][version]['head']
        if version not in heads:
            heads[version] = joblib.load(checked(ROOT / h['path'], h['sha256']))
            assert heads[version].n_features_in_ == h['n_features']
        return heads[version]

    def run(key, version, adds, tau):
        _S['jobs'][key] = (rcases[version], adds, tau, head(version))
        ctx = mp.get_context('fork')
        with ctx.Pool(a.workers, initializer=lambda: __import__('threadpoolctl').threadpool_limits(limits=1)) as pool:
            return dict(pool.map(predict, [(s, key) for s in stems], chunksize=16))

    if a.repro:
        v = a.repro
        bank = run('repro', v, [], .001)
        zp = a.out / f'repro-{v}.zip'
        write_archive(bank, zp)
        ref = ROOT / f'runs/ops/r44-production/delivery/{v}/results.zip'
        with ZipFile(zp) as x, ZipFile(ref) as y:
            same = set(x.namelist()) == set(y.namelist()) and all(x.read(n) == y.read(n) for n in x.namelist())
        rec = dict(version=v, reproduced_byte_identical=same, repro_sha256=sha(zp), reference_sha256=sha(ref), seconds=time.time() - t0)
        (a.out / f'repro-{v}.json').write_text(json.dumps(rec, indent=2))
        print(json.dumps(rec), flush=True)
        sys.exit(0 if same else 3)

    plan = json.loads((ROOT / 'runs/ops/r45-production-20261207/inputs/production-recipes.json').read_text())
    by_id = {c['id']: c for c in plan['candidates']}
    r45, r45_receipts = load_r45(a.r45_root, stems)
    _S['r45'] = r45
    registry_path = a.out / 'registry.json'
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    for rid in a.recipes.split(','):
        c = by_id[rid]
        r = c['recipe']
        need = {n for n, _ in r['adds']} | ({r['replace_final']} if r.get('replace_final') else set())
        if not need <= set(R45_CKPT):
            registry[rid] = dict(status='pending-components', missing=sorted(need - set(R45_CKPT)))
            print(rid, 'pending: needs Test1000 caches for', sorted(need - set(R45_CKPT)), flush=True)
            continue
        if rid in registry and registry[rid].get('status') == 'delivered':
            continue
        t1 = time.time()
        bank = run(rid, c['base_version'], [tuple(x) for x in r['adds']], float(r['tau']))
        d = a.out / rid
        d.mkdir(exist_ok=True)
        write_archive(bank, d / 'results.zip')
        audit = results_audit(d / 'results.zip', stems)
        with ZipFile(d / 'results.zip') as z:
            assert all(z.read(s + '.txt') == text(bank[s]) for s in stems)
        write_predictions(d / 'fused_predictions.json.gz', bank)
        h = pbase['versions'][c['base_version']]['head']
        entry = dict(status='delivered', id=rid, priority=c['priority'], base_version=c['base_version'], arm=c['diagnostic_arm'],
                     recipe=r, h600_mAP50_95=c['h600_metrics']['mAP50-95'], results_sha256=sha(d / 'results.zip'),
                     results_bytes=(d / 'results.zip').stat().st_size, prediction_sha256=sha(d / 'fused_predictions.json.gz'),
                     head=h, full_parent=pbase['full_parent'], r45_candidates=r45_receipts, recipes_sha256=sha(ROOT / 'runs/ops/r45-production-20261207/inputs/production-recipes.json'),
                     detector_forwards_in_this_stage=0, test_parameter_selection=False, seconds=time.time() - t1, **audit)
        (d / 'manifest.json').write_text(json.dumps(entry, indent=2))
        registry[rid] = entry
        registry_path.write_text(json.dumps(registry, indent=2))
        print(rid, 'DELIVERED', entry['results_sha256'][:16], audit['boxes'], 'boxes', f'{entry["seconds"]:.0f}s', flush=True)
    registry_path.write_text(json.dumps(registry, indent=2))


if __name__ == '__main__':
    main()
