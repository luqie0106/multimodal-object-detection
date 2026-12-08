"""Frozen Test1000 candidate-only Cross recipes. Run from the Windows project root.

fuse_test(arm, *, r6, r7, xfinal=None, head=None, expected=None) -> {stem: list[Box]}.
fuse_many(arms, ...) -> {arm: {stem: list[Box]}}; shares V12, NMS and deployment head.
r6/r7 are admitted *raw* official true-IR Test exports, never H600 or prior fusion.
See docs/evidence/r32_cross/fusion.md for the API, CLI, exact identities and replay.
"""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
from zipfile import ZipFile

from r32_production import R29, R31_HEAD, ROOT, STATIC, base, checked, require, text

WITH_X = 'cross-x-realcredit'
D = 'cross-realcredit'
FIXED = 'codex-cross'
ARMS = (WITH_X, D, FIXED)
X_TEST = '4d3cb4ff6660f218a73ea85d5460ad5f5e618bf447abe16aae44d7e7fcf0384b'
DEFAULT_X = ROOT/'runs/ops/r32-production/v14-v15-01/cache/XFinal/candidates.json.gz'
DEFAULT_HEAD = ROOT/'runs/research/mmd-r31-astra/models/RealCredit-full.joblib'
VERSIONS = {'ensemble-boxes':'1.0.11', 'numpy':'1.26.4', 'scikit-learn':'1.7.2', 'joblib':'1.6.0'}
CODE = {**STATIC,
        'r32_production.py':'84547be22435bba30e77f63ce42b0b8e0daf2b6983818ed5ec7673a0feb4d4cf',
        'r32_astra.py':'9b961b1baf3587938e347ba207092da2949ba4a7756556a63b37a682c0e17e96',
        'r32_astra_config.json':'60d1440370e1a731026a31f023721d3ecbfdd58f9a24372d0f161d1c8aa134b0',
        'r29_astra_core.py':'01021fd265422dcc1aca2bf9662ff23842ce5b24a24e49be8daa1d1a5c441b45',
        'r9_cpu/d2_rt_duplicates_lib.py':'57a903a5451e3ab2c4992ed86dc4ed98b4dfe59ee84e1b32a9da1ac82528c394',
        'r9_cpu/util.py':'5bfadeed3aa9f94b0005b3cc026cba26840b723330c09bcccc5c044e73a92208',
        'r15_score.py':'c150e6c4d1379583a24d1d31ef35de4029605fa7b60b32c053742d1f332dfc8f',
        'r24_data.py':'b16d5d008a05c2f172d4bdeaa12282d47b48c64f65190dec18485d53734fff68',
        'e05_competition_eval.py':'22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2',
        'e06_inference_eval.py':'a7d485b16c2163cd5218d2871c2ac798def4c167dbb41a2e6421f9f111502519',
        'postproc_eval.py':'cdb6f6eef11ee59e5a4c010347c018ad7e7bd2529c7c76c9a3803f559675d702'}


def runtime():
    require(__debug__ and os.name == 'nt' and Path.cwd().resolve() == ROOT,
            'Run with assertions enabled in the original Windows fusion environment, project root')
    for name, h in CODE.items(): checked(ROOT/name, h)
    for name, v in VERSIONS.items(): require(version(name) == v, 'Wrong fusion environment: '+name)


def load_full(path):
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    # Check *before* deserializing. Neither an OOF fold nor a same-shape LocalCredit is admissible.
    model = joblib.load(checked(path, R31_HEAD))
    require(type(model) is HistGradientBoostingRegressor and model.n_features_in_ == 32,
            'Expected original R31 32-feature full head')
    return model


def proposals(per, weights, n6, n7, nx=None):
    """Ordered, untruncated V12 per-image streams followed by already-NMS70 native streams."""
    from postproc_eval import fuse
    require(len(per) == len(weights) == 16 and sum(weights) == 15.5, 'Expected V12 untruncated streams')
    tail, ww = ([n6, n7], [.5, .5]) if nx is None else ([n6, n7, nx], [.5, .5, 4])
    return fuse([*per, *tail], .75, [*weights, *ww])


def credited(fused, n6, n7, model):
    from r32_astra import pretop, features, rerank
    rows = pretop(fused)
    if not rows: return []
    return rerank(rows, model.predict(features(rows, n6, n7)))


def image_arms(arms, per, weights, raw6, raw7, rawx, model):
    from r9_cpu.d2_rt_duplicates_lib import nms
    from postproc_eval import submit
    n6, n7 = nms(raw6, .7), nms(raw7, .7)
    out = {}
    if FIXED in arms or D in arms:
        cross = proposals(per, weights, n6, n7)
        if FIXED in arms: out[FIXED] = submit(cross, 0)
        if D in arms: out[D] = credited(cross, n6, n7, model)
    if WITH_X in arms:
        crossx = proposals(per, weights, n6, n7, nms(rawx, .7))
        out[WITH_X] = credited(crossx, n6, n7, model)
    return out


def fuse_many(arms, *, r6, r7, xfinal=None, head=None, expected=None):
    """Load sealed banks once. Caller is responsible for admitting the two route exports.

    Optional expected={'R6': digest, 'R7': digest} binds those admitted bytes to their roles.
    The published XFinal, R31 full head, V12 inputs and all 1,000 V12 TXT witnesses are pinned here.
    Reads candidate rows/metadata only. No image reads, detector calls or labels.
    """
    from r15_score import read_candidate_rows, sha
    arms = tuple(arms)
    require(arms and len(set(arms)) == len(arms) and set(arms) <= set(ARMS), 'Select distinct frozen arms')
    require(xfinal is None or WITH_X in arms, 'Only cross-x-realcredit uses XFinal')
    require(head is None or set(arms) != {FIXED}, 'Fixed Codex Cross has no head')
    runtime()
    import r29_astra_production as P
    from postproc_eval import fuse, submit
    from threadpoolctl import threadpool_limits
    rr = {'R6':r6, 'R7':r7}
    if expected is None: expected = {k:sha(p) for k,p in rr.items()}
    require(set(expected) == set(rr) and expected['R6'] != expected['R7'], 'Need distinct admitted R6/R7 banks')
    for k,p in rr.items(): checked(p, expected[k])
    model = load_full(DEFAULT_HEAD if head is None else head) if set(arms) != {FIXED} else None
    if WITH_X in arms: rr['XFinal'] = checked(DEFAULT_X if xfinal is None else xfinal, X_TEST)
    _, stems, weights, streams, _ = base(R29, P)
    banks = {k:read_candidate_rows(p, stems) for k,p in rr.items()}
    result = {a:{} for a in arms}
    with ZipFile(R29/'V12/results.zip') as z, threadpool_limits(limits=2):
        for s in stems:
            per = streams(s)
            require(text(submit(fuse(per, .75, weights), 0)) == z.read(s+'.txt'), 'V12 replay differs: '+s)
            rows = image_arms(arms, per, weights, banks['R6'][s], banks['R7'][s],
                              banks['XFinal'][s] if WITH_X in arms else None, model)
            for a in arms: result[a][s] = rows[a]
    return result


def fuse_test(arm, *, r6, r7, xfinal=None, head=None, expected=None):
    return fuse_many([arm], r6=r6, r7=r7, xfinal=xfinal, head=head, expected=expected)[arm]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=ARMS, required=True)
    for k in ('r6','r7'):
        p.add_argument('--'+k, type=Path, required=True); p.add_argument('--'+k+'-sha256', required=True)
    p.add_argument('--xfinal', type=Path); p.add_argument('--head', type=Path)
    p.add_argument('--out', type=Path, required=True, help='fresh fused candidate .json.gz; no ZIP or submission')
    args = p.parse_args()
    require(args.out.name.endswith('.json.gz') and not args.out.exists(), 'Choose a fresh .json.gz output')
    rows = fuse_test(args.arm, r6=args.r6, r7=args.r7, xfinal=args.xfinal, head=args.head,
                     expected={'R6':args.r6_sha256, 'R7':args.r7_sha256})
    from r24_data import prediction_bytes
    payload = prediction_bytes(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('xb') as f: f.write(payload)


if __name__ == '__main__': main()
