"""Run from MMD root: CUDA_VISIBLE_DEVICES='' <G1 python> replay.py proxy|produce OUTPUT."""
import hashlib, os, resource, sys, time
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
start, cpu = time.monotonic(), time.process_time()
root = Path.cwd()
g1 = root/'runs/research/sam-geometry-20261212'
sys.path[:0] = [str(g1/'src/research/sam_geometry_20261212'),
                str(g1/'strength-47bb080/research/sam_geometry_20261212'), str(root)]
import numpy as np
import common as C
from production_strength import interpolate
import r15_score as P
import r38_r39_evaluate as E
from r32_production import text

plan = Path(__file__).with_name('frozen.json')
p = P.read(plan)
assert C.sha(C.__file__) == p['g1_common_sha256'] and os.environ['CUDA_VISIBLE_DEVICES'] == ''
protocol = C.load_protocol()
keys = ['mAP50-95','AP50','AP75','AP90','AP95']


def replay(orig, dims, cache, name, reference):
    result, digest = {}, hashlib.sha256()
    count = Counter()
    for s, boxes in orig.items():
        ev = C.read_evidence(cache, s, {name:orig}, dims[s])[name]
        digest.update(bytes.fromhex(C.sha(C.evidence_path(cache, s))))
        # Geometry is the parent SAM33 output; original prompts alone index the cache.
        old = interpolate(boxes,ev,dims[s],protocol['strategies']['S2'],33)
        assert text(old) == reference(s)
        q = C.iou_pairs(ev['prompt'],ev['sam'])
        empty = ev['area']==0
        q[empty] = 1.
        assert np.isfinite(q).all()
        count['empty'] += int(empty.sum())
        count['boxes'] += len(old)
        new = []
        for b, agreement in zip(old,q):
            v = b.confidence
            u = v - .20 * max(v-.001,0) * (1-float(np.clip(agreement,0,1)))
            count['changed_score_txt'] += f'{v:.8f}' != f'{u:.8f}'
            new.append(C.Box(b.category,b.xywh,u))
        result[s] = sorted(new,key=lambda b: -b.confidence)
        count['images_reordered'] += result[s]!=new
    return result, digest.hexdigest(), dict(count)


def proxy():
    prior = P.read(p['h600_prior'])
    sp, stems, _, dims, _, fold = C.h600(root,protocol)
    gt = C.truth(root,sp,stems)
    out = {}
    for name,d in p['h600_control_sha256'].items():
        orig = C.load_source(root,protocol['sources'][name],stems)
        ref = prior['pools'][name]['33']
        assert C.sha(ref['path']) == d
        before = E.unpack(P.read(ref['path']))
        after,h,n = replay(orig,dims,g1/'evidence',name,lambda s:text(before[s]))
        a,b = E.metrics(gt,before), E.metrics(gt,after)
        assert {k:a[k] for k in keys} == ref['metrics']
        deltas = []
        for i in range(5):
            ss = [s for s in stems if fold[s]==i]
            base, changed = [E.metrics({s:gt[s] for s in ss},{s:bank[s] for s in ss}) for bank in (before,after)]
            deltas.append(100*(changed[keys[0]]-base[keys[0]]))
        out[name] = dict(cache_hash=h, counts=n, control={k:a[k] for k in keys},
            candidate={k:b[k] for k in keys},delta_pp={k:100*(b[k]-a[k]) for k in keys},
            fold_map_delta_pp=deltas, class_map_delta_pp={k:100*(v['AP50-95']-a['per_class'][k]['AP50-95']) for k,v in b['per_class'].items()})
    return {'pools':out,'scope':'H600 no-Full, exploratory and not an independent validation of the production pool.'}


def produce(output):
    from r32_cross_package import results_audit
    from make_results_zip import write_archive
    assert C.sha(p['baseline_zip'])==p['baseline_sha256'] and C.sha(p['prompt_bank'])==p['prompt_sha256']
    orig = E.unpack(P.read(p['prompt_bank']))
    dims = P.read('runs/production/full-inference-20261213a/ECDetFull/report.json')['dimensions']
    with ZipFile(p['baseline_zip']) as z:
        assert len(orig)==1000 and {s+'.txt' for s in orig}==set(z.namelist())
        after,h,n = replay(orig,dims,Path(p['geometry']),'base',lambda s:z.read(s+'.txt'))
        assert h==p['geometry_digest']
        dest = output/'delivery'/p['id']
        dest.mkdir(parents=True,exist_ok=False)
        archive = dest/'results.zip'
        write_archive(after,archive)
        audit = results_audit(archive,list(orig))
        with ZipFile(archive) as new:
            for x in z.namelist():
                before,updated = [Counter(tuple(row.split()[:5]) for row in f.read(x).splitlines()) for f in (z,new)]
                assert before == updated
    return dict(scope='competition only',cache_hash=h,counts=n,audit=audit,
        same_multiset_class_xywh_8dp=True, parent_all_txt_exact_before_rescore=True,
        zip_sha256=C.sha(archive),test_labels_read=False,submitted=False,online_score=None)


if __name__=='__main__':
    stage, out = sys.argv[1], Path(sys.argv[2])
    assert stage in ('proxy','produce') and not (out/(stage+'.json')).exists()
    result = proxy() if stage=='proxy' else produce(out)
    result.update(id=p['id'],source_sha256=C.sha(__file__),plan_sha256=C.sha(plan),exit_code=0,
        gpu=0,wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    C.write_json(out/(stage+'.json'),result)
    print(result)
