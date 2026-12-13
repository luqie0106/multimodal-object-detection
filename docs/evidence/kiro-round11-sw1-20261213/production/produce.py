"""Run frozen SW1 and SW1_HS production, with input identity and output accounting only."""
from pathlib import Path
import os, sys, json, hashlib, time, resource
from zipfile import ZipFile
from collections import Counter
from types import SimpleNamespace
import witness as w
outroot=Path(__file__).resolve().parent
prod=Path('runs/production')
base='P13-swap3-SAM33-Agree20'
s0=prod/'full-fusion-20261213a/delivery/P13-swap3/fused_predictions.json.gz'
ref=prod/'historical-sam-consistency-20261213/delivery'/base/'results.zip'
hs=prod/'kiro-hg1-20261213a/delivery'/(base+'-HS')/'results.zip'
cache=prod/'sam-dose-20261213/geometry-cache'
head=Path('runs/research/kiro-witness/sw1-h600/head-P13E2.pkl')
g1=Path('runs/research/sam-geometry-20261212/src/research/sam_geometry_20261212')
C,V,R,B=w.G.setup(g1)
from e05_competition_eval import top_predictions
from make_results_zip import check_archive
from r32_cross_package import results_audit
from r15_score import read
import sklearn
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and sklearn.__version__=='1.7.2'
assert C.sha(C.HERE/'common.py')=='b65c6510ae35315ce19969192eae726d3e08637d1984242c16ea4cb2faf5abec'
assert C.sha(ref)=='d05dc4d4adef491d44f687dcb5e2a7b679e654a889246cefd35f0779a6c20f62'
assert C.sha(hs)=='ddd8b273b3ff76f8f998a9e189de15573fba55bca66bb7937d7aa146cda0dcda'
assert C.sha(s0)=='1536903f2f77b5f666da2b650ec664fae8b478cb54f1d6d46b89966b355417c7'
stems=list(read(s0))
assert len(stems)==1000
digest=hashlib.sha256()
for k in stems:
    digest.update(bytes.fromhex(C.sha(C.evidence_path(cache,k))))
assert digest.hexdigest()=='a8bff43f6238316b02ca1a2ee10d154f5b46fc944830f81cdd9648dd76498682'
native=w.G.assemble
def audit(primary,extra,limit=100):
    pred,flags=native(primary,extra,limit)
    assert pred==top_predictions(primary+extra)
    rows=[b for b,f in zip(pred,flags) if not f]
    assert rows==top_predictions(primary)[:len(rows)]
    audit_rows.append(flags)
    return pred,flags
w.G.assemble=audit
for arm in ['SW1','SW1_HS']:
    audit_rows=[]
    begin=time.monotonic();cpu=time.process_time()
    out=outroot/'delivery'/(base+'-'+arm)
    assert C.sha(head)=='4667d4ae9570efde682b71692b676d345de740b9d33f12390ac5d6ee3acfddbb'
    w.cmd_produce(SimpleNamespace(samg1=g1,head=head,s0=s0,evidence=cache,source_name='base',package=ref,
                                  hedge=arm=='SW1_HS',out=out))
    rc=read(out/'receipt.json')
    qa=results_audit(out/'results.zip',stems)
    c=rc['counts']
    assert rc['head_pool']=='P13E2' and rc['head_rows']==59968
    assert len(audit_rows)==1000 and c['primaries']==c['rescored']==99978
    assert qa['boxes']==rc['archive_boxes']==99978-c['primaries_displaced']+c['hedges_in_top100']
    assert c['hedges_built']==(94490 if arm=='SW1_HS' else 0)
    with ZipFile(ref) as old, ZipFile(out/'results.zip') as package:
        for k,flags in zip(sorted(stems),audit_rows):
            name=k+'.txt'
            orig=old.read(name).splitlines()
            rows=package.read(name).splitlines()
            assert len(flags)==len(rows)
            if arm=='SW1':
                sig=lambda rr: Counter(line.rsplit(b' ',1)[0] for line in rr)
                assert sig(rows)==sig(orig)
            else:
                kept=[line for line,f in zip(rows,flags) if not f]
                assert kept==sw1.read(name).splitlines()[:len(kept)]
    if arm=='SW1':
        sw1=ZipFile(out/'results.zip')
    else:
        sw1.close()
    result=dict(**rc,qa=qa,original_HS_sha256=C.sha(hs),cache_digest=digest.hexdigest(),
        stable_top100=True,retained_primary_rows=99978-c['primaries_displaced'],
        primary_row_check='same class/coordinate TXT multiset as REF' if arm=='SW1' else 'retained primaries byte equal to SW1 prefix in each image',
        images_with_hedges=sum(any(x) for x in audit_rows),max_rows=max(map(len,audit_rows)),
        cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-begin,process_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        sklearn=sklearn.__version__,gpu=0,submitted=False,online_score_at_creation=None)
    C.write_json(outroot/(arm+'.json'),result)
    print('ok',arm,qa,rc['results_zip_sha256'],flush=True)
