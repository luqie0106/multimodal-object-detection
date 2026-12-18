"""Read only the exact retained mature trio and REF manifests in the original CPU environment."""
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import gzip
import hashlib
import json
import sys

ROOT=Path.cwd().resolve()
sys.path.insert(0,str(ROOT))
from research.r45 import evaluate as Ev
from r9_cpu.d2_rt_duplicates_lib import nms
import r38_r39_evaluate as E
import r15_score as P
from e05_competition_eval import valid_box

R=ROOT/'runs'
IR=R/'research/irx-r12-20261213a/train'
RCP=R/'research/mature-replay-20261217a'
IRX=IR/'final_export/final_ema_h600_raw_top300.json'
PINS=dict(
    XFinal='130487c7593187563636cb9f7ebc6505fad82c10c9a620e40c8d42c2631e57b3',
    ECDet='537443f994342e54f44e391e373c24bfd90bcdfe6d3e97ae30b917d902202fec',
    RF='afc2e94e017b341907d0b561b46605389bbadae357856c92a29abfc5b83af895',
    P2E2='144c048edc8a3fc6a792388f67d4cee9efaa34fa4108efcb5139acd34e402388',
    P13E2='21a645b25f94d324d23c1e4cb213c709d511d945eae00b23e01967a927876db2')
SLOT_WEIGHTS=[4.,2.,4.]
R45=R/'ops/rpsb-final60-pool-20261208/attempt-06/results/manifest.json'
def sha(p):
    z=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):z.update(b)
    return z.hexdigest()

def load_part(p, selector, stems, v, strict_ref=False):
    x=P.read(p)
    for item in selector.split('.'):
        if item:x=x[item]
    assert set(x)==set(stems)
    rows=E.unpack({n:x[n] for n in stems})
    if strict_ref:
        assert all(len(v)<=100 and all(valid_box(b) for b in v) for v in rows.values())
    elif v is not None:
        rows={n:nms(boxes,v) for n,boxes in rows.items()}
    return rows

def main(out):
    oldm=P.read(R45)
    assert {k:version(k) for k in oldm['environment']}==oldm['environment']
    assert sha(RCP/'replay.py')=='0d89694063a9b7e1202895609aa4d014d4dac41230e79accb3d94860dfc0157d'
    sp=P.read(ROOT/'mmd_r38_r39_v16.json')
    sources={r['name']:r for r in E.baseline_streams(sp)}
    # Exact name mapping: D→XFinal, E→IRX Real (historical ECDet slot), R→RF-native-Final.
    D=sources['XFinal'];RF=sources['RF-native-Final']
    assert (D['sha256'],RF['sha256'])==(PINS['XFinal'],PINS['RF'])
    assert (D['nms'],RF['nms'],float(D['weight']),float(RF['weight']))==(.7,.7,4.,4.)
    assert sha(IRX)==PINS['ECDet']
    stems=[p.stem for p in Ev.validation_images(Ev.checked(ROOT,sp['manifest']),ROOT)]
    assert len(stems)==len(set(stems))==600
    scope_p=IR/'fixed_pool/summary.json'
    assert sha(scope_p)=='1d62d9ca1f826c8aad2316a54a42458f98ed7dfa4a478afb2d1957692b892e85'
    scope=P.read(scope_p)
    assert (sha(Ev.checked(ROOT,D)),sha(Ev.checked(ROOT,RF)))==(PINS['XFinal'],PINS['RF'])
    source_paths=((Ev.checked(ROOT,D),D.get('selector',''),.7),(IRX,'rows',.7),
                  (Ev.checked(ROOT,RF),RF.get('selector',''),.7))
    parts=[load_part(p,sel,stems,v) for p,sel,v in source_paths]
    res={}
    for pool,info in zip(('P2E2','P13E2'),((2.,38.5),(4.,42.5))):
        r=scope[pool]; q=IR/'fixed_pool'/pool/'predictions.json.gz'
        assert sha(q)==r['sha256']==PINS[pool]
        assert r['recipe']['family']==[['ECDet',2.]] and r['recipe']['version']=='V38'
        assert [float(w) for _,w in r['recipe']['r45']]==[info[0],info[0]]
        ref=load_part(q,'',stems,None,True)
        res[pool]=dict(sha256=r['sha256'],rows=sum(map(len,ref.values())),expected_total_weight=info[1],archived_score=r['irx_pct'])
    pp=out/'bank.json.gz'
    assert not pp.exists()
    with gzip.open(pp,'wt',compresslevel=2) as f:
        d={n:[[[b.category,*b.xywh,b.confidence] for b in p[n]] for p in parts] for n in stems}
        json.dump(d,f,separators=(',',':'),allow_nan=False)
    receipt=dict(n=600,ref=res,weights=SLOT_WEIGHTS,bank_sha256=sha(pp),
        stems_sha256=hashlib.sha256('\n'.join(stems).encode()).hexdigest(), source_pins=PINS,
        bank_rows=[sum(map(len,p.values())) for p in parts], environment=oldm['environment'],
        read_H_gt=False)
    (out/'bank_manifest.json').write_text(json.dumps(receipt,indent=2)+'\n'); print(json.dumps(receipt),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
