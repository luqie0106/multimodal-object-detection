"""Two separately frozen P13 replacements. Run in the historical Linux production environment."""
import json,sys,time
from pathlib import Path
from zipfile import ZipFile
import joblib
from threadpoolctl import threadpool_limits
root=Path.cwd()
sys.path.insert(0,str(root))
from research.rpsb_final60_production import produce as F
from research.r44_production.common import cases,RECIPE
from r38_round8_production_contracts import read,checked
from r32_cross_package import results_audit
from r32_production import text
from make_results_zip import write_archive
from r9_cpu.d2_rt_duplicates_lib import nms
from r38_r39_evaluate import unpack
import r15_score as Pr
P=F.P
run=Path(__file__).resolve().parent
ops=root/'runs/ops'
past=ops/'ecdet-production-20261210'
out=run/'delivery'
out.mkdir(exist_ok=True)
freeze=read(run/'freeze.json')
ref=root/freeze['reference']
assert P.sha(ref)==freeze['reference_sha256'] and P.sha(past/'run/frozen-plan.json')==freeze['historical_plan_sha256']
prior=read(past/'run/registry.json')['P13+ECDet2']
job=freeze['job']
assert job==prior['job'] and prior['results_sha256']==freeze['reference_sha256']
case=cases(read(RECIPE))['V38']
assert case['additions']==prior['members']['context_additions']
head=prior['head']
model=joblib.load(checked(root/head['path'],head['sha256']))
stems,native,ww,prepared=P.load_base()
assert list(ww)==prior['members']['base_weights']
r45,_=P.load_r45(ops/'r45-test1000-20261207/full-01',stems)
total=sum(ww)+sum(case['additions'].values())+sum(w for _,w in job['r45']+job['family'])
assert total==freeze['total']
F._S.update(native=native,ww=ww,prepared=prepared,cand=r45,jobs={'p13':(case,job,job['tau'],model)})
def load(folder,sha):
    path=folder/'candidates.json.gz'
    assert P.sha(path)==sha
    raw=unpack(Pr.read(path));assert set(raw)==set(stems) and len(stems)==1000
    return raw
def build(ec,c4):
    F._S['native']['C4']=c4
    F._S['cand']['ECDet']=ec
    with threadpool_limits(limits=1):
        return dict(F.predict((s,'p13')) for s in stems)
def ec_bank(folder,sha):
    raw=load(folder,sha)
    return {s:nms([b for b in raw[s] if b.confidence>=.001],.7) for s in stems}
start=time.time()
ec50=ec_bank(past/'export-01',prior['ecdet']['candidate_sha256'])
c100=native['C4']
control=build(ec50,c100)
with ZipFile(ref) as z:
    assert len(z.namelist())==1000 and all(z.read(s+'.txt')==text(control[s]) for s in stems)
print('Historical P13 reproduced: 1000/1000 byte-identical texts',flush=True)
del control
for arm in freeze['arms']:
    dest=out/arm;dest.mkdir(exist_ok=True)
    if (dest/'manifest.json').exists():continue
    report=read(run/arm/'export.json')
    assert report['arm']==arm and report['split']=='Test1000' and report['images']==1000
    if arm=='prodEC150':
        assert report['epoch']==150
        bank=build(ec_bank(run/arm,report['sha']),c100)
    elif arm=='prodC4120':
        assert report['epoch']==120 and case['additions']['C4']==4 and 'bn' not in report
        bank=build(ec50,load(run/arm,report['sha']))
    else:raise ValueError(arm)
    path=dest/'results.zip'
    write_archive(bank,path)
    audit=results_audit(path,stems)
    with ZipFile(path) as z:
        assert len(z.namelist())==1000 and all(z.read(s+'.txt')==text(bank[s]) and len(bank[s])<=100 for s in stems)
    record=dict(freeze=freeze,source=report,head=head,members=prior['members'],reference_texts_identical=1000,
                elapsed_seconds=time.time()-start,sha256=P.sha(path),archive=str(path),audit=audit,submitted=False)
    (dest/'manifest.json').write_text(json.dumps(record,indent=1))
    print(record['archive'],record['sha256'],flush=True)
