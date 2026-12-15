"""Frozen competition contract constants; no Test1000 reads at import."""
from pathlib import Path
import os,hashlib,json
ROOT=Path.cwd()
OUT=ROOT/'runs/production/r22-r-h3-realhs-20261215'
JOB=ROOT/'runs/production/irx-fixed-20261214b'
REAL='P13-swap3-IRX-real'
PRIMARY=REAL+'-SAM33-Agree20'
HS=PRIMARY+'-HS'
S0=JOB/'fusion'/REAL/'fused_predictions.json.gz'
S0_SHA='b78ef0b7314f23e3a7fb27761abab3daec6c8271c558c58212a6002faa308b74'
PRIM=JOB/'delivery'/PRIMARY/'results.zip'
PRIM_SHA='21de318e8110e54bc97b775b12bf2357827a253fd5ca2f43e33496eccbc4fb8b'
ANCHOR=JOB/'delivery'/HS/'results.zip'
ANCHOR_SHA='4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a'
XDIR=ROOT/'runs/ops/r32-production/v14-v15-01/cache/XFinal'
XBANK=XDIR/'candidates.json.gz'
X_SHA='4d3cb4ff6660f218a73ea85d5460ad5f5e618bf447abe16aae44d7e7fcf0384b'
H1=ROOT/'runs/research/r22-r-h1-20261215'
HEAD_SHA='1138b6ca833474409d5caeedd767666436280b1978a738bc3fc8174873348e5f'
PRESSED=ROOT/'runs/research/r22-r-h3-screen-20261215/pressure-only/pressure.json'
G1=ROOT/'runs/research/sam-geometry-20261212/src/research/sam_geometry_20261212'
HG=ROOT/'runs/production/kiro-hg1-20261213a/research/kiro/hedge'
ID=ROOT/'runs/data/mmd-test1000-identity/identity.json'
IDENT='247dc78ba0ae15b9653ab25dec60cef3ef8b2efdd58acbc272852609dd971931'
REC=JOB/(REAL+'-HS.json')
XEDGE=OUT/'XFinal-test-edge.pt'
STATE=OUT/'precredit.joblib'
NAME='P13-swap3-IRX-real-SAM33-Agree20-HS-R22parallel'

def sha(path):
    with open(path,'rb') as stream:
        h=hashlib.sha256()
        for x in iter(lambda:stream.read(2**21),b''):h.update(x)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_bytes())

def save(name,rec):
    dst=OUT/name
    t=dst.with_suffix('.tmp');t.write_text(json.dumps(rec,default=lambda a:a.tolist(),allow_nan=False)+'\n');t.replace(dst)

def gate():
    p=read(PRESSED)
    assert p['stage']=='IRX-Real no-SAM only' and p['no_sam_or_hs'] and p['no_recompute_primary']
    d=p['results']['parallel']['overall']['delta_pp']
    assert d[0]>-.20 and d[1]>-.30,('Pressure severe downshift',d[:2])
    return dict(pressure_sha=sha(PRESSED),mAP_pp=d[0],AP50_pp=d[1],source=os.environ['H3P_SOURCE'])
