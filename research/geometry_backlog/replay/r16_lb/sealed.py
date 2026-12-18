"""One-time approved post-S0 R16 tail S11 with the exact #157 LB RealHS parent."""
import hashlib,json,os
from pathlib import Path

ROOT=Path.cwd().resolve()
SOURCE=Path(__file__).resolve().parent
RUN=SOURCE.parent
ID='r16-lb-realhs-20261218a'
ARM='R16-S11'
APPROVAL='Sentinel_a956203a39c88191a43ad57f40cba3a3'
DESIGN='5113c4ec76ca33b9ff5809c51077f0ca0fda8012'
G=1<<30
LIM=dict(gpu_total_s=540,cpu_s=840,wall_s=1200,disk=int(.4*G),memory=8*G,reserved=int(4.6*G))
LB=ROOT/'runs/production/swin-lb-add2-realhs-20261218a-after-sidecar'
BASE_ZIP='93e61055458002464ec169f6b578605fa28f8463283ed17598a7977846deb507'
LB_S0='53a7673491b362c43a4f708767203aa4e7b63feab5f8d73690bcc353ac83d5a0'
LB_HASHES={
    'complete.json':'64f517982eed757507901ee2f5a7e477f1069e63d05650af69a2de8998509b65',
    'delivery/results.zip':BASE_ZIP,'swin_s0.json.gz':LB_S0,
    'fusion.json':'3c2d9afee1e173ba92e0ce622479e180ef67b95b42cc70128bf1b3cb0a9ef171',
    'sam.json':'1f3aeb517e226daff6e982b75b87645595613badfec2ba59d37c87fa1162e672',
    'source/fusion.py':'a2197fd9ad1ff9d351091638c063183bff680ba478ee87705597e4c73e879f06',
    'source/geometry.py':'ac482cf28cbb1a7df8f00b09d0c889dc575f0a56b4ead2b370413e84f405f378',
}
BANKS={
 'L':('l-e6','05fe1282f899ca591a7ce87478b4c6fdb4579d5eaa0726240315408f54cbe746','6df1872d992d8e647f1d124ba408d2cdd7c09d65110f301afbbc673c39364482'),
 'B':('b-e10','cd8727c17413342c74adfdc6ed4596f119597dc00d3bd2bb4a0fa96dfd2c0b9d','8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc')
}
LEFT=json.loads((SOURCE/'inputs.json').read_text())
CONTRACTS=json.loads((SOURCE/'sam-contracts.json').read_text())
RF_OLD='f1d0f8c670a4825e13f2067d25211e366d5c93a37361db57e5353635a7f5bb56'
RF_OLD_CAND='5c52933009e2570ebdccd0d3719ebf8387618f706ed8de8fe2fc5fde00332267'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def check(p,h):
    assert len(h)==64 and sha(p)==h, ('trusted SHA256 mismatch',str(p))
    return p


def read(p):
    return json.loads(p.read_text())


def atomic(p,x):
    t=p.with_suffix('.tmp')
    with t.open('x') as f:
        json.dump(x,f,indent=2,allow_nan=False)
        f.write('\n'); f.flush();os.fsync(f.fileno())
    t.replace(p)


def input_record(contract):
    p=ROOT/contract['detector']/'report.json'
    r=read(check(p,contract['report_sha256']))
    for k in ('split','ir_mode','images','rows_total','checkpoint_sha256','train_split','ema_used','ema_updates',
              'identity_sha256','candidate_contract','labels_read','exit_code','candidate_sha256','row_format'):
        assert r[k]==contract[k],('Real asset',k)
    assert r['ir_mode']=='real' and not r['labels_read'] and r['ema_used']
    return contract


def verify():
    for k,v in LB_HASHES.items():check(LB/k,v)
    check(ROOT/LEFT['zip_hs'],LEFT['zip_sha'])
    report=read(LB/'complete.json')
    assert report['outcome']=='COMPLETE' and report['arm']=='LB' and report['exit_code']==0
    assert report['assets']['swin_s0.json.gz']==LB_S0 and report['package']['zip_sha256']==BASE_ZIP
    f=read(LB/'fusion.json')
    assert f['arm']=='LB' and f['exit_code']==0 and f['source_count']==28 and len(f['source_weights'])==28
    assert f['images']==1000 and f['rows']==100000 and f['total_weight']==50.5 and f['prediction_sha256']==LB_S0
    assert f['head_sha']=='de8913d3781816ebd0369246bd9c7cbafada08d15304b01ab189a5f2dff4fc78'
    assert read(LB/'source/sam-contracts.json')==CONTRACTS
    for a,(suffix,h,checkpoint) in BANKS.items():
        d=ROOT/'runs/production'/f'swin-{suffix}-add2-realhs-20261218a-after-sidecar'
        p=read(d/'complete.json')
        r=read(check(d/'native/report.json',p['assets']['native/report.json']))
        assert p['outcome']=='COMPLETE' and p['exit_code']==0 and p['arm']==a
        assert p['assets']['native/candidates.json.gz']==h and r['prediction_sha']==h
        assert r['arm']==a and r['checkpoint']==checkpoint and r['images']==1000 and not r['labels_read'] and r['before_ingress']
        assert r['identity']==CONTRACTS['identity_sha'] and r['dimensions']==CONTRACTS['dimensions_sha']
        assert read(LB/'fusion.json')['native_shas'][a]==dict(report_sha=p['assets']['native/report.json'],bank_sha=h)


def bank_path(a):
    return ROOT/'runs/production'/f'swin-{BANKS[a][0]}-add2-realhs-20261218a-after-sidecar'/'native'
