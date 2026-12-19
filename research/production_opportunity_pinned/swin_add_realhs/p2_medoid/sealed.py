"""One-time approved fixed-seat P2 MEDOID with the exact #157 LB RealHS parent."""
import hashlib,json,os
from pathlib import Path

ROOT=Path.cwd().resolve()
SOURCE=Path(__file__).resolve().parent
RUN=SOURCE.parent
ORIGINAL_ID='p2-medoid-lb-realhs-20261218a'
R1_ID=ORIGINAL_ID+'-after-b-release'
R2_ID=ORIGINAL_ID+'-after-json-recovery'
R2=ROOT/'runs/production'/R2_ID
R2_PINS={
 'complete.json':'30dc2028dc7ab45292efc6cd7f6e4b82304c3de7d417fe333076266d530b564d',
 'service.json':'48971581fd936a88b1237cd690c1690aa1329fe29f92dde6b42d83436a98d10b',
 'fifo-spec.json':'59f1136e9e80f6aadcfc1ca9d148595e1585764e047e95de2495b3ebdbd3ee73',
 'fifo/p2_medoid_lb_realhs.result.json':'4439c6a92beeedfefe68070073eb0a3df7b52f8d54b54d43c14db6f830fe19bd',
}
R2_SOURCE='b1a51c27478c0e21a0dc15b58e66a55f0732d24e'
ID=ORIGINAL_ID+'-after-sam-cap-recovery-after-edge'
R1=ROOT/'runs/production'/R1_ID
R1_PINS={
 'complete.json':'b698aeef0e398b47b99446a79e6a2272f723c50c1db40b17a51e39d6e313770d',
 'service.json':'118f4869ed5d91129e99765c0b7be2048ecb111858477d2568d6a4be7431e155',
 'anchor.json':'0efc526ecf91deaefa0d537f6af952adc538ddb77ee8473271a73af86fd71916',
 'predecessor.json':'b6b3c977322c1b2fd0afc67fd3d9f343d9fb295c96c213f066b40d3bd0e59c6d',
 'exact_lb_trace.log':'d82cdcb9fc752185ebdce017b1bb9fa1fec5167981d32327bce4fcf63ac22680',
 'p2_s0.json.gz':'2c55ab48be545b5c42ed875726e5fd9400ac75b45c0b830119bd1e22b98c4358',
 'fixed-seat-audit.json.gz':'23a5ac799f386e57e82d19264b5ed95d51a4f105e9415757d681d02b8ef684ff',
}
R1_SOURCE='8eff195847afdcff036535745badae6f86b7feb6'
ORIGINAL=ROOT/'runs/production'/ORIGINAL_ID
ORIGINAL_RECEIPTS={
    'complete.json':'9ee8e70322aee7be2704ea6e38595af679faa09102b07e9071ca3e065b1e5adc',
    'service.json':'635c365293bbc20951f4241b2649078dca0bde16aaa72d32b94dbcd0ae8503ef',
    'fifo-spec.json':'e3a335f6477725b2bf0de3978a763c2f5838b11abc1b531ee0307a8c5924e95e',
}
B_ID='astra-codetr-b50-e20-20261218a'
B_FIT=ROOT/'runs/research/astra-codetr-swinb-b50-continue-20261218a/block-20'
B_RELEASE_SHA='bd5b7d4af3bbcaf693b1eda8cd8ea37da2be00530f82def0b1074411b82c41be'
B_SKIP_SHA='313e96f9b8246d11160d6095083cca4035bc4353ff6a8461461d04df450dc906'
B_FAILED_STAGE='B50-E20-resume-train'
B_SKIP_OWNER='Sentinel_b3ba125b4b1881918d1916ddb4639c7b'

ARM='P2-MEDOID'
APPROVAL='Sentinel_54ebf6c2abb48191bde0ebb992a572d5'
DESIGN='3ed40030beaffe304d09efa1075fdf1964012a57'
G=1<<30
LIM=dict(gpu_total_s=900,cpu_s=1440,wall_s=1920,disk=int(.4*G),memory=9*G,reserved=int(4.6*G))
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
