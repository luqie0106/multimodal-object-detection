from pathlib import Path
import hashlib,json,sys,os
ROOT=Path.cwd()
S=Path(__file__).resolve().parent
J=S.parent
R=ROOT/'runs/research'
G=R/'native-g-paired-20261216a'
M=R/'mature-replay-20261217a/stage2-recovery'
ASSETS={
G/'source/train.py':'f79a11217b9ab67cda2ecce0ad00ff20c786eb2d7316d8b35b72176595a28351',
G/'source/score.py':'045fc3bf9cc175578accd706969a79e0fba81541a3912d657b114c08cb0ecc74',
G/'source/export.py':'5d0bcb4e1147ff94f6d901d653941cf3658f2a4adffbbec28fb322ff9550dc64',
G/'complete.json':'5b5f8ec620f1086a2003c315b6ac1a5095e0682c8735473b713a19154355c9bc',
G/'inputs.json':'681821879367581e098190def3a346ad36cc15ae329d21b5d1601a74498438c2',
G/'B-images.json':'45cbd2f2ce9df47fb70ff6c2585c2a02413b974143d9513eaa8062d59d8b4492',
G/'C/settings.json':'c701336c3a9dce11cea96864e05948905c7a03d29903ed1a68feb06e8c196448',
G/'C/train.json':'322e68dc8462f18a337952469a8bc2fa0444c18666227321995e12ad2cd01a3c',
G/'C/score-internal.pkl':'afea66fffac1cfd895739bc95b56f0cd5715d889ea595991925dcdede8c6f73d',
M/'core.py':'4299242d61acc47a0d83d70710de67942832648a2ad225b1435dc2a9035311d9',
M/'results/g-predictions.json':'adcde151c9af12ebf818b4709bf684305ab77b50d71b08f100f3ef31cc3fc9ae',
M/'results/primary-predictions.json':'0cd20bb0627c49774d803168675abc93a351783abd66cdedc7f9ceaccf258932',
M/'secondary/H600-images.json':'a8e4ba669ba7652e4266ca7851c516b2501b9bc043103d40a72165f447c9a09c',
M/'results/primary-P13E2-F_A.npz':'7815c3344fbac8d725c91adb3eaab48f21a43f1f765c255df5e28c6dcc505f08',
M/'results/primary-P2E2-F_A.npz':'7f79d76bbba888b125e8a6892f574cdc4735844c30db057e26d8b1ec1958ca53',
M/'results/primary-single-F_A.npz':'0ea7dd22bafd90307ffeebc63195b2a54242b2194a68cd1cdb8c4189386759dc',
M/'results/g-P13E2-G-C.npz':'c042052cb47000af909efe74b1c9b48f041793d881f2a597189fba89a82f9c61',
M/'results/g-P2E2-G-C.npz':'2c9d0c9f7d9895198577501af8280968316861d2f917ecc343391d8d331de45f',
M/'results/g-single-G-C.npz':'8f1fa408b145905fc5a483e243c74a31713cc2fdb88f7fea7876d1a6ee681fa5',
M.parent/'P2E2-REF.npz':'d62dbb4dc0c025e9bf4db583a54d9ca4a842a37a71bdffe32fc29048b4e2aa7f',
R/'compression-20261217a/adaptation/p13/ledger-ap.npz':'70cd3d4ccf3dc1d48a18a81320aad6af0fa551d9a4d73c91f8e747aec89cdcf8',
}
def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for d in iter(lambda:f.read(1048576),b''):h.update(d)
    return h.hexdigest()
def load(p):return json.loads(p.read_text())
def verify(full):
    for p,h in ASSETS.items():
        assert p.is_file(),p
        if full or p.stat().st_size<=1<<20:assert sha(p)==h,p
    g=load(G/'complete.json')
    assert g['outcome']=='COMPLETE' and 'C-score' in g['stages']
    c=load(G/'C/train.json');cset=load(G/'C/settings.json')
    assert c['updates']==c['ema_updates']==700 and c['arm']=='C' and cset['seed']==46
    m=load(M/'results/g-predictions.json')
    assert m['native_meta']['G-C']['checkpoint_sha256']==c['final_checkpoint_sha']
    assert m['native_meta']['G-C']['checkpoint_lineage']['F_A']==cset['from_checkpoint']==load(G/'inputs.json')['weights_sha256']
    assert len(c['order'])==2 and all(len(set(v))==700 for v in c['order'])
    for p,h in cset['guarded_source'].items():assert sha(Path(p))==h,p
    for n in ('inputs.json','B-images.json'):
        assert sha(J/n)==ASSETS[G/n]
    return {'c':c['final_checkpoint_sha'],'f0':cset['from_checkpoint'],'sample':c['sample_payload_sha256'],'assets':len(ASSETS)}
