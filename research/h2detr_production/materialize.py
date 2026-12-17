"""Bind a verified H2 endpoint to the existing RealHS C3 replacement; never enqueues."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from native import PIN

REUSE={
'fusion.py':'363dba39b18d350b4300694b35ae3bb74b16d562753f8f9fe14fc8d07896af5c',
'geometry.py':'31d50ff5492ce4f8e377373869a576aa8a3f3baa9395b7d33886b7a656ba1c8b',
'one_shot.py':'4151946bae5f62f77613ed680f2f466d697d4ae9a9b5bb0ca9beb17bb21cb4a2',
'sealed.py':'8ba17413213d8e81775df75f07e258a867ab0467e9ddb00f079e4ccdafc65b1f',
'inputs.json':'23ee67551cd64e09b9a292a49cfd6d5b80a055459983ed0741432f70c4b43902',
'anchor-plan.json':'d5c32e1ce0d64856d921eec747604c701996ddb8b6b4b9a1f75c9dc9d9d8b328',
'sam-contracts.json':'d6e7ee7d1f74dfb46d8ba6b0f46b29a199b6e798b8c33b408f07006e45ec3dc1',
}
HERE=Path(__file__).resolve().parent
BUDGET_KEYS={'cpu_s','wall_s','det_gpu_s','gpu_total_s','memory','reserved','disk'}


def sha(s):
    return hashlib.sha256(s).hexdigest()


def once(text,key,value):
    if text.count(key)!=1: raise ValueError("source template drift: "+key)
    return text.replace(key,value)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True,help='Bound terminal EMA metadata and explicitly approved production budget')
    a=p.parse_args()
    root=a.root.resolve(); plan=json.loads(a.manifest.read_bytes())
    approval=plan.pop('approval'); limits=plan.pop('limits'); code=plan.pop('implementation')
    assert re.fullmatch(r'Sentinel_[0-9a-f]{32}',approval) and re.fullmatch(r'[0-9a-f]{40}',code)
    assert set(limits)==BUDGET_KEYS and all(type(v) is int and v>0 for v in limits.values())
    # The inherited service uses fixed RuntimeMaxSec=2095s / timeout=2100s.
    assert 0<limits['det_gpu_s']<limits['gpu_total_s']<limits['wall_s']<=2095 and limits['memory']==10<<30
    for k in ('upstream_manifest_sha256','endpoint_sha256','parent_sha256'):
        assert re.fullmatch(r'[0-9a-f]{64}',plan[k])
    assert plan['source_commit']==PIN and plan['optimizer_steps']>0
    assert plan['variant'] in ('M','L','X')
    assert re.fullmatch(r'[A-Za-z_0-9.-]+\.json',plan['upstream_manifest'])
    for k in ('endpoint','upstream'):
        rel=Path(plan[k]);assert not rel.is_absolute() and '..' not in rel.parts
        assert (root/rel).resolve().is_relative_to(root)
    plan['production_approval']=approval
    base=root/'runs/production/irbag-t-realhs-20261217a/source'
    pack={k:(base/k).read_bytes() for k in REUSE}
    assert all(sha(v)==REUSE[k] for k,v in pack.items())
    s=pack['sealed.py'].decode()
    a0=s.index('ARM=RUN.name'); a1=s.index('LEFT=',a0)
    s=s[:a0]+f"ARM='H2'\nID=RUN.name\nSLOT='H2-DETR-C3'\nAPPROVAL={approval!r}\nDESIGN={code!r}\n"+s[a1:]
    l0=s.index('LIM=dict('); l1=s.index('RR=',l0)
    s=s[:l0]+f'LIM={limits!r}\n'+s[l1:]
    pack['sealed.py']=s.encode()
    s=pack['fusion.py'].decode()
    s=once(s,"pin['checkpoint'] and q['endpoint_sha256']==pin['files'][f'{ARM}/bridge-ema.pth']",
             "pin['parent_sha256'] and q['endpoint_sha256']==pin['endpoint_sha256'] and q['views']==['id','hflip']")
    s=once(s,"IRBAG_FUSED","H2DETR_FUSED")
    s=once(s,"irbag_s0.json.gz","h2detr_s0.json.gz")
    pack['fusion.py']=s.encode()
    pack['geometry.py']=pack['geometry.py'].replace(b'irbag_s0.json.gz',b'h2detr_s0.json.gz')
    s=pack['one_shot.py'].decode()
    s=once(s," p=read(SOURCE/'ready.json')"," p=read(SOURCE/'ready.json')\n assert read(RUN/'real-cpu.json')['endpoint']==read(SOURCE/'detector.json')['endpoint_sha256']")
    s=once(s,'irbag_s0.json.gz','h2detr_s0.json.gz')
    s=once(s,'irbag_c3_replace_realhs','h2detr_c3_replace_realhs')
    pack['one_shot.py']=s.encode()
    pack['native.py']=(HERE/'native.py').read_bytes()
    pack['detector.json']=json.dumps(plan,indent=2).encode()
    seal=dict(approval=approval,design=code,source=code,files_sha={k:sha(v) for k,v in pack.items()})
    for name,data in pack.items():
        if name.endswith('.py'): compile(data,name,'exec')
    # New unique immutable run per approved endpoint; never overwrite the anchor.
    folder=root/'runs/production'/('h2detr-'+plan['variant'].lower()+'-realhs-'+plan['endpoint_sha256'][:12])/'source'
    folder.mkdir(parents=True,exist_ok=False,mode=0o700)
    for k,v in pack.items(): (folder/k).write_bytes(v)
    (folder/'ready.json').write_text(json.dumps(seal,indent=2)+'\n')
    print(folder)


if __name__=='__main__':main()
