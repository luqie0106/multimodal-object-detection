"""Extend the one-job transaction to consume the independently closed edge R1.

Medoid after-edge spec/authority/READY/source are required exact pins supplied
from the owner's independent review; this generator has no live-state access.
"""
import hashlib,re,sys
from pathlib import Path

BASE='a024b21e3219422a0140fb067588e3a9782c022605a5c51e48e5480b5be2c6ca'
EDGE_SHA='0c092338729cdd27e323a0faaddd9486d79479f7a2d78c7a9769d95eacd52c99'

def sub(s,a,b):
    if s.count(a)!=1:raise ValueError('unexpected frozen parent transaction: '+a[:160])
    return s.replace(a,b,1)

def build(source,target,spec,authority,ready,commit):
    src=source.read_bytes()
    if hashlib.sha256(src).hexdigest()!=BASE:raise ValueError('wrong frozen parent')
    for x,l in zip((spec,authority,ready,commit),(64,64,64,40),strict=True):
        if not re.fullmatch('[a-f0-9]{'+str(l)+'}',x):raise ValueError('invalid independent pins')
    s=src.decode()
    s=sub(s,"CAPMED='p2-medoid-lb-realhs-20261218a-after-sam-cap-recovery'",
            "CAPMED='p2-medoid-lb-realhs-20261218a-after-sam-cap-recovery-after-edge'")
    for k,x in zip(('CAP_SPEC','CAP_PIN','CAP_READY','CAP_SOURCE'),(spec,authority,ready,commit),strict=True):
        s,n=re.subn('^'+k+"='[0-9a-f]+'$",f"{k}='{x}'",s,flags=re.M)
        if n!=1:raise ValueError('missing specific independent pin '+k)
    s=sub(s,"and spec['gpu'] is False and auth['logical_slot']==168 and auth['attempt_ordinal']==13,",
      "and spec['gpu'] is False and auth['logical_slot']==168 and auth['attempt_ordinal']==15,")
    s=sub(s,"R.require(ord==13 and not any(x['spec']['id']==CAPMED for x in q['tasks']),",
      "R.require(ord==15 and not any(x['spec']['id']==CAPMED for x in q['tasks']),")
    s=sub(s,"'only independently approved logical (168,13) SAM resume route')",
      "'only independently approved logical (168,15) SAM resume route')")
    s=sub(s,"def guard_native(q):","""def verified_edge_r1(q,p):
    edge=OPS/'edge-r1-actual-close.json'
    R.require(p['edge_close_sha256']=='""" + EDGE_SHA + """','wrong independent edge close SHA')
    w=R.rd(R.check(edge,p['edge_close_sha256']))
    a,b=q['tasks'][183:185]
    R.require(w['outcome']=='EDGE_R1_COMPLETE' and w['edge_task']==184 and w['hold_task']==185
        and w['edge_rank']==[168,13] and w['actual_gpu_and_replay_locks_free'] is True
        and w['manual_hold'] is True and not w['compute_apps'] and
        a['spec']['id']=='clean1400-edge320-20261219a-r1' and b['spec']['id']=='e7-approved-batch-hold-after-edge_resume-20261219a'
        and all(r['status']=='done' and r['release_proof']['safe'] for r in (a,b))
        and a['formal_terminal']['sha256']==w['extract_terminal_sha256'] and b['formal_terminal']['sha256']==w['hold_terminal_sha256'],
        'edge GPU/CPU or actual FIFO closure not matched')
    d=ROOT/'runs/research/clean1400-edge320-20261219a-r1'
    R.check(d/'score-terminal.json',w['score_terminal_sha256']);R.check(d/'result.json',w['result_sha256'])

def guard_native(q):""")
    s=sub(s,"    guard_native(q)\n    z=copy.deepcopy(q);role=p['role'];history=z.setdefault(KEY,[])",
              "    guard_native(q)\n    verified_edge_r1(q,p)\n    z=copy.deepcopy(q);role=p['role'];history=z.setdefault(KEY,[])")
    compile(s,str(target),'exec')
    with target.open('x') as f:f.write(s)
    print(hashlib.sha256(s.encode()).hexdigest())

if __name__=='__main__':
    if len(sys.argv)!=7:raise SystemExit('SRC DST SPEC AUTHORITY READY SOURCE-COMMIT')
    build(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
