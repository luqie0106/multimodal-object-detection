"""Add the separately owner-approved single 15-minute Medoid SAM continuation.
Never updates the running FIFO or the earlier Medoid recovery source."""
import hashlib,sys
from pathlib import Path

BASE='233f900d067ffd9377a869c2aeedfc2d68e7756c2ae7a51a4a040ab9eb33d406'
def sub(s,a,b):
    if s.count(a)!=1:raise ValueError('unexpected earlier transaction version: '+a[:150])
    return s.replace(a,b,1)
def build(src,out):
    s=src.read_text();assert hashlib.sha256(s.encode()).hexdigest()==BASE
    s=sub(s,"ALLOWED={MED:'MEDOID',C4:'C4'}",'''CAPMED='p2-medoid-lb-realhs-20261218a-after-sam-cap-recovery'
CAP_AUTH='Sentinel_1af5c82a822c8191b03b4c31d0cabd77'
CAP_SPEC='745f8d4622a1844c0b5cdbcc022eca18976303987f8b587856092fcaa1715677'
CAP_PIN='e59118d095d479bcaaa841f55e823cfbe8cfdf0cbe3dabece4f47dd075932c34'
CAP_READY='c9a4bf078e3783dd84df45a6a6f433a798d7b6de36711fdf9cb0ceef3f709edc'
CAP_FAILED='1643196ec78bf4f53c445ffded8cc16cc2d9201a0a9e08f10513d7302cbfcb0d'
CAP_SOURCE='74f1ae9e1c63675f093f18544cf0c5dc9d32c068'
ALLOWED={MED:'MEDOID',C4:'C4',CAPMED:'MEDOID_CAP'}
def cap_spec(q,p,m):
    old=named(q,MED)
    R.require(old['status']=='failed' and old['release_proof']['safe'] is True
           and old['formal_terminal']['kind']=='fresh' and old['formal_terminal']['sha256']==CAP_FAILED,
           'wrong earlier true resource-gated Medoid stop')
    previous=R.rd(R.check(Path(old['formal_terminal']['path']),CAP_FAILED))
    R.require(previous['outcome']=='ENGINEERING_STOP' and previous['accounting_complete'] is True
           and previous['package'] is None and previous['gpu_lock_seconds']>10
           and previous['assets']['p2_s0.json.gz']=='2c55ab48be545b5c42ed875726e5fd9400ac75b45c0b830119bd1e22b98c4358',
           'fixed prior production bytes/cost not preserved')
    run=ROOT/'runs/production'/CAPMED
    spec=R.rd(R.check(run/'fifo-spec.json',CAP_SPEC))
    ready=R.rd(R.check(run/'source/ready.json',CAP_READY))
    auth=R.rd(R.check(run/'owner-recovery-authority.json',CAP_PIN))
    R.require(spec['id']==CAPMED and spec['authorization']==p['approval']==CAP_AUTH
           and spec['gpu'] is False and auth['logical_slot']==168 and auth['attempt_ordinal']==13,
           'wrong exact resource exception and native scope')
    R.require(p['spec_sha256']==CAP_SPEC and spec['stages'][0]['argv'][-2:]==['dispatch',CAP_PIN],
           'wrong one approved Medoid resume argv')
    c=Path(p['independent_review_path'])
    R.require(c.is_absolute() and c.resolve()==c and c.is_relative_to(OPS),'outside independent review scope')
    w=R.rd(R.check(c,p['independent_review_sha256']))
    R.require(w['outcome']=='INDEPENDENT_REVIEW_PASS_MEDOID_SAM_CAP_SINGLE_CONTINUATION'
           and w['spec_sha256']==CAP_SPEC and w['source_authority_sha256']==CAP_PIN
           and w['independent_source_commit']==CAP_SOURCE,'require actual independent cap/resume review')
    R.require(verified_visual_cpu_closed(q,p,m,all_sections=True)['section']==3,'need all actual visual CPU or safe terminal closures')
    return spec''')
    s=sub(s,"def verified_visual_cpu_closed(q,p,m):","def verified_visual_cpu_closed(q,p,m,all_sections=False):")
    a="""    ev=Path(x['cpu_close_evidence_path']) if x.get('cpu_close_evidence_path') else None
    return v.close_prior(q,3,vp,items,bars,m,x['plan_sha256'],ev,x.get('cpu_close_evidence_sha256'))"""
    b="""    inputs=x.get('all_cpu_handoffs') if all_sections else {'3':dict(path=x.get('cpu_close_evidence_path'),sha256=x.get('cpu_close_evidence_sha256'))}
    R.require(set(inputs)==({'1','2','3'} if all_sections else {'3'}),'expected exact signed per-section closures')
    last=None
    for j,k in sorted(inputs.items()):
        ev=Path(k['path']) if k.get('path') else None
        last=v.close_prior(q,int(j),vp,items,bars,m,x['plan_sha256'],ev,k.get('sha256'))
    return last"""
    s=sub(s,a,b)
    s=sub(s,"cwd=str(ROOT),directory=str(h/'fifo'),authorized=True,authorization=R.NEWEST,gpu=False,","cwd=str(ROOT),directory=str(h/'fifo'),authorized=True,authorization=p['approval'],gpu=False,")
    s=sub(s,"    R.require(p['approval']==R.NEWEST and role in ALLOWED.values() and not any(x['role']==role for x in history),","    R.require(p['approval']==(CAP_AUTH if role=='MEDOID_CAP' else R.NEWEST) and role in ALLOWED.values() and not any(x['role']==role for x in history),")
    s=sub(s,"""        z['tasks'].append(row)
    else:""",'''        z['tasks'].append(row)
    elif role=='MEDOID_CAP':
        R.require(ord==13 and not any(x['spec']['id']==CAPMED for x in q['tasks']),
                  'only independently approved logical (168,13) SAM resume route')
        spec=cap_spec(q,p,m)
        R.require(not Path(spec['terminal_receipt']).exists() and not Path(spec['directory']).exists(),'new SAM cap attempt consumed')
        z['tasks'].append(dict(spec=spec,status='queued',stage=0,added=time.time(),logical_slot=168,attempt_ordinal=ord,
             e7_owner_plan=R.PLAN,medoid_cap_authority_sha256=CAP_PIN,recovers_medoid_dispatch_id=MED))
    else:''')
    s=sub(s,"    R.require(p['approval']==R.NEWEST and p['transaction_sha256']==R.sha(Path(__file__).resolve()),'wrong reviewed operation')",
        "    R.require(p['approval']==(CAP_AUTH if p['role']=='MEDOID_CAP' else R.NEWEST) and p['transaction_sha256']==R.sha(Path(__file__).resolve()),'wrong reviewed operation')")
    with out.open('x') as f:f.write(s)
    print(hashlib.sha256(s.encode()).hexdigest())
if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))
