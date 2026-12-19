"""Make a scoped one-shot EDGE R1 admission from existing narrow batch control."""
from pathlib import Path
import sys
src_path, out_path=map(Path,sys.argv[1:])
s=src_path.read_text()
s=s.replace("ALLOWED={MED:'MEDOID',C4:'C4',CAPMED:'MEDOID_CAP'}", """EDGE='clean1400-edge320-20261219a-r1'
EDGE_AUTH='Sentinel_0f90d533010881919ef6a22248a4a131'
EDGE_SPEC='e8171b1225d3981494db5e5f256a794cd763806ee8bdcbecd62002811bfb7a21'
EDGE_READY='3dfada39b41d621f87b0578cdbb4813d858272b0427d18ce727a8069361cf1b6'
EDGE_PRIOR='19e69198a4c727b26d5009107debe9d3d9bbd7b490e656fd938b8cf5aff31d0d'
ALLOWED={EDGE:'EDGE_RESUME'}
def expected_auth(role):
    if role!='EDGE_RESUME':raise RuntimeError('edge-only scoped command')
    return EDGE_AUTH

def edge_spec(q,p,m):
    old=named(q,EDGE.removesuffix('-r1'))
    R.require(old['status']=='failed' and old['release_proof']['safe'] and
          old['formal_terminal']['kind']=='fresh' and old['formal_terminal']['sha256']==EDGE_PRIOR,
          'scope is only the known old zero-GPU admission failure')
    hist=R.rd(R.check(Path(old['formal_terminal']['path']),EDGE_PRIOR))
    R.require(hist['outcome']=='ENGINEERING_STOP' and hist['verified_gpu_release'] is True
          and not hist['gpu_lock_s'] and hist['feature_sha'] is None and
          hist['cpu_s']==8.045933 and abs(hist['wall_s']-29.05432860692963)<1e-7, 'prior cost differs')
    z=verified_visual_cpu_closed(q,p,m,all_sections=True)
    R.require(z['section']==3 and z['disposition']=='CPU_TERMINAL',
          'require actual visual prefix and separately completed third CPU tail')
    d=ROOT/'runs/research'/EDGE
    s=R.rd(R.check(d/'fifo-spec.json',EDGE_SPEC))
    R.check(d/'ready.json',EDGE_READY)
    R.require(s['id']==EDGE and s['after']==[L] and s['gpu'] is False and
       p['spec_sha256']==EDGE_SPEC and not any((d/x).exists() for x in ('claimed','extract-terminal.json','feature.json','strips.npy','score-terminal.json')),
       'frozen unattempted edge continuation mismatch')
    proof=R.rd(d/'resume-owner-permit.json')
    R.require(proof==dict(owner_approval=EDGE_AUTH,prior_attempt_sha256=EDGE_PRIOR),
          'missing exact second user approval and previous native terminal')
    # The study's actual independent SOURCE verifier checks copied native assets,
    # support files, held L E7 lineage and exact freeze before any GPU work.
    code=d/'source'
    sys.path.insert(0,str(code))
    try:
        a=importlib.util.spec_from_file_location('verified_edge_r1_dispatch',code/'dispatch.py')
        j=importlib.util.module_from_spec(a);a.loader.exec_module(j)
        j.ready()
        j.boundary.verify(ROOT,d/'boundary-authority.json',d/'l-release-admission.json',q)
        h=j.module('edge_r1_host_read_only',j.HOST);v=h.snapshot()
        envelope=h.plan(v,memory_limit=5<<30,minimum_memory=5<<30,minimum_available=8<<30,swap_limit=0,requested_swap=0)
        R.require(envelope is not None, 'live host admission denied; keep manual hold; let original lease expire')
    finally:
        sys.path.pop(0)
    return s
""")
s=s.replace("(CAP_AUTH if role=='MEDOID_CAP' else R.NEWEST)", "expected_auth(role)")
s=s.replace("(CAP_AUTH if p['role']=='MEDOID_CAP' else R.NEWEST)", "expected_auth(p['role'])")
needle="    if role=='MEDOID':\n        spec=md_spec(p)"
assert s.count(needle)==1
s=s.replace(needle, """    if role=='EDGE_RESUME':
        R.require(ord==13 and not any(x['spec']['id']==EDGE for x in q['tasks']),
                  'exact physical visual recovery slot no longer available')
        spec=edge_spec(q,p,m)
        z['tasks'].append(dict(spec=spec,status='queued',stage=0,added=time.time(),logical_slot=168,attempt_ordinal=ord,
               edge_resume_owner=EDGE_AUTH, previous_attempt_terminal_sha256=EDGE_PRIOR))
    elif role=='MEDOID':
        spec=md_spec(p)""")
# Remove all residual alternate work branches from this edge-specific entry.
a=s.index('    elif role==\'MEDOID\':')
b=s.index('    m.validate(spec);b=hold_spec',a)
s=s[:a]+s[b:]
s=s.replace("'require actual independent cap/resume review'","'require actual independent cap/resume review'")
out_path.write_text(s)
compile(s,str(out_path),'exec')
