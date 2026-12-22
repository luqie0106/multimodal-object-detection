import json,sys,hashlib
from pathlib import Path
from admission import put
from runtime import AUTH,REV
from upstream import GROUPS,CONTRACT,SOFT_WINDOW
H=Path.home(); W=H/'projects/mmd'; D=H/'.local/share/mmd-q-ssd-20261221/cli-night-1222'; N=D/'n3-reppoints'
OUT=Path(sys.argv[1]).resolve(strict=True)
def sh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
hashes=dict(T='d8d565e11dda7c4b616460984f020323f8bad8a08a726e0f2bc7f5d806457bf6',
 C='4a419096808187bc8339d2e94390b8ab17b1180e1badb271c2b3f5ab6b1d1ba8',
 H='fbcae4239a1105f84e51ebcbd5c69f30248041787ad5784816fd604e70b9d803',
 S='9c4e9739b4bf586a28eb3287c0bb316fd78664191b94a9b244bbfeb70b80f252')
groups={}
for g,aa in GROUPS.items():
 out={}
 if g.startswith('N1'):
  for a in aa:
   s=D/'n1-freeanchor'/'code'/f'spec-{a}-r5.json'
   assert sh(s)==hashes[a]
   out[a]=dict(arm=a,spec_path=str(s),spec_sha256=hashes[a],task_id='dot-night-1222-n1-freeanchor-'+a.lower(),
               family='n1-freeanchor',score_path=str(D/'n1-freeanchor'/'formal'/a/'score/complete.json'))
 groups[g]={'arms':out}
policy=OUT/'upstream.json'
put(policy,dict(schema='N3_R5_UPSTREAM_ARTIFACT_POLICY_V1',contract_commit=CONTRACT,schedule_authority=SOFT_WINDOW,groups=groups))
sources={'manifest_runtime':Path(__file__).parent/'runtime.py','spec':N/'code/r5-spec-v5.py',
         'engine':N/'code/n3-formal-v5.py','entry':N/'code/r5-entry-v5.sh','score':D/'scoring/n3/score_n3.py',
         'gate':D/'scoring/n3/n3_gate.py','trace':D/'scoring/n3/n3_trace.py'}
assert sh(sources['spec'])=='4636f26419318e72573378b9de52b0b96ba4f55d40eaec87a23b21b4a0517599'
assert sh(sources['engine'])=='7640b6512af8bc941b88b284dd5a045b5c07d4825252d3a77832a43f357744ab'
assert sh(sources['score'])=='f072ee338f13349924c3d7c40fe468d32f40bb6670c9baba2c424b7834ca59da'
config=OUT/'dry-config.json'
put(config,dict(schema=REV,authority=AUTH,upstream_contract=CONTRACT,soft_schedule_authority=SOFT_WINDOW,
    mode='fixture',native_state=str(W/'runs/ops/training-queue/state.json'),
    native_q_argv=[str(W/'runs/ops/training-queue/q')],research_root=str(N),project_root=str(W),
    sources={k:dict(path=str(p),sha256=sh(p)) for k,p in sources.items()},
    upstream_policy=dict(path=str(policy),sha256=sh(policy)),
    known_cpu_service_names=[f'mmd-night-n{i}-{a.lower()}-h600-cpu-1222.service'
                             for i,aa in [(1,'TCHS'),(2,'OCTS')] for a in aa],
    budget={p:dict(seconds=90*60,bytes=12*2**30,archive_reserve_seconds=60*60) for p in 'ab'},
    cpu_admission={p:sh(N/'cpu'/p/'admission.json') for p in 'ab'}))
print(sh(config))
