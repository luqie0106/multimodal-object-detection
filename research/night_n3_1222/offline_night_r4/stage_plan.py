from pathlib import Path
import os,sys,hashlib,json,shutil
root=Path.home()/'.local/share/mmd-q-ssd-20261221/cli-night-1222'
w=Path.home()/'projects/mmd'; p=Path(__file__).resolve().parent
t=root/'n3-reppoints/automation-release-c90e6fb5'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def ref(f,s=None):
 a=sha(f)
 if s is not None and a!=s:raise ValueError((f,a,s))
 return {'path':str(f),'sha256':a}
def write(f,o):
 with f.open('x') as w0:json.dump(o,w0,sort_keys=True,indent=2);w0.write('\n');w0.flush();os.fsync(w0.fileno())
lib=p/'lib';lib.mkdir(mode=0o700); (p/'state').mkdir(mode=0o700,exist_ok=True)
for n in ('admission','priority','receipts','event_bridge','decision','budget'):
 shutil.copyfile(t/(n+'.py'),lib/(n+'.py'))
ops=w/'runs/ops/training-queue'
rfc=ops/'deploy-queue-restart-20261220a-r5/queue.py'
score=ref(root/'scoring/score_night_custody_r3.py','12345eaf0fda990a5e40b6af0a573eedddb747b7b730cde7639790634a991a5f')
profile_permit=ref(root/'n2/permits/dot-night-1222-n2-mask-density-profile-r3.json','87d557f58283e22133e365fd67ee5b0ea8ac6465ab433d1a72ba938f5166c416')
s=dict(H=ref(root/'n1-freeanchor/code/spec-H-r5.json','fbcae4239a1105f84e51ebcbd5c69f30248041787ad5784816fd604e70b9d803'),
 S=ref(root/'n1-freeanchor/code/spec-S-r5.json','9c4e9739b4bf586a28eb3287c0bb316fd78664191b94a9b244bbfeb70b80f252'),
 PROFILE=ref(root/'n2/density-profile-fifo-spec.json','d63ef20f7d70e3331cdf4388c8966dadc112884824b7adc0231b53c097de1921'))
sources={n.stem:ref(n) for n in lib.glob('*.py')}
sources['runtime']=ref(p/'night_relay.py')
sources['n2_chain']=ref(p/'n2_night_chain.py')
sources['n2_group_admission']=ref(root/'n2/source-group-r3/n2_group_admission_r4.py','19410af884a8d9b5b95cad92281e24facf369c8673e9fb11bd8cf8ea03648032')
sources['native_worker']=ref(rfc,'8fefcaa760a3e1076fabf1aa4dc66a223554c1031d650ddb61b90bd9cb665733')
sources['old_score']=score;sources['supplemental_permit']=profile_permit
o=dict(authority='Sentinel_deae65d2b3848191971398b647eb610e',mode='live-local',schema='MMD_NIGHT_N1_N2_BOUND_LOCAL_RELAY_V1',
 project=str(w),night_root=str(root),durable_state=str(root/'night-handoff-37f6df67'/'state'),native_state=str(ops/'state.json'),q=str(ops/'q'),native_q_sha256=sha(ops/'q'),
 score=score['path'],score_sha256=score['sha256'],sources=sources,specs=s, profile_permit_path=profile_permit['path'],profile_permit_sha256=profile_permit['sha256'],
 profile_smoke_terminal_sha256='95fa2da3fdd5ab155f965f471fe2ce38603913e0d06498858536d131f8fb1a6d')
cfg=p/'plan.json'; write(cfg,o);h=sha(cfg)
unit=p/'mmd-night-n1-n2-local-relay.service'
pp=Path.home()/'miniconda3/envs/fusion/bin/python'
unit.write_text(f'''[Unit]
Description=MMD existing R5 night evidence handoff (no GPU scheduler)
After=mmd-training-queue.service
StartLimitIntervalSec=1min
StartLimitBurst=4

[Service]
Type=exec
WorkingDirectory={w}
ExecStart={pp} -Bu {p/'night_relay.py'} {cfg} {h} follow
Environment=CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
Nice=19
IOSchedulingClass=idle
Restart=on-failure
RestartSec=3s
WatchdogSec=0
RuntimeMaxSec=infinity

[Install]
WantedBy=default.target
''')
print(h,sha(unit),p)
