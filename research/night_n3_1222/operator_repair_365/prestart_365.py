"""Single-use, exact #365 authorization serialization repair. No generic retry."""
import os,json
from pathlib import Path
from admission import checked_read,digest

OLD='dot-night-1222-n3-rp9-cuda-admit-a'
POS=365
SUMS={
 'old_spec_sha256':'716d340265050280e01cca6bebf19370c18d131d3cb89ab32a824e5f950609cb',
 'old_permit_sha256':'1d19c6501572d5f57af431c6970a0cb9797d1287bf06daebbe7a1bd16a4d1808',
 'stderr_sha256':'5715a29f6661b800cbe8d5184f4947802e3bbbc5fba85c12f10adcfcbbccf64a',
 'result_sha256':'58a1dd77772843d308b6bcf85c4574d3425b965c70d80cda8cf151f0f2664f01',
}
def build(q,root):
 root=Path(root); row=q['tasks'][POS-1]; a=root/'smoke/a/attempt-r00'; t=a/'train'; ar=root/'automation'; n='A-pilot1'
 r=row.get('release_proof',{}); k=r.get('kernel_gpu_lock',{})
 if (row['spec']['id']!=OLD or row['spec']['directory']!=str(t) or row['status']!='failed'
     or row.get('task_outcome')!='ENGINEERING_FAILURE' or row.get('exit_code')!=1 or row.get('failed_stage')!=n
     or row.get('stage')!=0 or row.get('pid') is not None or not r.get('safe') or not k.get('safe')
     or k.get('kernel_reacquired_after_prior_handle_closed') is not True or row.get('formal_terminal',{}).get('kind')!='missing'):
  raise ValueError('historical #365 out of exact repair scope')
 files={'old_spec_sha256':ar/'specs'/(OLD+'.json'),'old_permit_sha256':ar/'smoke-permits'/(OLD+'.json'),
        'stderr_sha256':t/(n+'.stderr.log'),'result_sha256':t/(n+'.result.json')}
 if any(digest(checked_read(files[name]))!=sha for name,sha in SUMS.items()):raise ValueError('historic bytes changed')
 lk=Path.home()/'projects/mmd/runs/ops/mmd-next-stage-20261209.gpu.lock'
 ls=lk.stat()
 if row['spec']!=json.loads(checked_read(files['old_spec_sha256'])) or row['formal_terminal'].get('path')!=str(a/'admission.json') or k.get('inode')!=[ls.st_dev,ls.st_ino]:
  raise ValueError('historical frozen native spec, terminal path, or GPU inode differ')
 result=json.loads(checked_read(files['result_sha256']))
 if result.get('run_token')!=row.get('run_token') or result.get('exit_code')!=1 or checked_read(t/(n+'.stdout.log')):
  raise ValueError('prestart phase evidence mismatch')
 zero=[a/x for x in ('first-update-boundary.json','first-update-committed.json','steps.jsonl','admission.json')]
 zero += [t/'fit-rolling.json',a.parent/'admission.json']
 if any(os.path.lexists(x) for x in zero) or list(t.glob('step-*')):raise ValueError('attempt reached actual execution')
 return dict(schema='N3_R5_EXACT_365_PRESTART_REPAIR_V1',previous_dispatch_id=OLD,native_position=POS,
  native_exit_code=1,native_stage=n,native_row_sha256=digest(json.dumps(row,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()),
  **SUMS,successful_updates=0,no_native_export=True,reason='V5_SMOKE_AUTHORIZATION_SERIALIZATION_MISMATCH',
  repair_authorization='Sentinel_dd176ebedc3c819198b1089d0cdd7ae0')
