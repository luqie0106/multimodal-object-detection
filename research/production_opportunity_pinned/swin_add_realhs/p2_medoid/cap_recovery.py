"""Exact #177 continuation. No old predictions/actions rebuilt and no old file mutated."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import time

from sealed import ROOT, RUN, read, check, atomic, LIM, sha, ORIGINAL_ID

PRIOR_ID=ORIGINAL_ID+'-after-e7-order-repair'
PRIOR=ROOT/'runs/production'/PRIOR_ID
NEW_APPROVAL='Sentinel_1af5c82a822c8191b03b4c31d0cabd77'
PRIOR_SOURCE='45b30ed186b274fee36261714525361df0cd4996'
PRIOR_HASHES={
 'complete.json':'1643196ec78bf4f53c445ffded8cc16cc2d9201a0a9e08f10513d7302cbfcb0d',
 'service.json':'62bbe8865a14f26d77350ecf9abd71fbde2f090362250ad4dc21c1cb9fb854cf',
 'predecessor.json':'cad9dbd2ed552ff2c8f6b6cfdf6d1d6ae5e1e3751e7cb332e606e08394a3f108',
 'fifo-spec.json':'26d120414040e44e934f2f137476346d3c0cb9647a862f08eb165f0a33a37f78',
 'anchor.json':'0efc526ecf91deaefa0d537f6af952adc538ddb77ee8473271a73af86fd71916',
 'fusion.json':'2ab44df2828dc63b08c6a0333e8a0a34af7bec5886530df223e8eed1dc981ef7',
 'p2_s0.json.gz':'2c55ab48be545b5c42ed875726e5fd9400ac75b45c0b830119bd1e22b98c4358',
 'fixed-seat-audit.json.gz':'5f3723a0c77979b38f3da14aa1d3732a0d7c4069f2936445f7f1ed82fc724b57',
 'prompt-plan.json':'9d9b8af41491eba5962875dca0a3f83de7795c81702add6f930410c988f4d2f0',
 'sam_admission.json':'95569798a1ef0c438fc15c8e6d780e1c791297ffd10d6f9fe6b9892b87cc2d4c',
}
COPY=('anchor.json','fusion.json','p2_s0.json.gz','fixed-seat-audit.json.gz','prompt-plan.json')
CACHE_DIGEST='e32c3d9d4189bf6d4d98fd88f1572ac667b6d7d0fb4386b8bfd0995dad645a44'
PRIOR_GPU=10.586346213007346
PRIOR_CPU=523.824195
PRIOR_WALL=545.5864037629217
PRIOR_DISK=12853248
# One cumulative debit, contains the previous attempts booked in #177.
DEBIT={'cpu_s':526.,'wall_s':548.,'disk_bytes':14<<20,'gpu_s':PRIOR_GPU}
PRIOR_PROJECTION=647.4837751075592
PREFIX=32
FIRST={'images_encoded':17,'new_unique_prompts':28,'rows_new':45,'rows_lb_cache':3155}
TOTAL={'images_encoded':840,'new_unique_prompts':2629,'new_rows':3611}
FUTURE={'images_encoded':823,'new_unique_prompts':2601,'rows_new':3566}
CAP=LIM['gpu_total_s']-DEBIT['gpu_s']


def canonical(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def check_prior():
    for k,h in PRIOR_HASHES.items():check(PRIOR/k,h)
    z=read(PRIOR/'complete.json');s=read(PRIOR/'service.json')
    assert (z['source'],z['outcome'],z['exit_code'],z['accounting_complete'])==(PRIOR_SOURCE,'ENGINEERING_STOP',1,True)
    assert z['limits']==dict(LIM,gpu_total_s=600) and z['reserved_cuda_is_telemetry'] is True
    assert (z['cpu_core_seconds'],z['wall_seconds'],z['gpu_lock_seconds'],z['disk_bytes'])==(PRIOR_CPU,PRIOR_WALL,PRIOR_GPU,PRIOR_DISK)
    assert z['package'] is None and z['swap_max']==0 and z['no_auto_submit'] is True
    assert all(z['assets'][k]==PRIOR_HASHES[k] for k in (*COPY,'sam_admission.json'))
    assert (s['source'],s['service_exit'],s['dispatch_exit'],s['complete_sha'])==(PRIOR_SOURCE,1,1,PRIOR_HASHES['complete.json'])
    assert s['unit']=='mmd-'+PRIOR_ID+'.service'
    assert 'SAM projected beyond fixed hard budget' in (PRIOR/'sam.log').read_text()
    assert not (PRIOR/'sam.json').exists() and not (PRIOR/'delivery').exists()
    p=read(PRIOR/'sam_admission.json')
    assert p['images']==PREFIX and p['passed'] is False and p['projected_s']==PRIOR_PROJECTION and p['counts']==FIRST
    assert p['projected_s']>p['remaining_s']
    plan=read(PRIOR/'prompt-plan.json')
    assert {k:plan[k] for k in TOTAL}==TOTAL and len(plan['per_image'])==840
    assert DEBIT['cpu_s']>=PRIOR_CPU and DEBIT['wall_s']>=PRIOR_WALL and DEBIT['disk_bytes']>=PRIOR_DISK
    # Keep ample fresh process/baseline verification reserve; unchanged global hard limits.
    assert CAP>PRIOR_PROJECTION+60 and LIM['wall_s']-DEBIT['wall_s']>CAP+60
    assert LIM['cpu_s']-DEBIT['cpu_s']>PRIOR_PROJECTION+90
    return z,p,plan


def cache_manifest(directory,ordered_ids,plan):
    names=Path(directory)/'images'
    members=list(names.iterdir())
    assert all(x.is_file() and not x.is_symlink() and x.suffix=='.npz' for x in members)
    pins={x.stem:sha(x) for x in members}
    assert set(pins)==set(list(ordered_ids)[:PREFIX])&set(plan['per_image']) and len(pins)==17
    assert canonical(pins)==CACHE_DIGEST
    assert sum(plan['per_image'][s]['new_rows'] for s in pins)==FIRST['rows_new']
    assert sum(plan['per_image'][s]['new_unique'] for s in pins)==FIRST['new_unique_prompts']
    return pins


def atomic_copy(source,target,digest):
    assert not target.exists()
    tmp=target.with_name(target.name+'.copy')
    with source.open('rb') as src,tmp.open('xb') as out:
        shutil.copyfileobj(src,out)
        out.flush();os.fsync(out.fileno())
    check(tmp,digest)
    tmp.rename(target)


def verify_metadata_in_tree():
    """Cheap prior receipt validation and exact file hashes. Doesn’t open any NPZ arrays."""
    z,admission,plan=check_prior()
    ident=read(check(ROOT/'runs/data/mmd-test1000-identity/identity.json',
              read(RUN/'source/sam-contracts.json')['identity_sha']))
    order=[Path(s).stem for s in ident['official_visible_ids']]
    pins=cache_manifest(PRIOR/'geometry-cache',order,plan)
    return dict(prior_terminal_sha256=PRIOR_HASHES['complete.json'],prior_admission=admission,
                mask_prefix_manifest_sha256=CACHE_DIGEST,mask_prefix_images=len(pins),prefix_mask_rows=FIRST['rows_new'],
                fresh_prompts=FUTURE,remaining_budget_s={'gpu':CAP,'cpu':LIM['cpu_s']-DEBIT['cpu_s'],
                'wall':LIM['wall_s']-DEBIT['wall_s']},expected_existing_no_complete_sam=True)
