"""Verify deployed sources, read admission receipts, and admit an R45 candidate."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.r45.runtime import digest,write,source_hashes
from research.r45.portable_data import _permutation

def main(a):
    p=a.base/'admission'
    identity=json.loads(Path('research/r45/upstream_identity.json').read_bytes())
    package=importlib.metadata.distribution('lightly-train').locate_file('lightly_train')
    hashes={k:digest(package/k) for k in identity['files']}
    assert hashes==identity['files'],'Installed wheel differs from audited upstream'
    rows=[json.loads(x) for x in (p/'updates.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows]==[1,2,3,4,5]
    assert [r['microbatches_this_process'] for r in rows]==[16,32,48,16,32],'process 1 = 3 updates, restored process = 2'
    for r in rows:
        assert r['adam_steps']==[r['step']]==[r['scheduler_step']]==[r['ema_updates']]
        assert all(v>0 for v in r['grad_norms'].values())
        if r['step']>1:assert all(v>0 for v in r['probe_delta'].values())
        assert r['loss']>0 and r['peak_reserved_mib']<8151
    # Consumed sample position: contiguous across the pause, canonical SHA permutation order.
    samples=[x for r in rows for x in r['samples']]
    assert [x[0] for x in samples]==list(range(80)),'ordinals must be contiguous over the pause'
    order=_permutation(1400,45,0)
    assert [x[1] for x in samples]==order[:80],'sample ids differ from canonical permutation'
    assert [r['consumed_samples'] for r in rows]==[16,32,48,64,80]
    assert all(v==0 for v in rows[0]['lr_used']), 'Expected native quadratic warmup starts at zero'
    assert all(v>0 for v in rows[1]['lr_used'])
    # Scheduler/LR continues: step 4 uses the LR that step 3 scheduled, not a restarted warmup.
    assert rows[3]['lr_used']==rows[2]['lr_next'],'LR clock restarted after restore'
    checks=[json.loads(x) for x in (p/'replay_check.jsonl').read_text().splitlines()]
    assert len(checks)==2 and all(c['main_process_equals_worker'] for c in checks) and [c['ordinal'] for c in checks]==[0,48]
    pause=json.loads(next(p.glob('pause_complete.json.before-resume-*')).read_bytes())
    restored=json.loads((p/'restore_receipt.json').read_bytes())
    assert restored['step']==2 and pause['optimizer_steps']==3 and pause['consumed_samples']==48 and restored['rng_restored']
    assert restored['checkpoint_sha256']==pause['checkpoint_sha256'],'restored a different checkpoint than the paused one'
    assert restored['sampler']['cursor']==48 and restored['param_identity_checked']==677 and restored['optimizer_exact']
    # Source identity: checkpoint was written by exactly the deployed sources (portable schema).
    # Only files that shape training/restore bind the checkpoint; acceptance, scoring and
    # launcher scripts may change without invalidating it.
    bound=['runtime.py','portable_data.py','state_audit.py','protocol.json','upstream_identity.json']
    now=source_hashes()
    for src in (restored['checkpoint_sources'],restored['resume_sources']):
        assert {k:src[k] for k in bound}=={k:now[k] for k in bound},'deployed training sources differ from the checkpoint writer'
    # Historical best survives restore: validated at update 2, restored before the later validations.
    assert pause['best'] and pause['best']['step']==1 and pause['best_archive'] and restored['best_restored']['step']==1
    best=json.loads((p/'best_record.json').read_bytes())
    assert best['value']>=pause['best']['value'],'restored best was lowered'
    loads=[json.loads(x) for x in (p/'load_receipts.jsonl').read_text().splitlines()]
    assert len(loads)==2
    assert all(not any(r[k] for k in ['missing','different','unexpected','native_missing','native_unexpected']) for r in loads)
    assert json.loads((p/'train_complete.json').read_bytes())['steps']==5
    export=json.loads((p/'export/report.json').read_bytes())
    assert export['images']==4 and export['raw_pairs_per_image']==3600 and export['checkpoint_step']==5
    assert export['candidate_sha256']==digest(p/'export/candidates.json.gz')
    # Each interval also contains the previous step's native save/validation and, after
    # restore, process warmup. Only step 2 follows two plain optimizer boundaries.
    times=[r['seconds_since_previous_update'] for r in rows if r['step']==2]
    seconds=statistics.mean(times)
    result=dict(status='accepted',model=a.size,resolution=1024,batch=1,accumulate=16,effective_batch=16,
                optimizer_updates=5,real_microbatches=80,precision='bf16-mixed',amp_skips=0,
                no_scaler=True,ema_and_scheduler_aligned=True,
                peak_allocated_mib=max(r['peak_allocated_mib'] for r in rows),
                peak_reserved_mib=max(r['peak_reserved_mib'] for r in rows),
                measured_update_seconds=times,mean_update_seconds=seconds,images_per_second=16/seconds,
                projected_train_hours_without_validation=6300*seconds/3600,
                installed_upstream_sha256=hashes,pretrained=json.loads((p/'pretrained.json').read_bytes()),
                source_sha256=source_hashes(),pause=pause,restore=restored,export=export,
                limitation='Windows same-platform restore only; Linux restore and cross-OS CUDA numerics are verified at migration, not here')
    write(p/'accepted.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['installed_upstream_sha256','source_sha256','export','pretrained','restore','pause']},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--size',required=True)
    main(p.parse_args())
