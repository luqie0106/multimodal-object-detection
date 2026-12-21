"""Read already-located D receipts and emit ONLY aggregations. Do not load models/labels."""
from pathlib import Path
import argparse,hashlib,json
a=argparse.ArgumentParser();a.add_argument('runtime',type=Path);x=a.parse_args().runtime
def r(p):return json.loads(p.read_bytes())
d=x/'cpu-acceptance';rr={}
for k in ('D-T','D-S'):
    q=d/k
    v={}
    for n in [7001,7002]:
        c=q/'checkpoints'/f'step-{n}'
        w=r(c/'written.json');p=r(c/'verified.json')
        vals=(q/w['log']).read_text().splitlines()
        row=json.loads(vals[0]);assert len(vals)==1 and row['step']==p['step']==n and w['sha']==p['sha'] and w['pid']!=p['pid']
        if n==7002:assert row['actual_first']['restored_next_batch_matches']
        v[str(n)]=dict(step=n,shape=row['actual_first']['shape'],restore_next_batch_verified=row['actual_first']['restored_next_batch_matches'],
            main_aux_and_ema_changes=row['actual_first']['main_aux_and_ema_changes'],batch_identity_sha=row['actual_first']['batch_fingerprint'],
            main_semantic_slots=p['adamw_slots'],base_state_tensors=p['base_count'],aux_state_tensors=p['aux_ema_count'],aux_optimizer_slots=p['aux_adamw_slots'],
            real_train_losses=row['loss'],main_lr=row['lr'],aux_lr=row['aux_lr'],elapsed_update_s=row['time_s'],peak_producer_rss_gib=w['peak_process_rss_gib'],
            two_distinct_processes=(w['pid']!=p['pid']),sha256=p['sha'])
    ex=r(q/'cpu-export.json');assert ex['main_checkpoint_sha256']==v['7002']['sha256'][0] and ex['detail_checkpoint_sha256']==v['7002']['sha256'][1] and ex['detail']['calls']==2
    rr[k]=dict(actual_updates=v,cpu_native_inference=ex)
for n in ('7001','7002'):
    assert rr['D-T']['actual_updates'][n]['batch_identity_sha']==rr['D-S']['actual_updates'][n]['batch_identity_sha']
    assert rr['D-T']['actual_updates'][n]['main_lr']==rr['D-S']['actual_updates'][n]['main_lr']
print(json.dumps(dict(outcome='D_BOTH_REAL_CPU_UPDATE_RESUME_AND_EMA_NATIVE_PATH',both_arms_same_two_actual_train1400_batches=True,
    label_rows_or_ids_disclosed=False,gpu_used=False,gpu_rng_live_restore_tested=False,H600_full_export_scored=False,evidence=rr),indent=1,allow_nan=False))
