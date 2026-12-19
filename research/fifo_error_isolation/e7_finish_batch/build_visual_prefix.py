"""Build reviewed visual prefix version accepting only exact R16 reconciliation
and optional fully closed separately approved one Medoid turn. No state I/O."""
import hashlib,sys
from pathlib import Path

BASE='89bda3fd7f335470fa93c1ed3f4baf25273796c1ffad04955edbf7440da93482'

def edit(s,a,b):
    if s.count(a)!=1:raise ValueError('unexpected frozen visual source '+a[:120])
    return s.replace(a,b,1)

def build(source,out):
    data=source.read_bytes()
    assert hashlib.sha256(data).hexdigest()==BASE
    s=data.decode()
    s=edit(s,"KEY='owner_e7_visual_after_production_v1'",'''KEY='owner_e7_visual_after_production_v1'
R16_RECONCILE=Q/'e7-r16-monitor-guard-20261219a/r16-release-proof.json'
R16_SHA='649e335f528497285368a8f46f01eafcdd94423e7d87dbbf148de490c376189e'
R16_T='d9a6ff24e93fdfe0c7a957346725c7c0100d96359c5e524637e99d1b6667d54d'
MEDOID_REPAIR='p2-medoid-lb-realhs-20261218a-after-e7-order-repair'
MEDOID_HOLD='e7-approved-batch-hold-after-medoid-20261219a'

def confirmed_r16_false_monitor_fence(state,row):
    if row.get('release_proof',{}).get('safe') is True:return True
    p=state.get('e7_r16_monitor_release_reconciliation_v1',{})
    if not (row['spec']['id']==KEEP[169] and row['status']=='interrupted'
         and row['task_outcome']=='RESOURCE_RELEASE_UNVERIFIED'
         and row['exit_code']==0 and row['formal_terminal']['sha256']==R16_T
         and p.get('proof_sha256')==R16_SHA and p.get('previous_r16_terminal')==R16_T
         and p.get('next')==P_END):return False
    v=rd(check(R16_RECONCILE,R16_SHA))
    return (v['historical_row_status_never_rewritten'] is True
        and v['source_terminal_sha256']==R16_T and not v['gpu']['compute_apps'])

def early_medoid_rows(state,rows):
    if len(rows)==176:return []
    if len(rows)!=178:raise ValueError('unexpected task outside closed Medoid prefix')
    pair=rows[176:178]
    want=(MEDOID_REPAIR,MEDOID_HOLD)
    if tuple(t['spec']['id'] for t in pair)!=want:
        raise ValueError('only the reviewed Medoid/marker may precede visual')
    for i,t in enumerate(pair,5):
        if (t.get('logical_slot'),t.get('attempt_ordinal'))!=(168,i) or t['status'] not in TERMINAL or not t.get('release_proof',{}).get('safe'):
            raise ValueError('earlier Medoid / admin hold not formally released')
    h=state.get('owner_e7_finish_approved_batch_v1',[])
    if len(h)!=1 or h[0]['role']!='MEDOID' or (h[0]['subject'],h[0]['barrier'])!=want:
        raise ValueError('wrong initial separately approved production prefix')
    if pair[-1]['status']!='done' or pair[-1].get('formal_terminal',{}).get('kind')!='fresh':
        raise ValueError('Medoid native hold marker not completed')
    marker=pair[-1]['formal_terminal'];v=rd(check(Path(marker['path']),marker['sha256']))
    if v['outcome']!='COMPLETE' or v['role']!='CONTROL_ONLY_MANUAL_PAUSE' or v['for_subject']!=MEDOID_REPAIR:
        raise ValueError('different completed administrative stop')
    return pair''')
    s=edit(s,"    if len(all_)!=176 or old.get('task_holds') or any((k in old) for k in (KEY,)):",
                  "    extra=early_medoid_rows(old,all_)\n    if old.get('task_holds') or any((k in old) for k in (KEY,)):")
    s=edit(s,"    if [r['spec']['id'] for r in named_slots]!=list(expected_prod) or [r['attempt_ordinal'] for r in named_slots]!=[1,2,3,4]:",
                  "    if [r['spec']['id'] for r in named_slots[:4]]!=list(expected_prod) or [r['attempt_ordinal'] for r in named_slots[:4]]!=[1,2,3,4] or named_slots[4:]!=extra:")
    s=edit(s,"    if not all(r.get('release_proof',{}).get('safe') for r in named_slots):",
                  "    if not all(confirmed_r16_false_monitor_fence(old,r) for r in named_slots):")
    s=edit(s,"    s['tasks'][172].update(logical_slot=168,attempt_ordinal=5,owner_visual_batch=plan_sha)",
                  "    s['tasks'][172].update(logical_slot=168,attempt_ordinal=5+len(extra),owner_visual_batch=plan_sha)")
    s=edit(s,"    for i,x in enumerate(ordered[1:],6):", "    for i,x in enumerate(ordered[1:],6+len(extra)):")
    a="""            if not path.parent.name.startswith(CROP+'-') or item['sha256'] in (OLD_CROP_SHA,SYNCHRONOUS_CROP_SHA) or spec['id']!=CROP:
                raise ValueError('wrong independent original-ID crop replacement (old synchronous entry forbidden)')"""
    b="""            crop=ROOT/'runs/research/clean1400-crop-verifier-20261219a-async-v3/fifo-spec.json'
            if (path!=crop or item['sha256']!='71a561219d798cc9eae284cae2398d4c02fb46e3b5972bb583c78a23082a8c4a'
                or spec['id']!=CROP or signature[-2:]!=['dispatch-gpu','9de52183030941f272d7d9532ba6560e5ea74390195bffe81f013948b5201235']):
                raise ValueError('only actual reviewed §1 asynchronous extraction; not old synchronous source')
            t=spec['protected_cpu_tail']
            if (t['entry']!=signature[-3] or t['gpu_lock']!=str(LEASE)
                or t['sha256']!='44f8c4a49417b743d017f8fb90fe2cc422782a2fab1a291d449dd73c02525b3b'
                or t['units']!=[item['cpu_unit']]):
                raise ValueError('wrong scope or protected §1 CPU tail')
            check(Path(t['entry']),t['sha256'])"""
    s=edit(s,a,b)
    with out.open('x') as f:f.write(s)
    print(hashlib.sha256(s.encode()).hexdigest())

if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))
