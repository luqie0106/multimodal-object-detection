"""Admission of the sealed RF B-score serialization-only repair; no candidate data read."""
from pathlib import Path
import json
import subprocess
from sealed import ROOT, RUN, SOURCE, sha

A=ROOT/'runs/research/rf2-a-to-f-20261216a'
REPAIR=ROOT/'runs/research/rf2-a-to-f-20261216a-report-repair'
AUNIT='mmd-rf2-a-to-f-20261216a.service'
RUNIT='mmd-rf2-b-report-repair-20261216a.service'
ANCHOR_INV='c4ad4c4462b8462b8f257be12c44f572'
MODEL_SOURCE='af2e77b3fa1276154eba1d060e4e665cf70e7624'
APPROVAL='Sentinel_ca1cb36ec8948191bf631a5a6975a50b'
GATES={'point','two_pos_intervals','four_folds','mAP10',
       *(f'{k}_{i}' for i in range(2) for k in ('AP50_safe','AP95_safe','Strict_sum'))}

def read(p):
    return json.loads(p.read_text())

def show(unit):
    raw=subprocess.check_output(['systemctl','--user','show',unit,'-p','ActiveState','-p','SubState','-p','MainPID',
                             '-p','Result','-p','ExecMainStatus','-p','InvocationID'],text=True,timeout=8)
    return dict(x.split('=',1) for x in raw.splitlines() if '=' in x)

def verdict():
    path=REPAIR/'verified.json'
    rec=read(path)
    result=REPAIR/'result.json'
    proof=dict(approval=APPROVAL,repair_verified_sha256=sha(path),A_result_sha256=sha(result),
               A_log_sha256=sha(A/'run.jsonl'))
    assert rec['status']=='RECOVERED_FROZEN_STOP'
    assert rec['original_run_sha256']==proof['A_log_sha256']
    assert rec['original_Bscore_sha256']==sha(A/'B-score.log')
    assert rec['result_sha256']==proof['A_result_sha256']
    assert rec['original_exit_code']==1 and rec['recovered_exit_code']==0
    assert rec['no_retrain'] is True and rec['no_new_forward'] is True
    d=read(result); checks=d['checks']
    assert set(checks)==GATES and all(type(v) is bool for v in checks.values())
    assert d['verdict']=='STOP' and not all(checks.values())
    for u in (AUNIT,RUNIT):
        z=show(u)
        assert z['MainPID']=='0',z
        if u==AUNIT:
            assert z['ActiveState'] in ('inactive','failed') and z['InvocationID'] in ('',ANCHOR_INV,'0'*32),z
        else:
            assert z['Result']=='success' and z['ExecMainStatus']=='0',z
            assert z['ActiveState']=='inactive' or (z['ActiveState']=='active' and z['SubState']=='exited'),z
    rows=[json.loads(l) for l in (A/'run.jsonl').read_text().splitlines()]
    assert rows[0]['event']=='takeover' and rows[0]['source']==MODEL_SOURCE
    terminal=rows[-1]
    assert terminal['event']=='terminal' and terminal['stage']=='A'
    assert terminal['status']=='ENGINEERING_STOP' and terminal['exit_code']==1
    assert 'Object of type ndarray is not JSON serializable' in (A/'B-score.log').read_text()
    for key,rc in (('base',0),('A-train',0),('B-export',0),('B-score',1)):
        assert [z['exit_code'] for z in rows if z['event']=='stage_exit' and z.get('name')==key]==[rc]
    assert not any(z.get('stage')=='F' or z['event']=='F_gate_pass' for z in rows)
    assert not (A/'F/last.ckpt').exists()
    r=read(A/'A/complete.json'); b=read(A/'A/B.json')
    assert r['epochs']==50 and r['counts']['accumulation_boundaries']==2200 and b['images']==700
    assert r['sha']==rec['checkpoint_sha256'] and b['sha']==rec['B_candidate_sha256']
    assert all(rec[k] for k in ('ap_arrays_sha256',))
    proof.update(A_verdict='STOP',A_checkpoint_sha256=r['sha'],B_candidate_sha256=b['sha'],
                 ap_arrays_sha256=rec['ap_arrays_sha256'],retrain=False,new_forward=False,
                 run=RUN.name,recipe="IRX Real-Real x2; single HS",rules_checked=True)
    return proof
