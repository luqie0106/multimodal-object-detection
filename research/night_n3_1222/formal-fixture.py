"""Validate N3 formal entry admission without writing any real queue, starts or model files."""
import json, os, sys, time, uuid
from pathlib import Path
import importlib.util
D=Path.home()/'.local/share/mmd-q-ssd-20261221/cli-night-1222/n3-reppoints'
def mod(n):
 p=Path(__file__).resolve().parent/(n+'.py')
 src=importlib.util.spec_from_file_location('n3fixture_'+n,p);m=importlib.util.module_from_spec(src);src.loader.exec_module(m);return m
e=mod('n3-formal-v5');r=mod('r5-spec-v5')
x=D/'tmp'/('entry-fixture-'+uuid.uuid4().hex[:10]);e.D=x;r.D=x
logical='dot-night-1222-n3-reppoints-a'
scratch_base='dot-night-1222-n3-rp9-cuda-admit-a';scratch_actual=scratch_base+'-r01'
scratch_ok={'outcome':'COMPLETE','mode':'smoke','phase':'a','effective_updates':32,'fresh_process_restored_step1':True,'attempt_dir':'attempt-r01','native_task_id':scratch_actual}
e.publish(x/'smoke/a/admission.json',scratch_ok);e.publish(x/'smoke/a/attempt-r01/admission.json',scratch_ok)
def prepare(ix):
 i=f'{ix:02d}';a=x/'formal/a'/('attempt-r'+i);spec=r.spec('formal','a',[],ix,scratch_actual)
 assert spec['after']==[scratch_actual]
 tid=spec['id'];p=x/'automation/specs'/(tid+'.json');e.publish(p,spec)
 rec={'schema':'N3_R5_GROUP_ADMISSION_V1','status':'ADMITTED_R5','authorization':e.AUTH,
     'group_id':logical,'task_id':tid,'attempt_index':ix,'phase':'a','prepared_spec_path':str(p),'prepared_spec_sha256':e.C.sha(p)}
 xargs=type('Arg',(),dict(phase='a',mode='formal',task_id=tid,terminal=a/'gpu-terminal.json'))
 return xargs,p,a,rec
def false_if(fn):
 try:fn()
 except (FileNotFoundError,KeyError,ValueError,AssertionError):return True
 return False
args,p,a,rec=prepare(0)
permit=x/'automation/admissions'/(args.task_id+'.json')
assert false_if(lambda:e.attempt_admission(args,a))
e.publish(permit,rec);assert e.attempt_admission(args,a)==rec
p.write_text(p.read_text()+'\n');assert false_if(lambda:e.attempt_admission(args,a))
p.write_bytes(e.enc(r.spec('formal','a',[],0,scratch_actual)));assert e.attempt_admission(args,a)==rec
t='1'*32;boundary={'decision':'DEFER','prior_successful_updates':0,'run_token':t,'task_id':logical,'priority_pending':['test-prod-fixture']}
sh=e.publish(a/'first-update-boundary.json',boundary)
terminal={'outcome':'ENGINEERING_STOP','reason':'N3_ZERO_UPDATE_PRIORITY_DEFER','actual_successful_updates':0,'no_native_export':True,
          'task_id':logical,'run_token':t,'priority_decision_sha256':sh}
th=e.publish(a/'gpu-terminal.json',terminal)
args2,p2,a2,r2=prepare(1)
r2.update(previous_dispatch_id=logical,previous_native_terminal_sha256=th,previous_first_boundary_sha256=sh)
e.publish(x/'automation/admissions'/(args2.task_id+'.json'),r2)
assert e.attempt_admission(args2,a2)==r2
assert args.task_id!=args2.task_id and a!=a2 and a2.name=='attempt-r01'
e.publish(a/'first-update-committed.json',{'step':1})
assert false_if(lambda:e.attempt_admission(args2,a2))
src=x/'cpu/a/admission.json';cpu_digest=e.publish(src,{'mode':'cpu','outcome':'COMPLETE','effective_updates':2})
def prepare_smoke(ix):
 i=f'{ix:02d}';a=x/'smoke/a'/('attempt-r'+i);sp=r.spec('smoke','a',[],ix);task=sp['id']
 p=x/'automation/specs'/(task+'.json');e.publish(p,sp)
 z={'schema':'N3_R5_SMOKE_ADMISSION_V1','status':'ADMITTED_SMOKE','authorization':e.AUTH,
    'group_id':logical,'task_id':task,'attempt_index':ix,'phase':'a','prepared_spec_path':str(p),'prepared_spec_sha256':e.C.sha(p),'cpu_admission_sha256':cpu_digest}
 args=type('SmokeArg',(),dict(phase='a',mode='smoke',task_id=task,terminal=a/'admission.json'))
 return args,a,z
m,b,s0=prepare_smoke(0);e.publish(x/'automation/smoke-permits'/(m.task_id+'.json'),s0)
assert e.attempt_admission(m,b)==s0
t='2'*32
sn=e.publish(b/'first-update-boundary.json',dict(boundary,run_token=t,task_id=m.task_id))
tn=e.publish(b/'admission.json',dict(terminal,run_token=t,task_id=m.task_id,priority_decision_sha256=sn))
m2,b2,s1=prepare_smoke(1)
s1.update(previous_dispatch_id=m.task_id,previous_native_terminal_sha256=tn,previous_first_boundary_sha256=sn)
e.publish(x/'automation/smoke-permits'/(m2.task_id+'.json'),s1);assert e.attempt_admission(m2,b2)==s1
e.publish(b/'first-update-committed.json',{'step':1})
assert false_if(lambda:e.attempt_admission(m2,b2))
scientific={'schema':'N3A_E05_PROVENANCE_GATE_V1','decision':'ALLOW_CONDITIONALLY','allow_conditionally':True,'unknown':0,
 'decision_not_authorization':True,'dependencies':{'training_terminal':'d'*64}}
e.check_science_receipt(scientific,'d'*64)
for k,v in (('decision','HOLD_INCOMPLETE_OR_AMBIGUOUS'),('decision','WAIT_SCIENTIFIC_TAKEOVER_BOUNDARY'),
            ('decision','STOP_BOTH_NONPOSITIVE_AND_ZERO_TRUE_CLUSTER_WINS'),('unknown',1),('unknown',False),
            ('allow_conditionally',False),('schema','other'),('dependencies',{'training_terminal':'c'*64})):
 assert false_if(lambda:e.check_science_receipt({**scientific,k:v},'d'*64))
result={'typed_science_rejects_stop_wait_unknown_and_mismatched_parent':True,'formal_depends_only_on_actual_completed_scratch_attempt':True,'scratch_attempts_enforce_same_zero_proof':True,'mode':'local_parser_fixture_only_no_gpu_no_R5_writes','unknown_permit_fails':True,'changed_spec_fails':True,
'allowed_attempt_r00_and_new_attempt_r01_are_distinct':True,'genuine_prior_zero_defer_required_for_fresh_attempt':True,
'prior_committed_update_blocks_new_attempt':True,'source':e.source()}
e.publish(x/'receipt.json',result);print(json.dumps(result),flush=True)
