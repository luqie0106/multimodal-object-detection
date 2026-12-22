"""Validate N3 formal entry admission without writing any real queue, starts or model files."""
import json, os, sys, time, uuid
from pathlib import Path
import importlib.util
D=Path.home()/'.local/share/mmd-q-ssd-20261221/cli-night-1222/n3-reppoints'
def mod(n):
 p=Path(__file__).resolve().parent/(n+'.py')
 src=importlib.util.spec_from_file_location('n3fixture_'+n,p);m=importlib.util.module_from_spec(src);src.loader.exec_module(m);return m
e=mod('n3-formal-v2');r=mod('r5-spec-v2')
x=D/'tmp'/('entry-fixture-'+uuid.uuid4().hex[:10]);e.D=x;r.D=x
logical='dot-night-1222-n3-reppoints-a'
def prepare(ix):
 i=f'{ix:02d}';a=x/'formal/a'/('attempt-r'+i);spec=r.spec('formal','a',[],ix)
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
p.write_bytes(e.enc(r.spec('formal','a',[],0)));assert e.attempt_admission(args,a)==rec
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
result={'mode':'local_parser_fixture_only_no_gpu_no_R5_writes','unknown_permit_fails':True,'changed_spec_fails':True,
'allowed_attempt_r00_and_new_attempt_r01_are_distinct':True,'genuine_prior_zero_defer_required_for_fresh_attempt':True,
'prior_committed_update_blocks_new_attempt':True,'source':e.source()}
e.publish(x/'receipt.json',result);print(json.dumps(result),flush=True)
