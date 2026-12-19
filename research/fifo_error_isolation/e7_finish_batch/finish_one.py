"""Release one owner-approved Medoid or old C4 task then a native pause barrier.

Uses original control/lease; does not spawn an alternative scheduler. Any
live start needs an exact ready pin and independent approval proof in plan.
"""
import argparse,copy,fcntl,hashlib,importlib.util,json,os,re,subprocess,sys,time
from pathlib import Path
import r16_reconcile_hold as R

ROOT=R.ROOT;Q=R.Q
OPS=Q/'e7-finish-approved-batch-20261219a'
L='astra-codino-l-e24-continue-20261218a-order-r1'
B='astra-codetr-b50-e20-rolling-20261219a'
C4='c4-e25-e50-history-20261218a'
MED='p2-medoid-lb-realhs-20261218a-after-e7-order-repair'
PREV='p2-medoid-lb-realhs-20261218a-after-json-recovery'
MED_SPEC='26d120414040e44e934f2f137476346d3c0cb9647a862f08eb165f0a33a37f78'
AUTHORITY='199e5994acf8d45294218c1aa2a1587a5bd6aa8ee127737d502298615bba0537'
READY='cc1e45273843d15ebe316b09981ce035020f4c532cd8ce1a1da619e48da9b073'
C4_RELEASE='3d735c26443be33a516139c45530488abb83157706edc0a07aebb5bc843b2531'
PROOF=Q/'e7-r16-monitor-guard-20261219a/r16-release-proof.json'
PROOFSHA='649e335f528497285368a8f46f01eafcdd94423e7d87dbbf148de490c376189e'
KEY='owner_e7_finish_approved_batch_v1'
VIS='owner_e7_visual_after_production_v1'
ALLOWED={MED:'MEDOID',C4:'C4'}
TERMINAL={'done','failed','cancelled','skipped','blocked','interrupted'}

def named(q,id):
    a=[x for x in q['tasks'] if x['spec']['id']==id]
    R.require(len(a)==1,'expected one exact '+id)
    return a[0]

def write_new(path,doc):
    pend=path.with_suffix('.pending')
    with pend.open('x') as f:
        json.dump(doc,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.link(pend,path);pend.unlink()
    pd=os.open(path.parent,os.O_DIRECTORY)
    try:os.fsync(pd)
    finally:os.close(pd)

def guard_native(q):
    R.require(q['paused'] is True and q['pause_policy']==dict(manual=True,system=None)
           and not q.get('release_fence') and not any(x['status']=='running' for x in q['tasks']), 'not safe manual-only hold')
    R.require(q[R.KEY]['proof_sha256']==PROOFSHA and q[R.KEY]['previous_r16_terminal']==R.COMPLETE,
              'R16 retained false-fence reconciliation pin missing')
    R.check(PROOF,PROOFSHA)
    holds=named(q,R.NAMES[1])
    R.require(holds['status']=='done' and holds['release_proof']['safe'] is True
          and holds['formal_terminal']['kind']=='fresh','original physical #176 not safe')
    R.require(named(q,L)['task_outcome']=='INTERRUPTED_BY_PAUSE' and named(q,L)['release_proof']['safe']
          and named(q,B)['status']=='queued' and 'started' not in named(q,B), 'old continued training is not untouched/held')

def md_spec(p):
    path=ROOT/'runs/production'/MED/'fifo-spec.json'
    R.check(path,MED_SPEC)
    R.require(p['spec_sha256']==MED_SPEC,'not reviewed one minimum Medoid spec')
    R.check(path.parent/'source/ready.json',READY);R.check(path.parent/'owner-recovery-authority.json',AUTHORITY)
    c=Path(p['independent_review_path'])
    R.require(c.is_absolute() and c.resolve()==c and c.is_relative_to(OPS),'outside the verified review receipts')
    w=R.rd(R.check(c,p['independent_review_sha256']))
    R.require(w['outcome']=='INDEPENDENT_REVIEW_PASS_MEDOID_MINIMUM_E7_RECOVERY' and w['spec_sha256']==MED_SPEC
          and w['source_authority_sha256']==AUTHORITY and w['independent_source_commit']==p['independent_source_commit'],
          'required exact independent reviewer verification missing')
    return R.rd(path)

def c4_spec(q,p):
    old=named(q,C4);s=old['spec'];d=ROOT/'runs/research'/C4
    R.check(d/'release.json',C4_RELEASE)
    R.require(s['gpu'] is True and s['terminal_receipt']==str(d/'complete.json')
           and s['stages'][0]['argv']==['/usr/bin/python3','-Bu',str(d/'dispatch.py'),C4_RELEASE]
           and p['spec_sha256']==hashlib.sha256(json.dumps(s,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
           'C4 locked enrolled spec mismatch')
    R.require(old['status']=='queued' and old['stage']==0 and 'started' not in old, 'C4 already executed or not old native queue item')
    return s

def verified_visual_cpu_closed(q,p,m):
    x=p['visual']
    d=Q/'e7-visual-after-production-20261219a'
    source=Path(x['transaction_path']);plan=Path(x['plan_path'])
    R.require(source.is_absolute() and plan.is_absolute() and source.resolve()==source and plan.resolve()==plan
              and source.parent==plan.parent==d,'requires bound reviewed visual plan and source')
    R.check(source,x['transaction_sha256'])
    b=importlib.util.spec_from_file_location('checked_visual_transaction',source)
    v=importlib.util.module_from_spec(b);b.loader.exec_module(v)
    vp,items=v.reviewed_plan(plan,x['plan_sha256'],m)
    R.require(q[VIS]['active_section']==3 and q[VIS]['plan_sha256']==x['plan_sha256'],'not the final authorized visual section')
    bars=[v.barrier_spec(plan,x['plan_sha256'],j) for j in (1,2,3)]
    ev=Path(x['cpu_close_evidence_path']) if x.get('cpu_close_evidence_path') else None
    return v.close_prior(q,3,vp,items,bars,m,x['plan_sha256'],ev,x.get('cpu_close_evidence_sha256'))

def hold_spec(plan_path,digest,p,ord):
    h=OPS/('hold-after-'+p['role'].lower())
    return dict(id=f'e7-approved-batch-hold-after-{p["role"].lower()}-20261219a',
          cwd=str(ROOT),directory=str(h/'fifo'),authorized=True,authorization=R.NEWEST,gpu=False,
          terminal_receipt=str(h/'hold.json'),
          stages=[dict(name='control_only_preserve_manual_pause',
              argv=['/usr/bin/python3','-Bu',str(Path(__file__).resolve()),'barrier',str(plan_path),digest])])

def extend(q,m,p,path,digest):
    guard_native(q)
    z=copy.deepcopy(q);role=p['role'];history=z.setdefault(KEY,[])
    R.require(p['approval']==R.NEWEST and role in ALLOWED.values() and not any(x['role']==role for x in history),
              'unexpected or already attempted approved scope')
    if history:
        b=named(q,history[-1]['barrier'])
        R.require(b['status']=='done' and b['release_proof']['safe'], 'earlier approved final stage not clean')
    last=max(x.get('attempt_ordinal',0) for x in z['tasks'] if x.get('logical_slot')==168)
    ord=last+1
    if role=='MEDOID':
        spec=md_spec(p)
        R.require(ord==5 and VIS not in q and not any(x['spec']['id']==MED for x in q['tasks']),
                  'Medoid authority currently pins logical 168,5 only')
        R.require(named(q,PREV)['status']=='failed' and named(q,PREV)['release_proof']['safe'],
                  'old attempted Medoid was not preserved')
        R.require(not Path(spec['terminal_receipt']).exists() and not Path(spec['directory']).exists(),'Medoid attempted')
        row=dict(spec=spec,status='queued',stage=0,added=time.time(),logical_slot=168,attempt_ordinal=ord,
        e7_owner_plan=R.PLAN,medoid_order_authority_sha256=AUTHORITY,recovers_medoid_dispatch_id=PREV)
        z['tasks'].append(row)
    else:
        try:closed=verified_visual_cpu_closed(q,p,m)
        except Exception as e:raise RuntimeError('C4 tail requires actual third short-stage CPU closure') from e
        R.require(closed['section']==3,'wrong closed visual stage')
        v=q[VIS]['logical_order'];bar=named(q,v[5])
        R.require(bar['status']=='done' and bar['release_proof']['safe'] and v[6]==C4,'last visual administrative barrier absent')
        spec=c4_spec(q,p)
        named(z,C4).update(logical_slot=168,attempt_ordinal=ord,e7_c4_owner_approval=R.NEWEST)
    m.validate(spec);b=hold_spec(path,digest,p,ord+1);m.validate(b)
    z['tasks'].append(dict(spec=b,status='queued',stage=0,added=time.time(),logical_slot=168,attempt_ordinal=ord+1))
    history.append(dict(role=role,subject=spec['id'],barrier=b['id'],plan_sha256=digest))
    z['pause_policy']=dict(manual=False,system=None);m.sync_pause(z)
    expected=[x['spec']['id'] for x in m.logical_rows(z) if x['status'] not in TERMINAL][:2]
    R.require(expected==[spec['id'],b['id']] and m.eligible(z)[0]['spec']==spec,'exact approved subject and native barrier must be next')
    return z,b

def run(mode,path,digest):
    R.check(path,digest);p=R.rd(path)
    R.require(p['approval']==R.NEWEST and p['transaction_sha256']==R.sha(Path(__file__).resolve()),'wrong reviewed operation')
    if mode=='barrier':
        with (Q/'control.lock').open('r+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            q=R.rd(Q/'state.json');t=q[KEY][-1]
            R.require(t['plan_sha256']==digest and t['role']==p['role'],'wrong bound barrier')
            subject=named(q,t['subject']);h=named(q,t['barrier'])
            R.require(h['status']=='running' and subject['status'] in TERMINAL
                    and os.environ.get('MMD_PAUSE_FILE')==str(Path(h['spec']['directory'])/'pause.request')
                    and os.environ.get('MMD_GPU_LOCK_FD') is None,'native control hold binding')
            write_new(Path(h['spec']['terminal_receipt']),dict(outcome='COMPLETE',role='CONTROL_ONLY_MANUAL_PAUSE',
                  gpu_compute=False,for_subject=t['subject'],plan_sha256=digest,subject_status=subject['status']))
        return
    n=Q/'deploy-fault-isolation-20261219'
    for name,sha in R.NATIVE.items():R.check(n/name,sha)
    sys.path.insert(0,str(n));import queue as m
    R.require(Path(m.__file__)==n/'queue.py','wrong original native queue code')
    with (Q/'control.lock').open('r+b') as ql, (ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock').open('r+b') as gpu:
        fcntl.flock(ql,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
        before=R.rd(Q/'state.json')
        new,b=extend(before,m,p,path,digest)
        dev=m.release.gpu_snapshot()
        R.require(not dev['compute_apps'] and all(x<=172 for x in dev['devices_mib'].values()),'native driver still busy')
        if mode=='preview':
            print(json.dumps(dict(outcome='READ_ONLY_NEXT_SINGLE_APPROVED_JOB',next=m.eligible(new)[0]['spec']['id'],
                        post_job_manual_barrier=b['id'],physical_count=len(new['tasks']))));return
        fd=Path(b['directory']);fd.mkdir(mode=0o700,parents=True,exist_ok=True)
        mark=fd/'pause.request'
        R.require(not mark.exists() and not any(fd.iterdir()),'do not reuse old administrative marker')
        with mark.open('x') as f:f.write('bounded approved batch: pause before any unrelated task\n');f.flush();os.fsync(f.fileno())
        d=os.open(fd,os.O_DIRECTORY)
        try:os.fsync(d)
        finally:os.close(d)
        write_new(OPS/(digest+'.before.json'),before)
        m.write(Q/'state.json',new)
        R.require(R.rd(Q/'state.json')==new,'durable transition differs')
        print(json.dumps(dict(outcome='ONLY_ONE_APPROVED_JOB_AND_NATIVE_HOLD_RELEASED',task=m.eligible(new)[0]['spec']['id'],
                              administrative_hold=b['id'],physical_count=len(new['tasks']))))

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode',choices=('preview','activate','barrier'))
    a.add_argument('plan',type=Path);a.add_argument('sha256');v=a.parse_args()
    os.umask(0o077)
    R.require(v.plan.is_absolute() and v.plan.resolve()==v.plan and v.plan.is_relative_to(OPS),'exact approved local plan only')
    run(v.mode,v.plan,v.sha256)
