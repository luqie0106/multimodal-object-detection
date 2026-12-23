"""NX fixed N3 event continuation. No controller timing can terminate a running arm."""
import json
import importlib.util
import os
import re
import subprocess as sp
import sys
from decimal import Decimal
from datetime import datetime
from pathlib import Path

from admission import checked_read,digest,pin,put,enroll
from autoplan import derive,approved_closures
from budget import nomination
from prestart_365 import build as build_365,OLD as OLD365
from n2policy import extend as n2_discover
from event_bridge import follow
from flow import next_action
from priority import pending_high_priority
from rearm import next_dispatch
from receipts import gpu_complete,scratch_complete,stable
from upstream import CONTRACT,SOFT_WINDOW
from decision import parse

AUTH='Sentinel_f7544aad2c0c8191aed145035d4a9ce9: N3a approved, N3b conditional; no running time cutoff'
REV='N3_R5_LOCAL_CONTINUATION_V1'
BASES={p:{m:('dot-night-1222-n3-'+('reppoints-' if m=='formal' else 'rp9-cuda-admit-')+p)
          for m in ('formal','smoke')} for p in 'ab'}
SCORE_ARMS={'a':('C','O'),'b':('S','T')}


class Local:
    def __init__(self, config, sha):
        self.config,self.config_sha=Path(config),sha
        self.k=pin(self.config,sha);k=self.k
        if (k.get('schema')!=REV or k.get('authority')!=AUTH or k.get('upstream_contract')!=CONTRACT
            or k.get('soft_schedule_authority')!=SOFT_WINDOW):
            raise ValueError('plan/authority mismatch')
        self.q=Path(k['native_state']); self.qcmd=k['native_q_argv']
        self.root=Path(k['research_root']); self.work=Path(k['project_root'])
        self.auto=self.root/'automation'
        self.specdir=self.auto/'specs'
        self.mode=k['mode']
        if self.mode not in ('fixture','live'):raise ValueError('bad mode')
        self.source={name:Path(z['path']) for name,z in k['sources'].items()}
        self.trusted={name:z['sha256'] for name,z in k['sources'].items()}
        for name,path in self.source.items():
            if digest(checked_read(path))!=self.trusted[name]:raise ValueError('source drift '+name)
        self.upstream=pin(k['upstream_policy']['path'],k['upstream_policy']['sha256'])

    def specbank(self):
        result={}
        if self.specdir.exists():
            for f in self.specdir.glob('*.json'):
                z=parse(checked_read(f))
                if f.stem!=z['id'] or z['id'] in result:
                    raise ValueError('prepared spec identity collision')
                result[z['id']]=z
        return result

    def adopt_evidence(self,q,phase,mode,task):
        if not task:return
        r=[r for r in q['tasks'] if r['spec']['id']==task]
        if not r:return
        r=r[0]
        spec=self.specdir/(task+'.json')
        sh=digest(checked_read(spec))
        intent=self.auto/(task+'.intent.json')
        lane='admissions' if mode=='formal' else 'smoke-permits'
        permit=self.auto/lane/(task+'.json')
        i=parse(checked_read(intent));p=parse(checked_read(permit))
        if (i!=p or i.get('phase')!=phase or i.get('group_id')!=BASES[phase]['formal'] or i.get('task_id')!=task
            or i.get('prepared_spec_sha256')!=sh or i.get('prepared_spec_path')!=str(spec) or i.get('authorization')!=(AUTH if task==OLD365 else AUTH.split(':',1)[0])
            or i.get('status')!=('ADMITTED_R5' if mode=='formal' else 'ADMITTED_SMOKE')):
            raise ValueError('actual native task lacks a matching immutable local admission and intent')
        ack=self.auto/(task+'.ack.json')
        observed=dict(task_id=task,spec_sha256=sh,observed_status=r['status'])
        if not ack.exists():
            self.pending_adoption[ack]=observed
        else:
            e=parse(checked_read(ack))
            if e.get('task_id')!=task or e.get('spec_sha256')!=sh:
                raise ValueError('durable native ack does not match immutable admission')

    def stage(self,q,phase,mode,known):
        base=BASES[phase][mode]; group=BASES[phase]['formal']
        t=next_dispatch(q,group,base,phase,known)
        if t['status']=='HOLD_UNPROVEN_DEFER' and t.get('task_id')==OLD365 and t.get('attempt_index')==0 and (phase,mode)==('a','smoke'):
            proof=self.root/'automation'/'n3a-prestart-repair.json'
            raw=checked_read(proof)
            if json.loads(raw)!=build_365(q,self.root) or digest(raw)!=self.trusted['prestart_repair']:
                raise ValueError('historic #365 exact prestart evidence unverified')
            t=dict(status='NOMINATE_REARM',task_id=OLD365+'-r01',attempt_index=1,previous_dispatch_id=OLD365,
                   previous_prestart_repair_sha256=digest(raw))
        outcome=t['status']
        self.adopt_evidence(q,phase,mode,t.get('task_id') if outcome!='NOMINATE_REARM' else t.get('previous_dispatch_id'))
        if outcome in ('ADOPT_ACTIVE',):return 'ACTIVE_NATIVE',t,None
        if outcome.startswith('NOMINATE_'):
            return ('ZERO_DEFER_VERIFIED' if outcome=='NOMINATE_REARM' else 'UNSTARTED'),t,None
        if outcome in ('WAIT_PRIORITY',):return 'UNSTARTED',t,None
        if outcome!='VERIFY_COMPLETED_NO_RETRAIN':return 'FAILED_OR_UNVERIFIED',t,None
        sn=known[t['task_id']]
        if mode=='smoke':
            h,g=scratch_complete(q,sn,self.root/'smoke'/phase/'admission.json',phase)
        else:
            h,g=gpu_complete(q,t['task_id'],sn)
            stable(self.root/'formal'/phase/'gpu-terminal.json',h)
            if (g.get('phase')!=phase or g.get('native_task_id')!=t['task_id']
                or g.get('outcome')!='COMPLETE' or g.get('images')!=600 or g.get('total_new_successful_updates')!=5600
                or set(g.get('export_sha256') or {})!=set(SCORE_ARMS[phase])):
                raise ValueError('formal native terminal is not this exact trained and blind pair')
        return 'COMPLETE_VERIFIED',t,(h,g)

    def avail(self):
        mi=Path('/proc/meminfo').read_text()
        return int(re.search(r'^MemAvailable:\s+(\d+) kB$',mi,re.M)[1])*1024

    def score_state(self,phase,completed):
        if not completed:return 'UNSTARTED',None
        h,g=completed
        pair=SCORE_ARMS[phase]
        for a in pair:
            f=self.root/'formal'/a/'score'/'complete.json'
            if not f.is_file():return self.unit_state(phase),None
            score=self.check_arm(f,phase,a,h,g)
        f=self.root/'analysis'/('n3a-decision.json' if phase=='a' else 'n3b-closed.json')
        if not f.is_file():return self.unit_state(phase),None
        zsha,z=stable(f)
        if phase=='a':
            msha,m=stable(self.root/'analysis'/'n3a-analysis-manifest.json')
            if (z.get('dependencies',{}).get('training_terminal')!=h or z.get('dependencies',{}).get('permit_sha256')!=msha
                or m.get('training_terminal',{}).get('sha256')!=h or m.get('schema')!='N3A_E05_PROVENANCE_GATE_V1'):
                raise ValueError('science decision not bound to exact manifest/native terminal')
            # Validate the small immutable manifest and receipt digests again. The independent
            # scorer has already checked large frozen banks and generated both exact arrays.
            for a in pair:
                f=self.root/'formal'/a/'score'/'complete.json'
                if digest(checked_read(f))!=m['arm_scores'][a]['sha256']:
                    raise ValueError('N3 decision score receipt changed')
            gate=self.source['gate']
            if digest(checked_read(gate))!=self.trusted['gate']:
                raise ValueError('research gate source changed')
            mod=importlib.util.spec_from_file_location('mmd_n3_exact_gate',gate)
            verified=importlib.util.module_from_spec(mod);mod.loader.exec_module(verified)
            reconstructed=verified.run(self.root.parent.parent,self.root/'analysis'/'n3a-analysis-manifest.json',msha)
            if parse(json.dumps(reconstructed,sort_keys=True,allow_nan=False))!=z:
                raise ValueError('published N3 decision disagrees with independent re-read of sealed proofs')
        elif z.get('outcome')!='COMPLETE_N3B_OFFLINE_SCORED_AND_TRACED' or z.get('training_terminal_sha')!=h:
            raise ValueError('N3b closure is not this blind export')
        return 'COMPLETE_VERIFIED',(zsha,z)

    def unit_state(self,phase):
        f=self.auto/f'score-{phase}.intent.json'
        if not f.exists():return 'UNSTARTED'
        z=pin(f,digest(checked_read(f)))
        p=sp.run(['/usr/bin/systemctl','--user','show',z['unit'],'-p','ActiveState','--value'],
                 text=True,capture_output=True,check=False)
        status=p.stdout.strip()
        if status in ('active','activating','reloading','deactivating'):return 'ACTIVE'
        if status=='failed':return 'FAILED'
        return 'UNSTARTED'

    def check_arm(self,file,phase,arm,terminal_sha,g):
        h,z=stable(file)
        if (z.get('outcome')!='COMPLETE_NIGHT_H600_E05_EXACT_ARM' or z.get('family')!='n3-reppoints'
            or z.get('arm')!=arm or z.get('queue_terminal_sha256')!=terminal_sha or z.get('export_sha256')!=g['export_sha256'][arm]
            or z.get('official_12class') is not True or z.get('h600_gt')!=4028 or z.get('h600_images')!=600 or z.get('gpu') is not False):
            raise ValueError('wrong N3 CPU arm proof')
        stable(file.parent/'before-labels.json',z['seal'])
        for pool in ('P13E2','P2E2'):
            name=pool+'-scores.npz'
            if digest(checked_read(file.parent/name))!=z['score_assets'][name]:
                raise ValueError('score comparison array changed')
        return h,z

    def ready_screenshot_cpu(self,p):
        z=self.k['cpu_admission'][p]
        pth=self.root/'cpu'/p/'admission.json'
        if not pth.exists():return False
        a=pin(pth,z)
        return a.get('mode')=='cpu' and a.get('outcome')=='COMPLETE' and a.get('effective_updates')==2

    def snapshot(self):
        self.pending_adoption={}
        q=json.loads(checked_read(self.q)); known=self.specbank()
        upstream=n2_discover(q,self.upstream,self.root.parent)
        up=derive(q,upstream,approved_closures(q,upstream,self.k.get('upstream_exception_pins',{})))
        facts={p:{m:self.stage(q,p,m,known) for m in ('smoke','formal')} for p in 'ab'}
        scores={p:self.score_state(p,facts[p]['formal'][2]) for p in 'ab'}
        free=os.statvfs(self.root);now=datetime.now().astimezone()
        statuses=dict()
        for p in 'ab':
            f=facts[p]
            bcfg=self.k['budget'][p]
            projected=bcfg['seconds']
            if f['smoke'][2]:
                steady=f['smoke'][2][1].get('p90_steady_seconds')
                if not isinstance(steady,(int,float,Decimal)) or not 0<steady<3600:
                    raise ValueError('missing actual L2 admission timing')
                projected=max(projected,int(5600*steady)+900)
            cap=nomination(now,whole_group_seconds=projected,whole_group_bytes=bcfg['bytes'],
                           free_bytes=free.f_bavail*free.f_frsize,archive_reserve_seconds=bcfg['archive_reserve_seconds'])
            if self.k.get('time_budget_waiver')!='Sentinel_dd176ebedc3c819198b1089d0cdd7ae0':
                raise ValueError('missing literal owner time-only waiver')
            cap['time_budget_waived']=True
            statuses |= {f'{p}_smoke':f['smoke'][0],f'{p}_gpu':f['formal'][0],f'{p}_score':scores[p][0],
                         f'cpu_admission_{p}':self.ready_screenshot_cpu(p),f'budget_{p}':cap}
        return (q,facts,scores,up,statuses|dict(upstream={g:r['status'] for g,r in up.items()},
                production_due=bool(pending_high_priority(q,'__no_n3_admission__')) or bool(q.get('paused')),
                no_native_fence=not bool(q.get('release_fence')),
                cpu_resources=self.avail()>=4*2**30,analysis_receipt=scores['a'][1][1] if scores['a'][1] else None))

    def render(self,phase,mode,nominated,scratch):
        task=nominated['task_id']
        args=[sys.executable,str(self.source['spec']),mode,phase,'--attempt',str(nominated['attempt_index'])]
        if nominated.get('previous_prestart_repair_sha256'):args+=['--prestart-repair']
        if scratch:args+=['--scratch-task-id',scratch[1]['task_id']]
        data=json.loads(sp.check_output(args,cwd=self.work))
        if data['authorization']!=AUTH or data['id']!=task or data['gpu'] is not True:raise ValueError('spec generator scope mismatch')
        if scratch:
            prior=scratch[1]['task_id']
            data['requires_artifacts']=[dict(task_id=prior,path=str(self.root/'smoke'/phase/'admission.json'),
                                            sha256=scratch[2][0],accepted_result='COMPLETED')]
        self.specdir.mkdir(mode=0o700,exist_ok=True)
        path=self.specdir/(task+'.json')
        if path.exists():
            if parse(checked_read(path))!=data:raise ValueError('native spec changed since prior attempt')
        else:put(path,data)
        return path,digest(checked_read(path))

    def qadd(self,phase,mode,q,facts,scores,up,snapshot):
        f=facts[phase][mode]; n=f[1]
        if n['status'] not in ('NOMINATE_REARM','NOMINATE_INITIAL'):
            return 'WAIT_NATIVE_PRIORITY_OR_NO_NEW_ID'
        scratch=facts[phase]['smoke'] if mode=='formal' else None
        p,sh=self.render(phase,mode,n,scratch)
        sci={} if phase=='a' else dict(scientific_receipt_sha256=scores['a'][1][0],
              formal_a_terminal_sha256=facts['a']['formal'][2][0],
              formal_c_final_sha256=facts['a']['formal'][2][1]['checkpoint_sha256'])
        ev=dict(schema=('N3_R5_GROUP_ADMISSION_V1' if mode=='formal' else 'N3_R5_SMOKE_ADMISSION_V1'),
                status=('ADMITTED_R5' if mode=='formal' else 'ADMITTED_SMOKE'),authorization=AUTH.split(':',1)[0],
                phase=phase,group_id=BASES[phase]['formal'],task_id=n['task_id'],attempt_index=n['attempt_index'],
                prepared_spec_path=str(p),prepared_spec_sha256=sh,admission_plan_sha256=self.config_sha,
                cpu_admission_sha256=self.k['cpu_admission'][phase],**sci)
        for key in ('previous_dispatch_id','previous_native_terminal_sha256','previous_first_boundary_sha256','previous_prestart_repair_sha256'):
            if key in n:ev[key]=n[key]
        def late(x):
            if x.get('release_fence') or x.get('paused') or pending_high_priority(x,n['task_id']):
                return 'WAIT_LATE_NATIVE_PRIORITY'
            q2,f2,s2,u2,st=self.snapshot()
            if next_action(st)!=next_action(snapshot):
                return 'WAIT_RECALCULATE_PREREQUISITES'
            return None
        return enroll(state_path=self.q,spec_path=p,spec_sha=sh,state_dir=self.auto,verified=ev,
                      native_q=self.qcmd,check_priority=late)

    def start_score(self,p,f):
        h,g=f[2]; task=f[1]['task_id']
        unit='mmd-n3-cpu-'+p+'-'+h[:10]+'.service'
        ip=self.auto/f'score-{p}.intent.json'
        d=dict(task=task,terminal_sha256=h,phase=p,unit=unit)
        if ip.exists() and parse(checked_read(ip))!=d:
            raise ValueError('prior scoring intent did not bind this exact completed GPU arm')
        if not ip.exists():put(ip,d)
        if self.unit_state(p)=='ACTIVE':return 'ADOPT_EXISTING_CPU_SERVICE'
        pth=Path(__file__).resolve()
        cmd=['/usr/bin/systemd-run','--user','--quiet','--unit='+unit,'--property=RuntimeMaxSec=infinity',
             '--property=Restart=on-failure','--property=RestartSec=30s','--property=StartLimitIntervalSec=10min','--property=StartLimitBurst=2',
             '--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
             '--working-directory='+str(self.work),'/usr/bin/taskset','-c','6','/usr/bin/ionice','-c3',
             '/usr/bin/nice','-n19',sys.executable,'-Bu',str(pth),str(self.config),self.config_sha,'score',p]
        sp.run(cmd,check=True)
        return 'SUBMITTED_LOCAL_CPU_ONLY'

    def score_worker(self,phase):
        if self.mode!='live':raise ValueError('not a live CPU scoring job')
        q,f,s,_,_=self.snapshot(); stage=f[phase]['formal']
        h,g=stage[2]; i=parse(checked_read(self.auto/f'score-{phase}.intent.json'))
        if h!=i['terminal_sha256'] or stage[1]['task_id']!=i['task']:
            raise ValueError('score worker intent changed')
        argv=[sys.executable,'-Bu',str(self.source['score']),'n3-reppoints']
        for a in SCORE_ARMS[phase]:
            p=self.root/'formal'/a/'score'/'complete.json'
            if not p.exists():
                sp.run([*argv,a,i['task'],h],cwd=self.work,check=True)
            self.check_arm(p,phase,a,h,g)
        if self.score_state(phase,stage[2])[0]!='COMPLETE_VERIFIED':
            sp.run([*argv,SCORE_ARMS[phase][-1],i['task'],h,'--lineage-only'],cwd=self.work,check=True)
        if self.score_state(phase,stage[2])[0]!='COMPLETE_VERIFIED':
            raise ValueError('formal CPU decision failed validation')
        sp.run(['/usr/bin/systemd-cat','-t','mmd-n3-wake','/bin/echo','analysis-sealed'],check=True)

    def reconcile(self,reason,dry=False):
        if not dry and self.mode!='live':
            raise ValueError('read-only snapshot config must not change native state')
        try:
            q,f,s,u,t=self.snapshot(); act=next_action(t)
        except (OSError,KeyError,ValueError,TypeError,IndexError) as e:
            if dry:raise
            self.auto.mkdir(mode=0o700,exist_ok=True)
            report=dict(schema=REV,action='HOLD_INVALID_OR_MISSING_AUTHORITY',reason=f'{type(e).__name__}: {e}',
                        config_sha256=self.config_sha)
            put(self.auto/'state.json',report)
            print(json.dumps(report,sort_keys=True),flush=True)
            return
        report=dict(schema=REV,action=act,upstream=u,budget_a=t['budget_a'],budget_b=t['budget_b'],
                    production_due=t['production_due'],authority=AUTH,config_sha256=self.config_sha)
        if dry:
            print(json.dumps(report,sort_keys=True));return
        self.auto.mkdir(mode=0o700,exist_ok=True)
        for target,proof in self.pending_adoption.items():
            if not target.exists():put(target,proof)
        put(self.auto/'state.json',report) # audit before making the only external state change
        if act.startswith('NOMINATE_'):
            p='a' if act.startswith('NOMINATE_A_') else 'b'
            m='smoke' if act.endswith('_SMOKE') else 'formal'
            report['native_handoff']=self.qadd(p,m,q,f,s,u,t)
        elif act.startswith('START_') and '_CPU_' in act:
            p='a' if act.startswith('START_A_') else 'b'
            report['cpu_handoff']=self.start_score(p,f[p]['formal'])
        put(self.auto/'state.json',report)
        print(json.dumps(report,sort_keys=True),flush=True)


def main():
    c=Local(sys.argv[1],sys.argv[2]); mode=sys.argv[3]
    if mode=='dry': c.reconcile('dry',dry=True)
    elif mode=='once': c.reconcile('manual single reconcile')
    elif mode=='score': c.score_worker(sys.argv[4])
    elif mode=='follow':
        # Follow only advisory events. Matching all current higher-priority or N3 outcomes uses
        # the finite pre-approved ID prefixes represented in the event source validation.
        follow(c.reconcile,None,units=tuple(c.k['known_cpu_service_names'])+('mmd-local-health.service',))
    else:raise ValueError('unknown continuation command')
if __name__=='__main__':main()
