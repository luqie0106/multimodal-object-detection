"""Approved single P13E2 matched DEIM maturity study with fixed existing scorer."""
import argparse
import os
from pathlib import Path
import time
from importlib.metadata import version
import p13_maturity_replay as old

R=old.R
OWNER='Sentinel_e683a8d943d48191bb9b651c7ffb5c6f'
DEIM_DONE='3cfa583531555fe6d1dc80c01a4fc742c839e81920eaeecdba2f3ae2bb462f4a'
DEIM_SERVICE='cfdcedba2fb82adc663a98a31e697d9abc01159ec635dc3c7bb6313191a30e33'
TERMINALS={
  100:('deim-e100-witness','ac7e045373b379121146dbccd0c5357aa9f159f09909670d64b75bf10c9d7492'),
  25:('deim-e25','6338b8a12de70522d90ec2a7d7968d428666289d384d9a00b89b00181f5f5e01'),
  50:('deim-e50','efc033079af4b176cdc7b18bd1cb75499302bde621d0df552540c57d862417be')}
BANKS={
  100:old.E100_SHA,25:'96ce5f874026ca53c640688ddadd8ddc311485a053aec535025e6c2911b2d3cf',
  50:'9d3f6230c3bfcb32dcb55ed061eaf1c8b25c3a6d0833da472447d1cf487fd1f2'}
H='0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d'
APP=Path(__file__).resolve().parent


def exact(p,s):
    if old.digest(p)!=s:raise ValueError('frozen input identity mismatch: '+str(p))
    return p


def endpoint_paths():
    z=old.read(exact(old.SVC/'complete.json',DEIM_DONE))
    if not (z['status']=='SEALED_DEIM_TWO' and z['child_exit']==0 and z['successful'] and z['verified_gpu_release']
            and z['service_sha256']==DEIM_SERVICE and not z['score_started']):
        raise ValueError('not the genuine authorized DEIM recovery seal')
    exact(old.SVC/'service.json',DEIM_SERVICE)
    p={100:old.E100}
    for e,(name,h) in TERMINALS.items():
        d=old.SVC/'exports'/name
        rec=old.read(exact(d/'terminal.json',h))
        if rec['family']!='deim' or rec['epoch']!=e or rec['test1000'] or rec['gpu_fitting']:
            raise ValueError('out-of-scope maturity export')
        if e==100:
            if rec['counts']!=8 or rec['status']!='PASS_E100_EXACT_WITNESS' or rec['mature_candidate_sha256']!=BANKS[e]:
                raise ValueError('mature archived E100 witness mismatch')
        else:
            if rec['counts']!=600 or rec['status']!='SEALED_600' or rec['sha256']!=BANKS[e] or rec['images_sha256']!=H:
                raise ValueError('authorized maturity candidate bank mismatch')
            p[e]=d/'candidates.json.gz'
    return {e:exact(f,BANKS[e]) for e,f in p.items()}


def run(a):
    started=time.monotonic();cfg=old.read(a.release)
    manifest=APP/'deployment.json';rep=old.read(exact(manifest,cfg['deployment_sha256']))
    if rep['owner']!=OWNER or cfg['owner_authorization']!=OWNER or not os.environ.get('INVOCATION_ID'):
        raise ValueError('explicit owner and isolated systemd required')
    for n,h in rep['source'].items():exact(APP/n,h)
    cg=old.host(a,cfg)
    def usage():
        return int(dict(x.split() for x in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def records():
        return dict(cpu_s=usage(),wall_s=time.monotonic()-started,
              mem_peak=int((cg/'memory.peak').read_text()),swap_peak=int((cg/'memory.swap.peak').read_text()),
              invocation=os.environ['INVOCATION_ID'])
    g=old.mod(R/'runs/ops/recovery-memory-v1-20261218a/admission.py','strict_existing_cpu_guard')
    a.out.mkdir()
    def log(row):
        with (a.out/'guard.jsonl').open('a') as f:
            from json import dumps
            f.write(dumps(row)+'\n')
    guard=g.RuntimeGuard(log)
    def check():
        guard.check()
        if usage()>=cfg['cpu_limit_s']-7 or time.monotonic()-started>=cfg['wall_limit_s']-6:
            raise TimeoutError('fixed run resource boundary')
        if (cg/'memory.swap.current').read_text().strip()!='0':raise ValueError('swap prohibited')
    try:
        check()
        m=old.read(old.MANIFEST)
        if {k:version(k) for k in m['environment']}!=m['environment']:
            raise ValueError('original actual P13 numeric stack changed')
        if m['inputs'][old.ORIGINAL_SLOT]['sha256']!=old.OLD_SLOT_SHA or m['inputs'][old.ORIGINAL_SLOT]['weight']!=2:
            raise ValueError('actual R12 REF slot wrong')
        exact(R/m['inputs'][old.ORIGINAL_SLOT]['path'],old.OLD_SLOT_SHA)
        paths=endpoint_paths()
        c=old.mod(exact(old.CORE,old.CORE_SHA),'unchanged_p13_mature_core')
        import numpy as np
        from r15_score import read_candidate_rows
        c.switch('P13E2');c.OUT=a.out/'score';c.OUT.mkdir()
        if len(c.labels)!=25 or sum(c.ww)!=42.5 or c.labels.count(old.ORIGINAL_SLOT)!=1 or len(c.stems)!=600:
            raise ValueError('different 25-source S0 P13E2 pool')
        exact(c.DATA/'fixed_pool/P13E2/predictions.json.gz',old.REF_SHA)
        slot=c.labels.index(old.ORIGINAL_SLOT); ww=c.ww
        if ww[slot]!=2:raise ValueError('not original slot weight')
        banks={}
        for e,r in paths.items():
            check();q=read_candidate_rows(r,c.stems)
            banks[e]={s:c.nms(q[s],.7) for s in c.stems};del q
        order=[('REF' if ep is None else f'{kind}-E{ep:03}',kind,ep,w) for kind,ep,w in old.ARM_ORDER]
        preds={k:{} for k,*_ in order}
        w_append=np.r_[ww,[2.]]
        if len(w_append)!=26 or sum(w_append)!=44.5 or not np.array_equal(w_append[:25],ww):
            raise ValueError('append weight or another original source changed')
        start=usage();fused_rows=0
        for i,s in enumerate(c.stems,1):
            if i%8==0:check()
            per=[bank[s] for _,bank,_ in c.streams]
            for k,mode,ep,w in order:
                c.ww=w_append if mode=='append' else ww
                rr=per.copy() if ep is not None else per
                if mode=='replace':rr[slot]=banks[ep][s]
                elif mode=='append':rr.append(banks[ep][s])
                pp=c.compose(rr,s,'REF')['REF']
                if ep is None and pp!=c.refs['P13E2'][s]:
                    raise ValueError(f'fixed actual reference row mismatch at image ordinal {i}')
                preds[k][s]=pp;fused_rows+=len(pp)
            c.ww=ww
            if i==32:
                exp=usage()+(usage()-start)*1.2*568/32+35
                old.atom(a.out/'admission.json',dict(passed=exp<833,first_images=32,arms=7,first_rows_reused=True,
                    exact_ref_32=True,measured_core_s=usage()-start,projected_total_core_s=exp,**records()))
                if exp>=833:raise TimeoutError('exact seven-arm estimate exceeds approved cap, no shortened recipe')
            elif i%100==0:print('ROWS',i,round(usage(),2),flush=True)
        # Candidate outputs generated without labels. Freeze derivatives before formal matching.
        # At most six small gzip results plus unchanged exact REF reused directly.
        seals={'REF':old.REF_SHA}
        for k,_,_,_ in order[1:]:
            check();f=a.out/f'{k}-S0.json.gz';c.E.save_bank(f,preds[k]);seals[k]=old.digest(f)
        old.atom(a.out/'sealed.json',dict(inputs=BANKS,outputs=seals,images=600,arm_count=7,no_fitting=True))
        scored={}
        for k,mode,e,_ in order:
            check();raw=c.evaluate(preds.pop(k),'P13E2-'+k)
            if e is None and abs(raw['ap'][0,0]-c.scope['P13E2']['irx_pct']['mAP50-95'])>=1e-8:
                raise ValueError('actual exact S0 reference measured AP differs')
            scored[k]=raw
            n=dict(key=k,**c.stat(raw),endpoint_sha256=BANKS.get(e),s0_prediction_sha256=seals[k],
                   delta_ref=c.delta(raw,scored['REF']),sources=26 if mode=='append' else 25,total_weight=44.5 if mode=='append' else 42.5)
            if e in (25,50):n['delta_same_recipe_E100']=c.delta(raw,scored[mode+'-E100'])
            old.atom(a.out/f'{k}.json',n);print('AP',k,float(raw['ap'][0,0]),flush=True)
        check()
        ans=dict(outcome='P13E2_EXACT_SEVEN_ARMS_COMPLETE',ref_sha256=old.REF_SHA,original_R12_SHA=old.OLD_SLOT_SHA,
                  arms={k:{n:v for n,v in old.read(a.out/f'{k}.json').items()} for k,*_ in order},
                  inputs=BANKS,no_RF=True,no_Test1000=True,gpu=0,production=False,
                  scenes=364,boots=600,rows_emitted=fused_rows,release_sha256=old.digest(a.release),
                  rows_sha256=seals,resources=records())
        old.atom(a.out/'complete.json',ans)
    except BaseException as e:
        old.atom(a.out/'terminal.json',dict(outcome='ENGINEERING_OR_RESOURCE_STOP',error=repr(e),gpu=0,
            resources=records(),complete_arms=False))
        raise
    else:
        old.atom(a.out/'terminal.json',dict(outcome=ans['outcome'],complete_sha256=old.digest(a.out/'complete.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
