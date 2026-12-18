"""Approved single P13E2 matched DEIM maturity study with fixed existing scorer."""
import argparse
from contextlib import ExitStack
import gc
import gzip
import json
import pickle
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
    if (cfg['formal_sha256']!=old.digest(Path(__file__)) or
        int((cg/'memory.max').read_text())!=2684354560 or cfg['memory_limit_bytes']!=2684354560):
        raise ValueError('wrong separately pinned scorer or 2.5 GiB service')
    def usage():
        return int(dict(x.split() for x in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def memory():
        m=dict(x.split() for x in (cg/'memory.stat').read_text().splitlines())
        return sum(int(m.get(k,'0')) for k in ('anon','shmem','kernel'))
    def records():
        return dict(cpu_s=usage(),wall_s=time.monotonic()-started,
              mem_peak=int((cg/'memory.peak').read_text()),swap_peak=int((cg/'memory.swap.peak').read_text()),
              non_file_bytes=memory(),invocation=os.environ['INVOCATION_ID'])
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
        if memory()>2240*1024**2:raise MemoryError('unreclaimable working set exceeded 2.1875 GiB guard')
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
        # Only REF compose/evaluate are authorized. Free already-verified,
        # unused comparison data; keep all 25 original streams, both bypasses,
        # exact REF and frozen OOF heads byte-for-byte.
        del c.refs['P2E2'],c.admit,c.native
        gc.collect();check()
        order=[('REF' if ep is None else f'{kind}-E{ep:03}',kind,ep,w) for kind,ep,w in old.ARM_ORDER]
        w_append=np.r_[ww,[2.]]
        if len(w_append)!=26 or sum(w_append)!=44.5 or not np.array_equal(w_append[:25],ww):
            raise ValueError('append weight or another original source changed')
        # Identical Python Boxes and original native NMS70; spool one endpoint
        # at a time and load only each image's three rows for its seven replays.
        # Never mix precisions, don't quantize, and don't alter row ordering.
        idx={}
        with ExitStack() as stack:
            files={}
            for e,r in paths.items():
                check();q=read_candidate_rows(r,c.stems);check()
                d=stack.enter_context((a.out/f'E{e:03}.spool').open('x+b'))
                idx[e]={}
                for i,s in enumerate(c.stems):
                    if i%32==0:check()
                    idx[e][s]=d.tell()
                    pickle.dump(c.nms(q.pop(s),.7),d,protocol=5)
                del q;gc.collect();check()
                files[e]=d
            sealed={}
            for k,_,_,_ in order[1:]:
                f=stack.enter_context((a.out/f'{k}-S0.partial').open('xb'))
                z=stack.enter_context(gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0))
                z.write(b'{');sealed[k]=z
            start=usage();fused_rows=0
            for i,s in enumerate(c.stems,1):
                if i%8==0:check()
                per=[bank[s] for _,bank,_ in c.streams]
                now={}
                for e,d in files.items():d.seek(idx[e][s]);now[e]=pickle.load(d)
                for k,mode,ep,w in order:
                    c.ww=w_append if mode=='append' else ww
                    rr=per.copy() if ep is not None else per
                    if mode=='replace':rr[slot]=now[ep]
                    elif mode=='append':rr.append(now[ep])
                    pp=c.compose(rr,s,'REF')['REF']
                    if ep is None:
                        if pp!=c.refs['P13E2'][s]:
                            raise ValueError(f'fixed actual reference row mismatch at image ordinal {i}')
                    else:
                        z=sealed[k]
                        if i>1:z.write(b', ')
                        z.write(json.dumps(s,allow_nan=False).encode()+b': '+json.dumps(
                            [[b.category,*b.xywh,b.confidence] for b in pp],allow_nan=False).encode())
                    fused_rows+=len(pp)
                c.ww=ww
                if i==32:
                    exp=usage()+(usage()-start)*1.2*568/32+35
                    m=memory()
                    passed=exp<833 and m<=2*1024**3
                    old.atom(a.out/'admission.json',dict(passed=passed,first_images=32,arms=7,first_rows_reused=True,
                        exact_ref_32=True,measured_core_s=usage()-start,projected_total_core_s=exp,**records()))
                    if not passed:raise TimeoutError('exact seven-arm CPU or memory estimate exceeds scoped admission')
                elif i%100==0:print('ROWS',i,round(usage(),2),flush=True)
            for z in sealed.values():z.write(b'}')
        # Whole frozen derivatives are hashed before label matching. REF keeps
        # the exact established bank; never reserialize it or substitute a pool.
        seals={'REF':old.REF_SHA}
        for k,_,_,_ in order[1:]:
            check();p=a.out/f'{k}-S0.partial';f=a.out/f'{k}-S0.json.gz'
            p.rename(f);seals[k]=old.digest(f)
        for e in paths:(a.out/f'E{e:03}.spool').unlink()
        old.atom(a.out/'sealed.json',dict(inputs=BANKS,outputs=seals,images=600,arm_count=7,no_fitting=True))
        scored={}
        for k,mode,e,_ in order:
            check()
            pred=c.refs['P13E2'] if e is None else c.take(c.P.read(a.out/f'{k}-S0.json.gz'))
            check();raw=c.evaluate(pred,'P13E2-'+k)
            del pred;gc.collect()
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
