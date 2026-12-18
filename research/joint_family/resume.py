"""Approved continuation: the one frozen old-275 factorial only."""
from collections import Counter
import json,math,os,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import formal as f

PREV=f.ROOT/'runs/research/joint-family-h600-20261218a'
HISTORY={
 'selection-lock.json':'02f973ca64ad184817a0b11e101bc76ef71e82204806b1c0f6925a182ba5dc1e',
 'admission.json':'eb8d6ed43d71a5f237476422c8833f0d09b589ca1305d1e5dbe6245da654a0d4',
 'pilot-seal.json':'dc427c28ac67cbf9458ef1722f959d4b019397a49d9de21efcbfa69dcc9806ca',
 'pilot-result.json':'808e8016603b2556dc0c2212677e6e3fe8ae2057d710af98c5d79b99571d0de3',
 'discovery-seal.json':'434949187fff55db43c82b2cfc5f7ef565d488a1561db15a546c33cdf4ddf652',
 'discovery-result.json':'5cd6082226dcb6573c4d3a9e8ae9c1689d5603fbe71fcb249188c1261fa0755a',
 'STOP.json':'6c72eff7731904d282a5a54665e1b85ec96b0044dce301c688f1080b573fc166',
 'service.receipt':'0cfa710d256c97994f2537d520fa17d382ea34ef9c8fab9dbe104dbcd078d103',
}
STARTUP_ONLY=f.ROOT/'runs/research/joint-family-h600-20261218b'
STARTUP_RECEIPT='bee80228f939d82158b20a2f7fbb818ef17660b2fd5aa3a54fe49a32221ca1b9'
USED=1223.459624 # 1223.349624 + 0.110 conservatively charged failed startup
PRIOR_WALL=1222.034623019048
PRIOR_DISK=119754349
f.MAXCPU=3000.-USED
f.MAXDISK=int(.8*2**30)-PRIOR_DISK
START=time.monotonic()

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('NVIDIA_VISIBLE_DEVICES')=='none'
    assert os.sched_getaffinity(0)=={6} and (f.CG/'memory.swap.max').read_text().strip()=='0'
    f.check(f.CORE,f.CORE_SHA); f.check(f.CODE/'design.json',f.PLAN_SHA); f.check(f.CODE/'joint.py',f.ALGO_SHA)
    for p,h in HISTORY.items():f.check(PREV/p,h)
    f.check(STARTUP_ONLY/'service.receipt',STARTUP_RECEIPT)
    if any((STARTUP_ONLY/z).exists() for z in ('adopted-selection.json','reserve-seal.json','RESULT.json')):
        raise ValueError('startup attempt completed or progressed unexpectedly')
    if (PREV/'reserve-seal.json').exists() or (PREV/'RESULT.json').exists():
        raise ValueError('reserve already produced a sealed or scored result')
    choice=f.load_json(PREV/'selection-lock.json')
    use=(choice['W'],choice['G'])
    oldad=f.load_json(PREV/'admission.json')
    oldd=f.load_json(PREV/'discovery-seal.json')
    pp=f.load_json(PREV/'pilot-result.json')
    dd=f.load_json(PREV/'discovery-result.json')
    params=f.load_json(f.CODE/'design.json')
    if not (oldad['exact_stock_and_candidate_members'] and not oldad['labels_opened'] and
       oldad['verified_pairs']==64 and pp['aggregate']['actual_new_score_calls']==54 and
       dd['actual_new_score_calls']==16 and oldd['scope']==325 and
       choice['discovery_scope_seals']==oldd['pools'] and not choice['any_this_trial_reserve_output_seen'] and
       params['votes'][choice['W']]==choice['W_physical_config'] and use==('D1+-high','SHARED-HALF')):
        raise ValueError('wrong or incomplete locked discovery scopes')
    prior=f.load_json(f.check(f.OLD/'RESULT.json',f.OLD_RESULT))
    sys.path[:0]=[str(f.CODE),str(f.CORE.parent)]
    import core as c
    import joint as j
    rec=c.spec['folds']
    assert rec['sha256']==f.FOLDS_SHA
    doc=c.P.read(c.Ev.checked(f.ROOT,rec))['folds']
    scene={r['stem']:str(r['scene']) for g in doc for r in g}
    _,reserve=j.base.scene_partition(c.stems,scene)
    if len(reserve)!=275 or len({scene[s] for s in reserve})!=182:
        raise ValueError('locked 275 subset differs')
    C=oldad['cost_s']['capture']; G=oldad['cost_s']['all_geometry']
    u=f.resources(); predicted=u+1.2*(550*(2*C+1.2*G)+30.)
    if predicted>f.MAXCPU:raise RuntimeError(('insufficient remaining CPU budget',predicted))
    adopted=f.put('adopted-selection.json',dict(previous_hashes=HISTORY,failed_startup_receipt=STARTUP_RECEIPT,frozen=f.FROZEN,choice=choice,
      discarded_unsealed_previous_frames=True,finished_discovery_scores_reused=70,
      has_new_reserve_scores=False,used_prior_cpu_s=USED,exact_remaining_cpu_s=f.MAXCPU,
      prior_new_disk_bytes=PRIOR_DISK,remaining_new_disk_bytes=f.MAXDISK,
      projected_cpu_s=predicted))
    print('LOCKED_RESERVE_ONLY',HISTORY['selection-lock.json'],use,'projected_CPU_s',predicted,flush=True)
    results={}
    for p in f.POOLS:
        c.switch(p)
        spec=params['exact_physical_weight_vectors'][p]
        if tuple(c.labels)!=tuple(spec['ordered_slot_ids']) or not all(
             math.isclose(w,q,rel_tol=0,abs_tol=1e-12) for w,q in zip(c.ww,spec['old'])):
            raise ValueError('fixed physical REF identities differ')
        pinned={'P2E2':'144c048edc8a3fc6a792388f67d4cee9efaa34fa4108efcb5139acd34e402388','P13E2':'21a645b25f94d324d23c1e4cb213c709d511d945eae00b23e01967a927876db2'}
        if c.scope[p]['sha256']!=pinned[p]:raise ValueError('old physical REF identity differs')
        w=j.intra_slots(j.to_slots(c.ww,j.base.MATURE_FAMILY,choice['W_physical_config']['family']),
          j.base.MATURE_FAMILY,choice['W_physical_config']['intra'])
        if any(not math.isclose(a,b,rel_tol=0,abs_tol=1e-12) for a,b in zip(w,spec['frozen_variants'][choice['W']])):
            raise ValueError('locked exact physical weight vector differs')
        work={}; stats={}; events={}; chunks=[]
        for ix in range(0,len(reserve),32):
            scope=reserve[ix:ix+32]
            part={}; st={}; ev={}
            f.resources()
            for n,s in enumerate(scope,1):
                native=[f[s] for _,f,_ in c.streams]
                rows,a=j.locked_factorial(c,native,s,c.refs[p][s],choice['W_physical_config'],choice['G'])
                for k,bs in rows.items():
                    if len(bs)>100 or not all(c.valid_box(b) for b in bs):
                        raise ValueError('illegal locked factorial output')
                    part.setdefault(k,{})[s]=bs
                for k,(m,e) in a.items():
                    for field,b in m.items():st.setdefault(k,Counter())[field]+=b
                    if e:ev.setdefault(k,[]).append((s,e))
                if n%12==0:f.resources()  # unchanged I/O/pressure stop policy
            ck=f.pkl_save(f'reserve-chunk-{ix//32:02}',p,scope,part,st,ev)
            chunks.append(ck)
            f.put(f'reserve-checkpoint-{p}-{ix//32:02}.json',dict(prior=HISTORY['selection-lock.json'],
                 verified_through=ix+len(scope),sealed=ck,labels_opened=False))
            for arm,d in part.items():work.setdefault(arm,{}).update(d)
            for arm,r in st.items():
                for k,v in r.items():stats.setdefault(arm,Counter())[k]+=v
            for arm,l in ev.items():events.setdefault(arm,[]).extend(l)
            print('CHUNK_SEALED',p,ix+len(scope),f.cpu(),flush=True)
        results[p]=f.pkl_save('reserve',p,reserve,work,stats,events)
        del work,stats,events
        f.put(f'reserve-pool-seal-{p}.json',dict(scope=275,prior=HISTORY['selection-lock.json'],
              archived=results[p],chunks=chunks,labels_opened=False))
    sr=f.put('reserve-seal.json',dict(scope=275,prior=HISTORY['selection-lock.json'],pools=results,
             continuation_only=True,labels_opened=False))
    f.check(PREV/'selection-lock.json',HISTORY['selection-lock.json'])
    out=f.score(c,'reserve',reserve,scene,182,results,prior)
    f.put('RESULT.json',dict(outcome='COMPLETE_RESERVE_ONLY',locked_selection=choice,prior=HISTORY,
       adopted=adopted,seal=sr,holdout_exploratory=out,previous_new_formal_scores=70,
       this_new_formal_scores=out['actual_new_score_calls'],counts=results,
       failed_startup_receipt=STARTUP_RECEIPT,previous_cpu_s=USED,cpu_s=f.resources(),wall_s=time.monotonic()-START,gpu=0,production=0,sam=0,test1000=0))
    print('COMPLETE_RESERVE_ONLY',f.cpu(),use,flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        f.put('STOP.json',dict(outcome='RESOURCE_OR_ENGINEERING_STOP_RESERVE_ONLY',previous_cpu_s=USED,
           selection_sha256=HISTORY['selection-lock.json'],type=type(e).__name__,detail=str(e),
           cpu_s=f.cpu(),wall_s=time.monotonic()-START))
        raise
