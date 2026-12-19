"""One authorized mature L FULL geometry bypass; no GPU, no former AP replay."""
import gzip
import io
import json
import os
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import sys
import time

from native_box_bypass import final_competition
from stage_trace import paired_lineage, source_signatures
from flat_ingress import native_ingress

APPROVAL='Sentinel_8d708ce5b8108191bdc1009cb4899072'
CPU=720;WALL=960;RAM=4<<30;DISK=int(.45*(1<<30))
BANK='1c5ef9c156c7dfece7247d63b826276967b7bd9fc9b0ed2384f3a9100142525e'
PREV='ca2b9b4eaea77d653b91bde1a5738db7fd3e581ce027b601e1856cf8387cfa93'
RESULT='fe764b5b276d7586efa0cd101545171596628f0ec7a5f4f22559fb261e7c27ef'
SCORE_PY='0a7622d26b053961a130c8fce6ed5581c5222efb26254752f0ba39d452edfcc1'
OLD_LINEAGE='0a4eb5ecdffaf4c8c641136de2b1b139bfbc77435ac2f2ccc2caedd65b3c01a8'
SEALED_NPZ={'P2E2':'88f31edf3382bbd4b964936e01e3ebe9c7de8085e7c435126623aee7f1e24fe4',
            'P13E2':'96c0aa5d3eedb0bca2c8a477ae2f0e5ffa4618019e658f57c8c0d236556c2ad4'}


def require(ok,message):
    if not ok:raise ValueError(message)


def membership_only(core,per,ids):
    _,raw=core.trace(per,.75)
    lookup=source_signatures(per,ids,core.ww.tolist())
    members=[]
    for group in raw:
        tier=[]
        for r in group:
            i=int(r[3]);key=(int(r[0]),float(r[1]),*map(float,r[4:8]))
            row_ids=lookup[i].get(key)
            require(bool(row_ids),'unbound native same-source membership')
            tier.append(tuple((i,k) for k in row_ids))
        members.append(tuple(tier))
    return members


def main(out,permit,s):
    from postproc_eval import above_cutoff
    from e05_competition_eval import valid_box
    from common import OUT,ROOT,HIST,MANIFEST,HOST,ASSET,POOL_ASSET,rd,ck,resources,cg,publish,sha,CORE,module,commit
    import e6_mature_replay as old
    import lb_frozen_mature_replay as lb
    p=rd(permit); c=cg(); started=time.monotonic()
    require((p['approval'],p['source_bank_sha256'],p['invocation'])==(APPROVAL,BANK,os.getenv('INVOCATION_ID'))
            and [p[k] for k in ('cpu_seconds','wall_seconds','ram_bytes','disk_bytes','cuda')]==[CPU,WALL,RAM,DISK,False]
            and os.sched_getaffinity(0)=={6} and os.getenv('CUDA_VISIBLE_DEVICES')=='' and 'MMD_GPU_LOCK_FD' not in os.environ
            and int((c/'memory.max').read_text())==RAM and int((c/'memory.swap.max').read_text())==0,
            'not native exact confined scope')
    G=module(ck(HOST,ASSET[HOST]),'bypass_original_runtime_guard')
    guard=G.RuntimeGuard(lambda x:print(json.dumps(x),flush=True))
    live=ROOT/'runs/ops/training-queue/state.json'
    def state():
        return dict(**resources(c),active_wall_s=time.monotonic()-started,
            disk_bytes=sum(x.stat().st_size for x in out.parent.rglob('*') if x.is_file() and not x.is_symlink()))
    def gate(projected=0):
        guard.check();q=rd(live);u=state()
        require(q.get('paused') and not q.get('release_fence') and not any(z['status']=='running' for z in q['tasks']),
                'native GPU priority lead has resumed; safe engineering stop')
        require(u['cpu_s']+projected<CPU-8 and u['active_wall_s']+projected<WALL-12
            and not u['swap_now'] and u['disk_bytes']<DISK,'CPU/wall/space admission failed; original hard budgets remain')
    gate()
    seal,bank,_=s.sealed();require(seal['bank_sha256']==BANK,'input L FULL identity drift')
    before=rd(ck(OUT/'score-result.json',RESULT)); older=rd(ck(HIST/'complete.json',PREV))
    ck(ROOT/'runs/research/astra-swinl-e6-transfer-lineage-20261219a/diagnostic/complete.json',OLD_LINEAGE)
    env=old.read(old.MANIFEST)['environment']
    require({k:version(k) for k in env}==env and sha(CORE)==old.CORE_SHA,'historic scorer/runtime mismatch')
    core=old.mod(CORE,'original_s0_for_fixed_native_box'); np=core.np
    require(set(old.ANCHORS)==set(SEALED_NPZ),'fixed two-pool scope')
    native,_=old.bank(core); b=lb.swb(core)
    raw_b=old.read(ck(lb.B/'export/fusion-raw300.json',lb.B_SHA))
    ims=rd(MANIFEST)['images']
    require([Path(x['file_name']).stem for x in ims]==core.stems and len(ims)==600,'scope changed')
    out.mkdir(exist_ok=False)
    core.OUT=out
    pools=list(old.ANCHORS); prediction={p:{} for p in pools}; sums={p:Counter() for p in pools}; blocks={}
    def one_image(z,j):
        r=ims[j];k=core.stems[j]
        require((z['image_id'],z['image'],z['width'],z['height'])==(r['id'],r['file_name'],r['width'],r['height']),
             'L image identity')
        brows=raw_b['rows'][k]; bobj=[core.Box(int(rr[0]),tuple(rr[1:5]),float(rr[5])) for rr in brows]
        borg={id(bb):r[6]*12+r[0] for bb,r in zip(bobj,brows,strict=True)}
        kept=core.nms(bobj,.7)
        require(kept==b[k] and len({borg[id(x)] for x in kept})==len(kept),'old B identity')
        lbank={arm:native_ingress(z,arm,px_rows=s.px_rows,unpack=core.E.unpack,nms=core.nms,
                  old_ingress=native[k] if arm=='NATIVE' else None)[1] for arm in ('NATIVE','FULL')}
        for pool,(_,vote,refsha) in old.ANCHORS.items():
            if j==0:ck(core.DATA/'fixed_pool'/pool/'predictions.json.gz',refsha)
            base=core.ww;core.switch(pool)
            require(len(core.labels)==25 and core.labels.count('C3')==1 and float(base.sum())==vote,'mature source role changed')
            start=(j//30)*30
            if pool not in blocks or blocks[pool][0]!=start:
                file=OUT/'scoring'/f'{pool}-FULL-{start:03}.json.gz'
                st=rd(file.with_suffix('.seal.json'))
                require(st['scope']==pool+'-FULL' and st['source_bank_sha256']==BANK
                        and st['stems']==core.stems[start:start+30],'historical FULL fragment identity')
                with gzip.open(ck(file,st['sha256']),'rt') as f:
                    packets=json.load(f)
                require(list(packets)==st['stems'],'historical FULL ordered frame scope')
                blocks[pool]=start,core.E.unpack(packets)
            pp=[stream[k] for _,stream,_ in core.streams]
            pids=[list(range(len(xs))) for xs in pp]
            def ingress(rows):
                return pp+[[r for _,r in rows],b[k]],pids+[[i for i,_ in rows],[borg[id(x)] for x in kept]]
            try:
                core.ww=np.r_[base,2.,2.]
                np0,np1=ingress(lbank['NATIVE']); m=membership_only(core,np0,np1)
                fp0,fp1=ingress(lbank['FULL']); tr=paired_lineage(core,fp0,fp1,k,above_cutoff)
                require(tr['final']==blocks[pool][1][k],f'FULL exact reference mismatch {pool}/{j}')
                fin,counts=final_competition(m,tr,lbank['FULL'],len(pp),valid_box,core.nms,core.submit)
                require(len(fin)<=100 and all(valid_box(x) for x in fin),'new invalid geometry or pipeline capacity')
                prediction[pool][k]=fin
                sums[pool].update(counts)
            finally:core.ww=base
    with gzip.open(bank,'rt') as f:
        t=state();
        for j in range(32):one_image(json.loads(next(f)),j)
        dt=max(state()['cpu_s']-t['cpu_s'],state()['active_wall_s']-t['active_wall_s'])
        rem=1.20*dt*(568/32)+95
        gate(rem)
        publish(out/'prefix32.json',dict(outcome='EXACT_64_FULL_IMAGES_AND_FIXED_CREDIT_PASS_BEFORE_GT',projected_remaining_s=rem,
            read_label=False,full_image_parities=64,per_pool=sums,resource=state()))
        for j in range(32,600):
            one_image(json.loads(next(f)),j)
            if j%8==7:gate()
        require(not f.read(),'extra frame in authoritative sealed bank')
    require(all(list(prediction[p])==core.stems for p in pools),'incomplete projected outputs')
    require(sum(sums[p]['coordinates_changed'] for p in pools)>0,'no effective geometry change in either true pool')
    # First physical truth read happens only now, after complete geometry construction.
    key=ROOT/'runs/val/mmd-r9b/joint-v1/truth.json.gz';ck(key,POOL_ASSET[key]);gate()
    answer={}
    def load_npz(path,sha256):
        with np.load(ck(path,sha256),allow_pickle=False) as obj:
            require(list(obj['stems'])==core.stems,'scorer image order differs')
            return dict(obj)
    for pool in pools:
        n=load_npz(HIST/'ledger'/f'{pool}-LB.npz',POOL_ASSET[HIST/'ledger'/f'{pool}-LB.npz'])
        f=load_npz(OUT/'scoring'/f'{pool}-FULL.npz',SEALED_NPZ[pool])
        z=before['pools'][pool];old_ref=z['arms']['FULL']; old_pair=core.delta(f,n)
        require(n['ap'][0,0]==z['native_LB_baseline_pct'] and np.array_equal(f['ap'][0],old_ref['ap'])
                 and older['pools'][pool]['arms']['LB']['prediction_sha256'], 'sealed benchmark authority')
        require(all(np.array_equal(old_pair[k],old_ref['paired_vs_own_native'][k]) for k in old_pair),'historical paired AP arrays')
        gate(20)
        tag=pool+'-FULL-PRENMS-L-NATIVE-BOX'
        aa=core.evaluate(prediction[pool],tag)
        gate()
        packet=out/(tag+'-S0.json.gz');temp=packet.with_name('.'+packet.name+'.pending')
        with temp.open('xb') as raw:
            with gzip.GzipFile(fileobj=raw,mode='wb',compresslevel=1,mtime=0) as zp:
                with io.TextIOWrapper(zp,encoding='utf-8') as txt:
                    json.dump({s:[[t.category,*t.xywh,t.confidence] for t in rows] for s,rows in prediction[pool].items()},txt,
                              allow_nan=False,separators=(',',':'))
            raw.flush();os.fsync(raw.fileno())
        commit(temp,packet)
        answer[pool]=dict(native_ap=n['ap'][0],full_ap=f['ap'][0],new=core.stat(aa),
            new_vs_full=core.delta(aa,f),new_vs_native=core.delta(aa,n),changes=sums[pool],
            prediction_sha256=sha(packet),ap_sha256=sha(out/(tag+'.npz')))
        publish(out/(pool+'-result.json'),answer[pool]);gate()
    publish(out/'complete.json',dict(outcome='COMPLETE_ONE_PRENMS_NATIVE_COORDINATE_ARM',historical_replay_ap=False,
        source_old_lineage=OLD_LINEAGE,approved=APPROVAL,pools=answer,resources=state(),gpu=False,fit=False,production=False,test1000=False))


if __name__=='__main__':
    require(len(sys.argv)==3 and os.getenv('INVOCATION_ID') and os.getenv('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={6},
            'only actual protected native CPU')
    out,permit=map(Path,sys.argv[1:]);require(out.is_absolute() and permit.parent==out.parent and not out.exists(),'one-shot exact scope')
    root=Path.home()/'projects/mmd'
    prior=root/'runs/research/astra-swinl-e6-h600-precision-20261219a-r1/source'
    hist=root/'runs/research/astra-codetr-l6-b10-append-dual-20261218a'
    sys.path[:0]=[str(prior),str(hist),str(root)]
    from common import ck,POOL_ASSET,cg,resources,module,publish
    ck(prior/'score.py',SCORE_PY)
    for nm in ('e6_mature_replay.py','lb_frozen_mature_replay.py'):
        ck(hist/nm,POOL_ASSET[hist/nm])
    s=module(prior/'score.py','original_locked_scorer')
    try:main(out,permit,s)
    except BaseException as e:
        if out.is_dir():publish(out/'stop.json',dict(outcome='ENGINEERING_STOP_NO_NEW_AP_CLAIM',error=repr(e),resources=resources(cg())))
        raise
