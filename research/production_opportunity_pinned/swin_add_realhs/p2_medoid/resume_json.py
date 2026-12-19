"""Recover the complete lineage audit while reusing both sealed #167-R1 stages."""
import ast
from collections import defaultdict
from dataclasses import replace
import gzip
import json
import os
import shutil
import sys

from audit_io import write_audit
from sealed import (ARM, APPROVAL, BASE_ZIP, DESIGN, LB, LB_S0, LEFT, ROOT, RUN, R1, R1_ID,
                    R1_PINS, R1_SOURCE, atomic, check, read, sha, verify)


def prior_receipts():
    for f in ('complete.json','service.json','anchor.json','predecessor.json','exact_lb_trace.log'):
        check(R1/f, R1_PINS[f])
    end=read(R1/'complete.json')
    srv=read(R1/'service.json')
    anc=read(R1/'anchor.json')
    assert (end['source'],end['approval'],end['design'],end['arm'])==(R1_SOURCE,APPROVAL,DESIGN,ARM)
    assert (end['outcome'],end['exit_code'],end['error'])==(
        'ENGINEERING_STOP',1,"AssertionError(('exact_lb_trace', 'child exit', 1))")
    assert end['accounting_complete'] and end['gpu_lock_seconds']==0 and not end['gpu_seconds_per_phase']
    assert list(end['stages'])==['anchor_txt','exact_lb_trace']
    assert [r['exit'] for r in end['stages'].values()]==[0,1] and end['package'] is None
    assert all(R1_PINS[k]==v for k,v in end['assets'].items())
    assert (srv['complete_sha'],srv['service_exit'],srv['dispatch_exit'])==(R1_PINS['complete.json'],1,1)
    assert (anc['exit_code'],anc['original_lb_final_txt_exact_images'],anc['lb_zip_sha'],
            anc['lb_s0_sha'],anc['unchanged_original_61_7_sha'])==(0,1000,BASE_ZIP,LB_S0,LEFT['zip_sha'])
    assert not any((R1/k).exists() for k in ('fusion.json','sam.json','delivery'))
    log=(R1/'exact_lb_trace.log').read_text()
    assert log.rstrip().endswith('TypeError: Object of type int64 is not JSON serializable')
    assert "json.dump(delta,f,separators=" in log
    final=[x.split(' ',2)[2] for x in log.splitlines() if x.startswith('LB_EXACT_S0_MEDOID 1000 ')]
    assert len(final)==1
    count=ast.literal_eval(final[0])
    assert set(count)=={'changed','witness_not_improved','no_witness','native_bypass_preserved','old_trajectories_lt2'}
    assert all(type(n) is int and n>=0 for n in count.values())
    assert count['changed']==3662 and sum(count.values())==100000
    return end,count


def import_verified(name):
    orig=check(R1/name,R1_PINS[name])
    dest=RUN/name
    assert not dest.exists()
    tmp=RUN/(name+'.importing')
    try:
        with orig.open('rb') as src,tmp.open('xb') as out:
            shutil.copyfileobj(src,out)
            out.flush();os.fsync(out.fileno())
        check(tmp,R1_PINS[name])
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


class TargetTraceComplete(Exception):
    pass


def targeted_trace(F,stem,classes):
    """Use the real production source assembly and source weight order; stop at WBF.

    WBF is per category after prefilter, so dropping categories with no changed seat
    cannot affect a requested cluster; untouched source rows in kept classes
    maintain original per-source order, same weights and same tie behavior.
    """
    snapshot=[]
    orig=F.P.fuse_tau
    def fuse(per,weights,tau):
        assert len(per)==len(weights)==28 and sum(weights)==50.5 and tau==.001
        snapshot.append(F.trace([[b for b in route if b.category in classes] for route in per],weights,tau))
        raise TargetTraceComplete
    F.P.fuse_tau=fuse
    try:
        try:F.P.predict((stem,ARM))
        except TargetTraceComplete:pass
        else:raise AssertionError('actual WBF hook not reached')
    finally:F.P.fuse_tau=orig
    assert len(snapshot)==1
    return snapshot[0]


def resume(*,regression_only=False):
    import fusion as F
    verify()
    end,count=prior_receipts()
    anc=check(R1/'anchor.json',R1_PINS['anchor.json'])
    prediction=check(R1/'p2_s0.json.gz',R1_PINS['p2_s0.json.gz'])
    for name,h in [('research/r45_production/produce.py',F.SOURCE_HASHES[0]),
                   ('research/r44_production/fusion.py',F.SOURCE_HASHES[1]),
                   ('mmd_r29_production_assets.json','b76825ae1f282ea675c5c4e5801b2c8bddb30aa319ec7f46b2fd4a982253b2d5'),
                   ('mmd_r34_production.json','f677f09b1b4fc3bb4ec74681e497e589a3a2a367fd6d9333ddf62380044afbb8')]:
        check(ROOT/name,h)

    # Full ordered-bank contract from the original atomic writes: not a new WBF,
    # credit or label evaluation. Numeric/category/seat identity is exact.
    ref=F.unpack(F.read(check(LB/'swin_s0.json.gz',LB_S0)))
    overlay=F.unpack(F.read(prediction))
    assert set(overlay)==set(ref) and len(ref)==1000
    changed={}
    for stem,old in ref.items():
        new=overlay[stem]
        assert len(old)==len(new)==100
        inds=[]
        for j,(b,z) in enumerate(zip(old,new)):
            assert (b.category,b.confidence)==(z.category,z.confidence)
            if b.xywh!=z.xywh:
                assert F.valid_box(z)
                inds.append(j)
        if inds:changed[stem]=inds
    assert len(changed)==844 and sum(map(len,changed.values()))==count['changed']==3662

    stems,extra,model,job,head,ww,_=F.ingress()
    assert set(stems)==set(ref)
    q=F.input_record(LEFT)
    irx=F.load_bank(ROOT/q['detector'],q['candidate_sha256'],stems)
    assert sum(map(len,irx.values()))==299997
    extra['IRX-real']=F.shape(irx,stems)
    del irx
    for a in ('L','B'):
        extra['Swin-'+a]=F.shape(F.load_bank(F.bank_path(a),F.BANKS[a][1],stems),stems)
    adds=[*job['r45'],['IRX-real',2],['Swin-L',2],['Swin-B',2]]
    assert ww+[2,2]==F.read(LB/'fusion.json')['source_weights'] and len(ww)==len(F.TRAJ)==26 and sum(ww+[2,2])==50.5
    F.P._S['jobs'][ARM]=(F.case,adds,job['tau'],model)

    rebuilt={}
    # Select only classes containing already-sealed changes; not tuning or
    # changing output selection, score, order, matches, or label use.
    for i,(stem,which) in enumerate(((s,changed[s]) for s in stems if s in changed),1):
        old=ref[stem];new=overlay[stem]
        matching=defaultdict(list)
        fused,clusters=targeted_trace(F,stem,{old[j].category for j in which})
        for b,c in zip(fused,clusters):
            matching[b.category,b.xywh].append((b,c))
        audit=[]
        for j in which:
            b=old[j]
            hit=matching[b.category,b.xywh]
            assert len(hit)==1,('changed seat cannot be tied to one original WBF cluster',stem,j,len(hit))
            wbf,c=hit[0]
            raw=replace(wbf,confidence=b.confidence)
            assert raw==b
            if i==1 and j==which[0]:
                previous=F.agreement
                vals=[]
                def observed(*args):
                    x=previous(*args)
                    vals.append(x)
                    return x
                try:
                    F.agreement=observed
                    proposed,note,why=F.medoid(raw,c)
                finally:F.agreement=previous
                assert len(vals)==2 and isinstance(vals[0],F.np.int64)
                try:json.dumps(dict(note,agreement=vals))
                except TypeError as exc:
                    assert str(exc)=='Object of type int64 is not JSON serializable'
                else:raise AssertionError('actual original row did not reproduce its serialization failure')
            else:proposed,note,why=F.medoid(raw,c)
            assert why=='changed' and note and proposed==new[j],('frozen coordinate/seat association disagreement',stem,j)
            audit.append(dict(seat=j,**note))
        rebuilt[stem]=audit
        if i==1:
            # The interrupted original real row provides an independent partial
            # checksum: ALL recorded lineage fields before the failed agreement
            # serialized identically. Expect the missing scalars, never accept
            # the old short gzip as a JSON proof.
            with gzip.open(check(R1/'fixed-seat-audit.json.gz',R1_PINS['fixed-seat-audit.json.gz']),'rt') as f:
                partial=f.read()
            one=json.dumps({stem:audit[:1]},separators=(',',':'),allow_nan=False)
            assert one.startswith(partial) and partial.endswith('"agreement":[')
            assert all(type(x) is int for x in audit[0]['agreement'])
            print('ACTUAL_INTERRUPTED_ROW_EXACT_PREFIX_AND_COMPLETED_JSON',flush=True)
            if regression_only:return
        if i%200==0:print('TARGETED_LINEAGE_REBUILT',i,flush=True)
    assert len(rebuilt)==844 and sum(map(len,rebuilt.values()))==3662
    assert anc.is_file()
    import_verified('anchor.json')
    out=import_verified('p2_s0.json.gz')
    audit=RUN/'fixed-seat-audit.json.gz'
    write_audit(audit,rebuilt)
    with gzip.open(audit,'rt') as f:
        assert json.load(f)==rebuilt
    atomic(RUN/'fusion.json',dict(exit_code=0,images=1000,rows=100000,lb_s0_sha=LB_S0,source_weights=ww+[2,2],
        sources=28,total_weight=50.5,realcredit_sha=head['sha256'],original_lb_s0_exact_images=1000,original_lb_s0_exact_rows=100000,
        first_32_vendor_wbf_exact=True,prediction_sha256=sha(out),changed_s0_images=len(rebuilt),selection=count,
        source_roles=dict(old=list(F.TRAJ),witness=['L','B']),audit_sha=sha(audit),positive_source='pinned prior real CPU replay',
        reran_realcredit_nms_top100=False,reran_original_txt=False,reconstructed_changed_rows=3662,prior_source=R1_SOURCE,
        prior_receipt_sha=R1_PINS['complete.json'],prior_s0_sha=R1_PINS['p2_s0.json.gz']))
    print('RECOVERED_COMPLETE_AUDIT_AND_IDENTICAL_S0',flush=True)

if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        assert sys.argv[1]=='audit'
        resume()
