"""One late S11 tail action, never rerun upstream WBF or a detector."""
from collections import Counter
from pathlib import Path
import gzip
import json
import math
import os
import sys

SRC=Path(__file__).resolve().parent
sys.path.insert(1,str(Path.cwd()))
from sealed import ROOT,RUN,LB,LB_S0,BASE_ZIP,CONTRACTS,atomic,check,read,sha,verify
from lineage_io import write_lineage
from e05_competition_eval import Box,CLASSES,valid_box,top_predictions
from postproc_eval import CUTOFF,submit
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import arr,iou_matrix
import numpy as np

ALPHA=.03
DUP=.98
SLOTS=(12,13,14)
R29='b76825ae1f282ea675c5c4e5801b2c8bddb30aa319ec7f46b2fd4a982253b2d5'
OLD_IDS='d8a59206b60f139cf321de0aceab9474d2d3aa4a4dd2fe360567e0b6ea8c21df'
BANK={
 12:('R','runs/val/mmd-r10-rtdetr-full-jobs/job-20261127-082551/test-candidates','73dd9f4c594913e9aa32e34872f71ed212303b376c4ec31db014ae5d649045c1','fdf05800f2bd44e053582ea05b58fc0ef2df8d0f448319e08d637e949df673c1','5d8cf98a4780d21b49469d3c44edea4b2396671987d8e1d4191044bf8d941a88',13703392),
 13:('D','runs/val/mmd-r13-v08-jobs/job-20261128-202110/deim-test-candidates','7b4be3a3e29f2fef492c1d01bdfe7aaa11808d0d1c011180712f15905ca4874c','81ff97e6fa41484aac7c7e8831ed5f28b92ca14f9fba205682a7110fc7c8c828','5c73e3b3be742ad055909eb4250dfac394a7e8918f572f0893191be78228b468',8577459),
 14:('F','runs/production/full-inference-20261213a/RFFull','f1d0f8c670a4825e13f2067d25211e366d5c93a37361db57e5353635a7f5bb56','5c52933009e2570ebdccd0d3719ebf8387618f706ed8de8fe2fc5fde00332267','8a066860088024a1c28ed662caab43f94b12bce9277b8aae57b654f76c080ea1',6222957)}
TOOLS={'e05_competition_eval.py':'22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2',
 'postproc_eval.py':'cdb6f6eef11ee59e5a4c010347c018ad7e7bd2529c7c76c9a3803f559675d702',
 'r9_cpu/d2_rt_duplicates_lib.py':'57a903a5451e3ab2c4992ed86dc4ed98b4dfe59ee84e1b32a9da1ac82528c394',
 'r9_cpu/util.py':'5bfadeed3aa9f94b0005b3cc026cba26840b723330c09bcccc5c044e73a92208'}

def tail(anchor,source,C):
    if submit(anchor,0)!=anchor:
        raise ValueError('original LB S0 not identical under original submit cutoff and score competition')
    cl,xy,_=arr(anchor);new=[];origin={};orig={id(b):(0,j) for j,b in enumerate(anchor)}
    C['baseline_rows']+=len(anchor)
    for slot in SLOTS:
        p=f'slot{slot}_'
        v=source[slot];C[p+'native_input']+=len(v)
        ordinal={id(b):i for i,b in enumerate(v)}
        active=nms(v,.70);C[p+'native_nms70']+=len(active)
        eligible=[b for b in active if b.confidence>=CUTOFF];C[p+'eligible_input_cutoff']+=len(eligible)
        if not eligible:continue
        ec,ex,_=arr(eligible);ex=np.clip(ex,0,1)
        positive=(ex[:,2]-ex[:,0])*(ex[:,3]-ex[:,1])>0
        ious=iou_matrix(ex,xy)*(ec[:,None]==cl[None,:])
        near=ious.max(1)>=DUP if len(anchor) else np.zeros(len(eligible),bool)
        C[p+'rejected_duplicate_against_original']+=int((near&positive).sum())
        C[p+'rejected_bad_clipped_area']+=int((~positive).sum())
        for i in np.flatnonzero((~near)&positive):
            x,y,u,v=ex[i]
            b=Box(int(ec[i]),((x+u)/2,(y+v)/2,u-x,v-y),min(float(eligible[i].confidence*ALPHA),1.0))
            if not valid_box(b):raise ValueError('unexpected clipped donor')
            new.append(b);origin[id(b)]=(slot,ordinal[id(eligible[i])])
            C[p+'append_pre_competition']+=1
            C[p+'above_output_cutoff']+=b.confidence>CUTOFF
    out=submit([*anchor,*new],0)
    C['total_accepted_new']+=sum(id(b) in origin for b in out)
    C['displaced_original']+=len(orig.keys()-{id(b) for b in out})
    for b in out:
        k=origin.get(id(b))
        if k is not None:C[f'slot{k[0]}_kept_top100']+=1
    C['changed_images']+=out!=anchor
    C['rows_after']+=len(out)
    ids=[id(b) for b in out]
    return out,[orig[k] if k in orig else origin[k] for k in ids]

def open_rows(path,stems,expected_raw):
    with gzip.open(path,'rt',encoding='utf8') as f:d=json.load(f)
    if not isinstance(d,dict) or set(d)!=set(stems):raise ValueError('wrong pinned native or LB row universe')
    for s in stems:
        v=d[s]
        if not isinstance(v,list) or len(v)>(300 if expected_raw else 100):
            raise ValueError('wrong native/LB row cap')
        box=[]
        for q in v:
            if (not isinstance(q,list) or len(q)!=6 or
                any(type(x) not in (int,float) or not math.isfinite(x) for x in q) or
                q[0]!=int(q[0]) or not 0<=q[0]<len(CLASSES) or
                any(not 0<=x<=1 for x in q[1:])):
                raise ValueError('wrong native/LB field')
            box.append(Box(int(q[0]),tuple(map(float,q[1:5])),float(q[5])))
        if not expected_raw and top_predictions(box)!=box:raise ValueError('original S0 order/version')
        d[s]=box
    return {s:d[s] for s in stems}

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    for p,h in TOOLS.items():check(ROOT/p,h)
    # Geometry anchor child has already replayed 1000 actual LB TXT under the host guard.
    a=read(RUN/'anchor.json')
    assert a['original_lb_final_txt_exact_images']==1000 and a['lb_zip_sha']==BASE_ZIP and a['lb_s0_sha']==LB_S0
    verify()
    official=read(check(ROOT/'runs/data/mmd-test1000-identity/identity.json',CONTRACTS['identity_sha']))
    files=official['official_visible_ids']
    stems=[Path(s).stem for s in files]
    assert files==sorted(set(files)) and len(stems)==len(set(stems))==1000
    idx=read(check(ROOT/'mmd_r29_production_assets.json',R29))
    assert idx['test_identity_sha256']==CONTRACTS['identity_sha'] and idx['image_list_sha256']==OLD_IDS
    donor={};notes={}
    for slot,(role,folder,cp,bank_digest,report_digest,size) in BANK.items():
        d=ROOT/folder
        rep=read(check(d/'report.json',report_digest))
        b=check(d/'candidates.json.gz',bank_digest)
        assert b.stat().st_size==size and rep['candidate_sha256']==bank_digest
        assert rep['images']==1000 and rep['image_stems']==stems
        assert not rep.get('labels_read',False)
        assert rep.get('checkpoint_sha256',rep.get('checkpoint',{}).get('checkpoint_sha256'))==cp
        if slot!=14:
            i=idx['members'][slot]
            assert i['id']==role and i['path']==b.relative_to(ROOT).as_posix() and i['sha256']==bank_digest
            assert rep['scope']=='test' and rep['image_list_sha256']==OLD_IDS and rep['nms'] is False and rep['preview'] is False
        else:
            c=rep['candidate_contract']
            assert rep['split']=='Test1000' and rep['exit_code']==0 and rep['ema_used'] and rep['last_epoch']==49
            assert rep['identity_sha256']==CONTRACTS['identity_sha'] and c['nms'] is False and c['resolution']==1024 and c['topk']==300
        donor[slot]=open_rows(b,stems,True)
        notes[str(slot)]=dict(role=role,checkpoint_sha256=cp,candidate_sha256=bank_digest,report_sha256=report_digest)
    original=open_rows(check(LB/'swin_s0.json.gz',LB_S0),stems,False)
    assert sum(map(len,original.values()))==100000
    out={};C=Counter()
    audit=RUN/'late-seat-lineage.jsonl.gz'
    with write_lineage(audit,stems,SLOTS) as emit:
        for s in stems:
            out[s],origins=tail(original[s],{j:donor[j][s] for j in SLOTS},C)
            assert len(out[s])==100 and len(origins)==len(out[s])
            emit(s,origins)
        if not C['changed_images']:raise ValueError('no new accepted output; no duplicate package')
    from r24_data import write_predictions
    o=RUN/'r16_s0.json.gz'
    write_predictions(o,out)
    # Every archived incumbent retained through tail has the same object, while every tail
    # has a stable existing native ordinal, not a second source vote.
    roundtrip=open_rows(o,stems,False)
    assert all(roundtrip[s]==out[s] for s in stems),'sealed candidate rows changed during serialization'
    atomic(RUN/'fusion.json',dict(original_lb_s0_exact_images=1000,lb_s0_sha=LB_S0,prediction_sha256=sha(o),
      audit_sha256=sha(audit),audit_images=1000,audit_rows=100000,source_count=28,source_weight_total=50.5,donors=notes,counts=dict(C),
      rule=dict(native_nms=.70,multiplier=ALPHA,duplicate_max_iou_exclusive=DUP,no_refusion=True,recredit_tail=False),
      images=len(out),exit_code=0))

if __name__=='__main__':
    if sys.argv[1:]!=['overlay']:raise SystemExit('only R16 overlay')
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):main()
