"""Label-free one-package Real+HS competition exception. No seat or geometry updates."""
import sys,time,hashlib,os,importlib.util
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
from dataclasses import replace
from collections import Counter
import joblib
import numpy as np

from prod_contract import *
SRC=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(SRC/'h1'),str(SRC/'h3_screen')]
import prod_lineage_helpers as M
from r22 import features
from rank import C as T,support
from transfer import setup
from e05_competition_eval import iou,Box,top_predictions
from r9_cpu.d2_rt_duplicates_lib import nms
from postproc_eval import submit
from research.r45_production import produce as R45
from research.r44_production import fusion as F
from research.r44_production.common import cases,RECIPE
from r32_production import text
from r32_cross_package import results_audit
from make_results_zip import check_archive,write_archive
import r15_score as P

def witness(path,sha0,stems,floor=False):
    assert sha(path)==sha0
    a=P.read(path); raw=T.E.unpack(a.get('rows',a));assert set(raw)==set(stems)
    return {s:nms([b for b in raw[s] if b.confidence>=.001] if floor else raw[s],.7) for s in stems}

def signed_hg(anchor,geometry_plan):
    # A research helper imports a differently instrumented hedge module.
    # Bind the signed producer explicitly rather than relying on the import cache.
    path=HG/'hedge.py'
    assert sha(path)==anchor['identity']['hedge_sha256']
    spec=importlib.util.spec_from_file_location('r22_exact_production_hg1',path)
    H=importlib.util.module_from_spec(spec);spec.loader.exec_module(H)
    assert sha(H.PROTOCOL)==anchor['identity']['protocol_sha256']
    strength=ROOT/'runs/research/sam-geometry-20261212/strength-47bb080/research/sam_geometry_20261212'
    sys.path[:0]=[str(HG),str(G1),str(strength)]
    G,V,L,B=H.setup(str(G1))
    assert sha(Path(G.__file__))==geometry_plan['contracts']['common_sha'] and sha(G.PROTOCOL)==geometry_plan['contracts']['protocol_sha']
    assert sha(Path(L.__file__))==anchor['identity']['rule_sha256']
    from production_strength import interpolate
    return H,G,L,interpolate

def stage_anchor():
    t0=time.monotonic()
    receipt=gate()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert sha(S0)==S0_SHA and sha(PRIM)==PRIM_SHA and sha(ANCHOR)==ANCHOR_SHA and sha(ID)==IDENT
    cp=JOB/'source'
    plan=read(cp/'frozen-plan.json');geometry_plan=read(cp/'frozen.json')
    anchor=read(REC);real=read(S0.parent/'manifest.json');sam=read(PRIM.parent/'manifest.json')
    assert anchor['results_zip_sha256']==ANCHOR_SHA and anchor['same_slot']=='ECDetFull x2 -> P13-swap3-IRX-real x2'
    assert anchor['parent_manifests']=={'fusion':sha(S0.parent/'manifest.json'),'agree':sha(PRIM.parent/'manifest.json')}
    assert real['prediction_sha256']==S0_SHA and real['plan_sha256']==sha(cp/'frozen-plan.json')
    assert sam['parent_bank_sha256']==S0_SHA and sam['plan_sha256']==sha(cp/'frozen.json') and sam['results_sha256']==PRIM_SHA
    assert (sam['sam_alpha'],sam['agree_strength'],sam['agree_floor'])==(.33,.20,.001)
    assert (anchor['lambda'],anchor['iou_window'],anchor['intensity'])==(.03,[.5,.995],.33)
    assert real['exit_code']==sam['exit_code']==anchor['exit_code']==0 and not anchor['submitted']
    assert real['extra_input']['ema_updates']==35000 and real['extra_input']['ir_mode']=='real'
    assert real['extra_input']['checkpoint_sha256']=='1eb8c4543b8855915ea87bd4a901809acdcffc7fb95d0d6aa43d67ccb6ebb826'
    H,G,L,interpolate=signed_hg(anchor,geometry_plan)
    case=cases(read(RECIPE))['V38'];assert case['method']=='TransferExpanded' and case['c4_nms']==.7
    assert (real['rf_slot14'],real['r34_slot19'],real['c4_wbf_and_native'])==('RFFull','R34','C4Full')
    assert case['additions']==real['context_weights']
    assert sha(ROOT/real['head']['path'])==real['head']['sha256']=='de8913d3781816ebd0369246bd9c7cbafada08d15304b01ab189a5f2dff4fc78'
    rc_head=joblib.load(ROOT/real['head']['path']);assert rc_head.n_features_in_==32
    stems,native,w0,prepared=R45.load_base()
    assert list(w0)==real['base_weights'] and len(stems)==1000
    assert [Path(n).stem for n in read(ID)['official_visible_ids']]==stems
    r45,_=R45.load_r45(ROOT/'runs/ops/r45-test1000-20261207/full-01',stems)
    prior=read(ROOT/plan['historical_directory']/'run/registry.json')
    assert sha(ROOT/plan['historical_directory']/'run/registry.json')==plan['historical_registry_sha256']
    for k in r45:assert _[k]['candidate_sha256']==prior['P13+ECDet2']['r45_candidates'][k]['candidate_sha256']
    full=ROOT/plan['full_directory']
    # Recover exactly the source banks consumed by the original producer.
    for k,v in real['full_inputs'].items():
        assert sha(full/k/'report.json')==v['report_sha256']
        m=read(full/k/'report.json');assert m['candidate_sha256']==v['candidate_sha256'] and m['checkpoint_sha256']==v['checkpoint_sha256']
    rf=witness(full/'RFFull/candidates.json.gz',real['full_inputs']['RFFull']['candidate_sha256'],stems)
    cf=full/'C4Full/candidates.json.gz';assert sha(cf)==real['full_inputs']['C4Full']['candidate_sha256']
    native['C4']=T.E.unpack(P.read(cf))
    extra=ROOT/plan['extra']['IRX-real']['folder'];rep=read(extra/'report.json')
    assert sha(extra/'report.json')==real['extra_input']['report_sha256']
    irx=witness(extra/'candidates.json.gz',real['extra_input']['candidate_sha256'],stems,True)
    x=witness(XBANK,X_SHA,stems,True)
    rfshadow={s:[b for b in rf[s] if b.confidence>=.001] for s in stems}
    w=[*w0,*case['additions'].values(),4.,4.,2.]
    layout=(25,14,18)
    assert sum(w)==46.5 and tuple(w[i] for i in layout)==(2.,4.,4.)
    before=T.E.unpack(P.read(S0))
    orig_primary=check_archive(PRIM,stems); old_hs=check_archive(ANCHOR,stems)
    dims=read(full/'ECDetFull/report.json')['dimensions']
    cfg=G.load_protocol()
    cache=JOB/'geometry-cache'/REAL
    shadow={};shadow_rows=[]; prim_state={};names=Counter();occupancy=Counter();digest=hashlib.sha256()
    actual_drift=np.zeros(2)
    rmax=read(H1/'heads.json')['rank_max']
    with ZipFile(PRIM) as zp,ZipFile(ANCHOR) as zh:
        for it,s in enumerate(stems,1):
            trio=[irx[s],rfshadow[s],x[s]]
            per=[*prepared[s]]
            per[14]=rf[s]
            per += [nms(native[n][s],case['c4_nms'] if n=='C4' else .7) for n in case['additions']]
            per += [r45['R45Final'][s],r45['R45Best'][s],irx[s]]
            assert [b for b in per[18] if b.confidence>=.001]==x[s]
            a=[M.key_bank(q,v) for q,v in zip(trio,(2.,4.,4.))]
            small,ms,_=T.trace(trio,(2.,4.,4.),False)
            off=len(shadow_rows);shadow[s]=small[:100]
            shadow_rows.extend(T.Cluster(s,i,b,False,m) for i,(b,m) in enumerate(zip(shadow[s],ms)))
            sm={}
            for i,m in enumerate(ms[:100]):
                k,sig=M.signature(m,{0:0,1:1,2:2},a)
                if k=='eligible':
                    sig=(small[i].category,sig);sm[sig]=i if sig not in sm else None
            fused,mem,_=T.trace(per,w,False)
            ids={id(b):m for b,m in zip(fused,mem)}
            pool,kind=F.make_pool(fused,nms(native['C4'][s],.9),nms(native['Best'][s],.7),46.5,case['best_weight'])
            u=np.clip(rc_head.predict(F.pool_features(pool,per[16],per[17],kind,case['method'])),.001,1.)
            rescored=[replace(b,confidence=float(np.sqrt(b.confidence*v))) for b,v in zip(pool,u)]
            idx={id(b):i for i,b in enumerate(rescored)}; chosen=submit(nms(rescored,.9),0)
            drift=M.bounds(chosen,before[s]);actual_drift=np.maximum(actual_drift,drift)
            assert actual_drift.max()==0.,('production S0 parity',s,drift)
            raw=[];rc=[];jm=[];rs=[]
            for b in chosen:
                i=idx[id(b)];box=pool[i]
                raw.append(box.confidence);rc.append(float(u[i]));j=-1
                if kind[i]!=0:k='native_supplement'
                else:
                    k,sig=M.signature(ids[id(box)],{o:f for f,o in enumerate(layout)},a)
                    if k=='eligible':
                        key=(box.category,sig)
                        if key not in sm:k='no_exact_shadow_signature'
                        elif sm[key] is None:k='ambiguous_shadow_signature'
                        elif iou(box.xyxy,small[sm[key]].xyxy)<.90:k='low_shadow_iou'
                        else:j=off+sm[key]
                jm.append(j);rs.append(k)
            evpath=G.evidence_path(cache,s)
            ev=G.read_evidence(cache,s,{'base':{s:before[s]}},dims[s])['base']
            agree_path=evpath.with_suffix('.agree.npy')
            for p in (evpath,agree_path):digest.update(bytes.fromhex(sha(p)))
            geom=interpolate(before[s],ev,dims[s],cfg['strategies']['S2'],33)
            q=G.iou_pairs(ev['prompt'],ev['sam']);q[ev['area']==0]=1.
            assert np.array_equal(np.load(agree_path,allow_pickle=False),q)
            q=np.clip(q,0.,1.)
            prime=[replace(b,confidence=b.confidence-.20*max(b.confidence-.001,0.)*(1-float(v))) for b,v in zip(geom,q)]
            order=sorted(range(len(prime)),key=lambda i:-prime[i].confidence)
            assert text([prime[i] for i in order])==zp.read(s+'.txt'),('original SAM Agree replay',s)
            expected_geom=L.apply_rows(before[s],ev,dims[s],{'intensity':.33,'groups':'global'})[0]
            ptr=H.align(expected_geom,orig_primary[s],tol=1e-8)
            assert ptr is not None and list(ptr)==order,('original SAM parent order ambiguous',s)
            # Replay *original* HG1 against the rounded primary ZIP bytes and track its original pointers.
            ev2={k:v[ptr] for k,v in ev.items()}
            M.HG1=H
            seats,flags,parents,n=M.fixed_seats(G,orig_primary[s],ev2,dims[s])
            assert text(seats)==zh.read(s+'.txt'),('original HS replay',s)
            occupancy.update(primaries=len(prime),hedges_built=n,hedges_in_top100=sum(flags),
                             primaries_displaced=len(prime)-len(seats)+sum(flags))
            prim_state[s]=(np.asarray(raw),np.asarray(rc),np.asarray(jm),rs,q,
                            [(int(ptr[i]),f) for i,f in zip(parents,flags)])
            if it%200==0:print('anchor replay parity',it,'CPU',time.process_time(),flush=True)
    assert digest.hexdigest()==sam['cache_sha256']==anchor['cache_digest']
    assert dict(occupancy)==anchor['counts']
    d=setup(SimpleNamespace(ref=shadow,rows=shadow_rows,stems=stems))
    live=Counter()
    for s in stems:
        sr,rc,jm,rs,q,final=prim_state[s]
        for i,j in enumerate(jm):
            if j>=0 and d.rank[j]>rmax[str(d.cls[j])]:jm[i]=-1;rs[i]='outside_B_abs_rank'
        names.update(rs)
        live.update(('HS:' if f else 'primary:')+rs[i] for i,f in final)
    eligible=live['HS:eligible']+live['primary:eligible']
    assert eligible>0,('no effective transport',live)
    joblib.dump(dict(d=d,inputs=(irx,rfshadow,x),state=prim_state,baseline=old_hs),STATE)
    receipt.update(passed=True,state_sha=sha(STATE),inputs=dict(S0=S0_SHA,nonHS=PRIM_SHA,HS=ANCHOR_SHA,
        IRX=real['extra_input']['candidate_sha256'],RF=real['full_inputs']['RFFull']['candidate_sha256'],X=X_SHA,
        RC=real['head']['sha256'],H1=HEAD_SHA,SAM_cache=digest.hexdigest()),
        fixed_seats=occupancy,eligible=eligible,reasons=names,final_seat_reasons=live,parity_max=actual_drift,
        shadow_rows=len(d.rows),exact_anchor_TXT=1000,wall=time.monotonic()-t0)
    save('anchor_admission.json',receipt)
    print('anchor lineage and exact signed TXT verified',receipt,flush=True)

def finish():
    admission=read(OUT/'anchor_admission.json');export=read(OUT/'export.json')
    assert admission['passed'] and export['passed'] and export['images_verified']==1000
    assert admission['source']==export['source']==os.environ['H3P_SOURCE'] and admission['state_sha']==sha(STATE)
    assert export['sidecar_sha']==sha(XEDGE) and export['sha_XFinal']==sha(XBANK)==X_SHA
    assert sha(H1/'heads.joblib')==HEAD_SHA
    pkg=joblib.load(STATE)
    d=pkg['d']
    x,edge=features(d,'Test1000',raw_path=XBANK,edge_path=XEDGE)
    assert edge['joined']==sum((row.a[:,3]==2).any() for row in d.rows)
    x=np.column_stack([x,*[np.vstack([support(d.ref[s],b[s]) for s in d.stems]) for b in pkg['inputs']]]).astype('float32')
    assert x.shape==(len(d.rows),49) and np.isfinite(x).all()
    head=joblib.load(H1/'heads.joblib')['R22-R']
    u=np.clip(head.predict(x),.001,1.);assert np.isfinite(u).all()
    changed=Counter();eligible=Counter();out={}
    for s in d.stems:
        sr,rc,jm,rs,q,ids=pkg['state'][s]
        base=pkg['baseline'][s];assert len(ids)==len(base)
        rows=[]
        for b,(i,flag) in zip(base,ids):
            j=jm[i]
            if j<0:
                rows.append(b);continue
            lab=('HS' if flag else 'primary')
            eligible[lab]+=1
            v=np.sqrt(sr[i]*(rc[i]+u[j])*.5)
            z=v-.20*max(v-.001,0.)*(1-float(q[i]))
            z=float(f'{z:.8f}')
            conf=float(f'{(.03*z if flag else z):.8f}')
            if conf!=b.confidence:changed[lab]+=1
            rows.append(replace(b,confidence=conf))
        rows=sorted(rows,key=lambda b:-b.confidence)
        assert len(rows)==len(base)<=100 and Counter((b.category,b.xywh) for b in rows)==Counter((b.category,b.xywh) for b in base)
        assert top_predictions(rows)==rows
        out[s]=rows
    assert sum(changed.values())>0 and sum(eligible.values())==admission['eligible']
    dest=OUT/'delivery'/NAME
    dest.mkdir(parents=True,exist_ok=False)
    z=dest/'results.zip';write_archive(out,z)
    audit=results_audit(z,d.stems)
    with ZipFile(z) as f:
        assert f.testzip() is None and len(f.namelist())==1000 and all(f.read(s+'.txt')==text(v) for s,v in out.items())
    assert sha(ANCHOR)==ANCHOR_SHA
    result=dict(source=os.environ['H3P_SOURCE'],anchor_sha=ANCHOR_SHA,admission_sha=sha(OUT/'anchor_admission.json'),
        export_sha=sha(OUT/'export.json'),path=str(z),sha256=sha(z),audit=audit,eligible=eligible,
        changed=changed,edge=edge,images=1000,geometry_or_seat_change=False,SAM_forward=0,
        labels_read=False,submitted=False,pressure=gate(),competition_only=True)
    save('complete.json',result)
    (dest/'receipt.json').write_text((OUT/'complete.json').read_text())
    print('production package',result,flush=True)

if __name__=='__main__':
    {'anchor':stage_anchor,'finish':finish}[sys.argv[1]]()
