"""Single authorized RealHS production intervention. No detector, SAM inference, labels or scoring."""
import hashlib, json, os, platform, resource, sys, time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

root=Path.cwd(); out=Path(sys.argv[1]).resolve()
pool='P13-swap3-IRX-real'; ident=pool+'-SAM33-Agree20'
base=root/'runs/production/irx-fixed-20261214b'
g1=root/'runs/research/sam-geometry-20261212/src/research/sam_geometry_20261212'
strength=root/'runs/research/sam-geometry-20261212/strength-47bb080/research/sam_geometry_20261212'
hedge=root/'runs/production/kiro-hg1-20261213a/research/kiro/hedge'
sys.path[:0]=[str(hedge),str(g1),str(strength),str(root)]
import hedge as H
C,V,R,B=H.setup(g1)
from production_strength import interpolate
import r15_score as P
import r38_r39_evaluate as E
from r32_cross_package import results_audit
from make_results_zip import check_archive, write_archive

approval='Sentinel_c588d9eb5ae08191b4eba0b9078754cc'
base_s0='b78ef0b7314f23e3a7fb27761abab3daec6c8271c558c58212a6002faa308b74'
base_prim='21de318e8110e54bc97b775b12bf2357827a253fd5ca2f43e33496eccbc4fb8b'
base_zip='4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a'
base_txt='808b2f5d542737e77a8010f6c68e6c4df7ae2872b3def74d026308814b77d256'
base_cache='a82f46e53cfb321fb2b2acbe3e79b8b5f3ea85f2896b9ff4a70a1e57e9bf8413'
orig=base/'delivery'/f'{ident}-HS'/'results.zip'; prim0=base/'delivery'/ident/'results.zip'
s0=base/'fusion'/pool/'fused_predictions.json.gz'; cache=base/'geometry-cache'/pool
pr_manifest=P.read(prim0.parent/'manifest.json'); s0_manifest=P.read(s0.parent/'manifest.json')
source=base/'source'; frozen=P.read(source/'frozen.json'); contracts=frozen['contracts']; stock=P.read(base/(pool+'-HS.json'))
ids=root/'runs/data/mmd-test1000-identity/identity.json'
dim_path=root/'runs/production/full-inference-20261213a/ECDetFull/report.json'
started=time.monotonic(); cpu0=time.process_time(); ref_verified=False

def insist(condition,field):
    if not condition: raise RuntimeError(field)

def emitted_identity():
    for x,label,sha in [(s0,'S0',base_s0),(orig,'RealHS .33',base_zip),(prim0,'SAM33 Agree20',base_prim),
                        (ids,'stems',contracts['identity_sha']),(dim_path,'dimensions',contracts['dimensions_sha']),
                        (C.PROTOCOL,'SAM-G1 protocol',contracts['protocol_sha']),(C.__file__,'SAM-G1 common',contracts['common_sha']),
                        (source/'sam_agree.py','original emit source',pr_manifest['source_sha256']),
                        (H.__file__,'original HS source',stock['identity']['hedge_sha256']),
                        (H.PROTOCOL,'original HS protocol',stock['identity']['protocol_sha256']),
                        (R.__file__,'original HG1 geometry reference source',stock['identity']['rule_sha256'])]:
        insist(C.sha(x)==sha,label+' SHA differs')
    insist((os.environ.get('CUDA_VISIBLE_DEVICES'),len(os.sched_getaffinity(0)))==('',1),'GPU exposure or CPU affinity')
    insist((frozen['alpha'],frozen['agree'],frozen['floor'])==(.33,.2,.001),'frozen parent controls')
    insist(pr_manifest['plan_sha256']==C.sha(source/'frozen.json') and s0_manifest['plan_sha256']==C.sha(source/'frozen-plan.json'),'frozen plan provenance')
    insist(stock['parent_manifests']=={'fusion':C.sha(s0.parent/'manifest.json'),'agree':C.sha(prim0.parent/'manifest.json')},'RealHS parent provenance')
    insist(stock['results_zip_sha256']==base_zip and s0_manifest['prediction_sha256']==pr_manifest['parent_bank_sha256']==base_s0 and pr_manifest['results_sha256']==base_prim and pr_manifest['cache_sha256']==base_cache,'sealed asset linkage')
    insist(stock['intensity']==.33 and stock['lambda']==.03 and stock['iou_window']==[.50,.995] and pr_manifest['id']==ident and pr_manifest['parent']==pool and s0_manifest['extra_input']['ir_mode']=='real' and s0_manifest['extra_input']['ema_updates']==35000,'true-anchor policy')
    insist(all(m['exit_code']==0 for m in [stock,pr_manifest,s0_manifest]),'non-terminal parent artifact')
    insist(P.read(base/'geometry-cache'/'receipt.json')['model_commit']=='2b90b9f5ceec907a1c18123530e92e794ad901a4','SAM2.1 mask model identity')

def exact_txt(new, old, keys, what):
    with ZipFile(old) as za, ZipFile(new) as zb:
        names={k+'.txt' for k in keys}
        insist(set(za.namelist())==set(zb.namelist())==names and len(zb.namelist())==1000,what+' archive stem set')
        for k in sorted(names):
            old_lines=za.read(k).splitlines(keepends=True)
            new_lines=zb.read(k).splitlines(keepends=True)
            if old_lines!=new_lines:
                idx=next((i for i,(x,y) in enumerate(zip(old_lines,new_lines),1) if x!=y),min(len(old_lines),len(new_lines))+1)
                fields=[]
                if idx<=min(len(old_lines),len(new_lines)):
                    fields=[i+1 for i,(a,b) in enumerate(zip(old_lines[idx-1].split(),new_lines[idx-1].split())) if a!=b]
                raise RuntimeError(f'{what} mismatch: stem={k[:-4]} first_txt_row={idx} token_positions={fields} row_counts={len(old_lines)}/{len(new_lines)}; archive untouched')
    return len(keys)

def verify_disk():
    n=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    insist(n<.10*2**30,'output disk ceiling')
    return n

def apply_primary(alpha,b,dims,dst,check_digest):
    primary={}; tweaks=0; digest=hashlib.sha256(); S2=C.load_protocol()['strategies']['S2']
    for stem,boxes in b.items(): # exact original prompt and bank order, never pre-sort
        f=C.evidence_path(cache,stem)
        ev=C.read_evidence(cache,stem,{'base':b},dims[stem])['base']
        q=C.iou_pairs(ev['prompt'],ev['sam']); q[ev['area']==0]=1.
        aq=f.with_suffix('.agree.npy')
        insist(np.isfinite(q).all() and np.array_equal(np.load(aq,allow_pickle=False),q),f'{stem}: exact original Agree20 cache not identical')
        if check_digest:
            for x in (f,aq): digest.update(bytes.fromhex(C.sha(x)))
        g=(interpolate(boxes,ev,dims[stem],S2,33) if alpha==33 else
           R.apply_rows(boxes,ev,dims[stem],{'intensity':.27,'groups':'global','s2':S2})[0])
        result=[]
        for original, new, v in zip(boxes,g,q,strict=True):
            insist((original.category,original.confidence)==(new.category,new.confidence),f'{stem}: geometry changed source category or confidence')
            s=new.confidence; fixed=s-.20*max(s-.001,0)*(1-float(np.clip(v,0,1)))
            result.append(C.Box(new.category,new.xywh,fixed))
            tweaks+=int(original.xywh!=new.xywh)
        primary[stem]=sorted(result,key=lambda x:-x.confidence)
        insist(Counter(x.category for x in primary[stem])==Counter(x.category for x in boxes),f'{stem}: prompt classes')
    if check_digest: insist(digest.hexdigest()==base_cache,'1000-image prompt and Agree20 cache digest differs')
    write_archive(primary,dst)
    verify_disk()
    return tweaks

def hs(alpha,archive,dest):
    H.cmd_produce(SimpleNamespace(arm='HS',s0=s0,member=None,member_selector='',package=archive,source_name='base',
                                  intensity=alpha,evidence=cache,samg1=g1,out=dest))
    verify_disk(); return P.read(dest/'receipt.json')

def changed(new,old,keys):
    changes=0; same=0
    from collections import Counter
    with ZipFile(old) as a, ZipFile(new) as z:
        for s in keys:
            l=a.read(s+'.txt').splitlines(); r=z.read(s+'.txt').splitlines()
            changes+=int(l!=r); same+=sum((Counter(l)&Counter(r)).values())
    return changes,same

def run():
    global ref_verified
    mode=sys.argv[2]
    emitted_identity()
    b=E.unpack(P.read(s0)); dims=P.read(dim_path)['dimensions']; stem_set={Path(x).stem for x in P.read(ids)['official_visible_ids']}
    insist(len(b)==len(dims)==len(stem_set)==1000 and set(b)==set(dims)==stem_set and sum(map(len,b.values()))==99980,'exact original 1000-stem / 99980-row identity')
    if mode=='REF_EMIT':
        apply_primary(33,b,dims,out/'ref-primary.zip',True)
        npr=exact_txt(out/'ref-primary.zip',prim0,stem_set,'SAM33+Agree20 reference')
        (out/'ref-emit.json').write_text(json.dumps(dict(exact=npr,python=platform.python_version(),numpy=np.__version__,cpu_s=time.process_time()-cpu0)))
        return
    if mode=='REF_HS':
        npr=exact_txt(out/'ref-primary.zip',prim0,stem_set,'SAM33+Agree20 reference')
        insist(P.read(out/'ref-emit.json')['exact']==npr==1000,'absent complete primary gate')
        rm=hs(.33,out/'ref-primary.zip',out/'ref-complete')
        n=exact_txt(out/'ref-complete'/'results.zip',orig,stem_set,'RealHS complete reference')
        ra=results_audit(out/'ref-complete'/'results.zip',stem_set)
        insist(ra['txt_sha256']==base_txt and ra['boxes']==100000 and rm['counts']==stock['counts'] and rm['images']==1000,'RealHS reference counts / canonical TXT hash -- stop before .27')
        gate=dict(exact_primary=npr,exact_realhs=n,base_txt_sha256=base_txt,ref_sha256=C.sha(out/'ref-complete'/'results.zip'),ref_counts=rm['counts'],python=platform.python_version(),numpy=np.__version__,cpu_s=time.process_time()-cpu0)
        (out/'exact-gate.json').write_text(json.dumps(gate,indent=2)+'\n')
        print(f'SAM33 exact: {npr} primary and {n} RealHS TXT, {ra["boxes"]} boxes, HS {rm["counts"]["hedges_in_top100"]}; .27 now admitted',flush=True)
        return
    gate=P.read(out/'exact-gate.json')
    insist(gate['exact_primary']==gate['exact_realhs']==1000 and gate['base_txt_sha256']==base_txt and gate['ref_counts']==stock['counts'] and gate['ref_sha256']==C.sha(out/'ref-complete'/'results.zip'),'absent exact .33 formal gate')
    ref_verified=True
    if mode=='TREAT_EMIT':
        tweaks=apply_primary(27,b,dims,out/'p27-primary.zip',False)
        (out/'p27-emit.json').write_text(json.dumps(dict(tweaks=tweaks,sha=C.sha(out/'p27-primary.zip'),python=platform.python_version(),numpy=np.__version__,cpu_s=time.process_time()-cpu0)))
        return
    insist(mode=='TREAT_HS','unsupported stage')
    emit=P.read(out/'p27-emit.json'); insist(emit['sha']==C.sha(out/'p27-primary.zip'),'altered .27 primary artifact')
    hm=hs(.27,out/'p27-primary.zip',out/'p27-complete')
    zip_candidate=out/'p27-complete'/'results.zip'; qa=results_audit(zip_candidate,stem_set)
    with ZipFile(zip_candidate) as z:
        insist(z.testzip() is None and len(z.namelist())==1000 and set(z.namelist())=={k+'.txt' for k in stem_set},'archive CRC / exact official stem names')
    parsed=check_archive(zip_candidate,stem_set)
    insist(max(map(len,parsed.values()))<=100 and set(parsed)==stem_set and qa['images']==1000 and all(b.category in range(12) for bb in parsed.values() for b in bb),'production schema/limit/classes')
    insist(qa['boxes']==hm['archive_boxes'] and hm['intensity']==.27 and hm['lambda']==.03 and hm['iou_window']==[.5,.995],'treatment recipe drift')
    ch,same=changed(zip_candidate,orig,stem_set)
    insist(ch>0,'identity output: no novel package')
    deliver=out/'results.zip'; os.rename(zip_candidate,deliver)
    receipt=dict(status='VERIFIED_PACKAGE',approval=approval,read_test_labels=False,score_run=False,submitted=False,gpu_seconds=0,sam_recomputed=0,
        parent_zip_sha256=base_zip,s0_sha256=base_s0,base_txt_sha256=base_txt,cache_sha256=base_cache,mask_prompts_reused=99980,
        reference_primaries_txt_exact=gate['exact_primary'],reference_realhs_txt_exact=gate['exact_realhs'],reference_counts=gate['ref_counts'],
        treatment_counts=hm['counts'],treatment_qa=qa,alpha=.27,baseline_alpha=.33,primary_coords_changed_against_S0=emit['tweaks'],
        final_images_changed=ch,final_identical_txt_rows=same,zip_sha256=C.sha(deliver),package_bytes=deliver.stat().st_size,
        code_sha256=C.sha(__file__),interpolate_sha256=C.sha(interpolate.__code__.co_filename),python=platform.python_version(),numpy=np.__version__,
        cpu_final_stage_s=time.process_time()-cpu0,wall_final_stage_s=time.monotonic()-started,rss_final_stage_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        disk_bytes_before_final_receipt=verify_disk())
    (out/'final.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)

try:
    run()
except Exception as exc:
    (out/'stop.json').write_text(json.dumps(dict(status='ENGINEERING_STOP',stage=sys.argv[2],reference_accepted=ref_verified,error=str(exc),
      cpu_s=time.process_time()-cpu0,wall_s=time.monotonic()-started,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))+'\n')
    raise
