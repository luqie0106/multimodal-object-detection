"""Frozen V12/V13 production: one shared four-crop export, two CPU parent replacements.

check reads sealed candidates/metadata only. Test image access and packaging require
the separately authorized production entry. Existing detectors are never re-run.
"""
import argparse
import ast
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

from e05_competition_eval import Box, valid_box
from r24_data import read,save,sha,unpack,write_predictions
from r29_astra_core import nms,windows,select_views
from r9_cpu.d2_rt_duplicates_lib import nms as old_nms
from postproc_eval import fuse,submit
from make_results_zip import write_archive,check_archive
from r4b_submission import verify_package

ROOT=Path(__file__).resolve().parent
ASSET_FILE=ROOT/'mmd_r29_production_assets.json'
PREP=ROOT/'runs/research/mmd-r29-astra/production-preparation'
NEW=['r29_astra_production.py','r29_astra_production_windows.ps1','r29_astra_core.py','r29_astra_infer.py',
     'r29_astra_protocol.json','mmd_r29_v12.json','mmd_r29_v13.json','mmd_r29_production_assets.json',
     'r24_data.py','r9_cpu/util.py','r9_cpu/d2_rt_duplicates_lib.py','r18_windows_gpu.ps1']


def require(value,message):
    if not value:raise ValueError(message)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def recipes():
    result={v:read(ROOT/f'mmd_r29_{v.lower()}.json') for v in ('V12','V13')}
    a,b=result.values();aa=dict(a);bb=dict(b)
    for k in ('version','research_case','local_mode','h600_proxy_percent'):aa.pop(k);bb.pop(k)
    require(aa==bb,'Versions must share all processing except frozen view selection')
    for version,mode,case in [('V12','A','Replace-A'),('V13','B','Replace-B')]:
        r=result[version]
        require(r['schema']=='mmd-r29-experimental-production-v1' and (r['version'],r['local_mode'],r['research_case'])==(version,mode,case),'Wrong version')
        require(r['parent_weight']==4 and r['total_weight']==15.5 and r['nms_iou']==.7 and r['wbf_iou']==.75,'Frozen weights/thresholds changed')
        require(r['conf_type']=='avg' and not r['allows_overflow'] and r['top']==100 and r['confidence']==.001,'Final output contract changed')
        require(r['experimental_submission_authorized'] and not r['scientific_admission_passed'] and r['manual_submission_only'],'Experimental decision changed')
        require(sha(ROOT/r['local_protocol'])==r['local_protocol_sha256']=='8af7bb2f37e625681ed01fc88ba375d30e5fc6f095b7fd1a49a4d60647ab0df7','R29 protocol changed')
    require(sha(ROOT/'r29_astra_core.py')=='01021fd265422dcc1aca2bf9662ff23842ce5b24a24e49be8daa1d1a5c441b45','Frozen R29 geometry/selector changed')
    require(sha(ROOT/'r29_astra_infer.py')=='4ee6d2dffa6d69a94b9be734e2273d6906a339161c405f5923563c9e085d8eff','Frozen R29 inference adapter changed')
    return result


def asset_paths():
    a=read(ASSET_FILE)
    return [(m,ROOT/(m['path'] if 'path' in m else a['source_roots'][m['root']]+'/'+m['id']+'.json.gz')) for m in a['members']]


def sealed_identity():
    a=read(ASSET_FILE);p=ROOT/a['test_identity']
    require(sha(p)==a['test_identity_sha256'],'Sealed official ID metadata changed')
    identity=read(p);ids=identity['official_visible_ids'];stems=[Path(n).stem for n in ids]
    require(len(stems)==len(set(stems))==1000 and identity['image_list_sha256']==a['image_list_sha256'],'Image identity changed')
    return identity,ids,stems


def historical():
    """Metadata/asset provenance only: does not enumerate or open Test1000 images."""
    a=read(ASSET_FILE);root=ROOT/a['v10_root'];m=read(root/'submission_manifest.json')
    require(sha(root/'submission_manifest.json')==a['v10_manifest_sha256'],'V10 manifest changed')
    require(sha(root/'results.zip')==a['v10_results_sha256']==m['archive_sha256'],'V10 results changed')
    require(sha(root/'project_version.zip')==a['v10_project_sha256'],'V10 code ZIP changed')
    require(read(root/'final_validation.json')['exit_code']==0,'V10 delivery incomplete')
    require(read(root/'frozen_config.json')==read(ROOT/'mmd_r20_v10.json')==m['recipe'],'V10 recipe changed')
    require(sha(root/'deimv2-candidates/report.json')==a['best_report_sha256']==m['deimv2_report_sha256'],'Best87 report changed')
    ref=read(root/'deimv2-candidates/report.json')
    require(ref['checkpoint']==m['recipe']['deimv2'] and ref['inference']==m['recipe']['inference'],'Production Best87 identity differs')
    require(ref['candidate_sha256']==a['members'][-1]['sha256']==m['deimv2_candidate_sha256'],'Best87 raw cache identity differs')
    identity,ids,stems=sealed_identity()
    require(read(root/'test_ids.json')==ids and ref['image_stems']==stems,'V10 official IDs differ')
    old=read(ROOT/m['recipe']['source_v09_job']/'V09/submission_manifest.json')
    require(sha(ROOT/m['recipe']['source_v09_job']/'V09/submission_manifest.json')==m['base']['v09_manifest_sha256'],'V09 source manifest changed')
    for i,r in enumerate(old['members']):
        member=a['members'][i]
        require(member['id']==r.get('cache_id',r['channel']) and member['weight']==r['weight'],'Original member order/weight differs')
    for i,key in [(12,'rt_candidate'),(13,'deim_candidate'),(14,'rf_candidate')]:
        require(a['members'][i]['sha256']==old[key]['candidate_sha256'],'Existing heterogeneous candidate differs')
    return a,identity,ids,stems


def load_bank(path,stems):
    raw=read(path);require(set(raw)==set(stems),'Raw candidate ID coverage differs: '+str(path))
    bank=unpack(raw)
    # Historical YOLO raw caches contain zero-height border rows. Preserve them exactly:
    # the original WBF prefilter removes zero-area boxes. Do not silently edit old banks.
    require(all(0<=b.category<12 and 0<=b.confidence<=1 and all(0<=x<=1 for x in b.xywh)
        and all(__import__('math').isfinite(x) for x in (*b.xywh,b.confidence)) for rr in bank.values() for b in rr),'Invalid raw candidate')
    return {s:bank[s] for s in stems}


def banks(stems):
    result=[]
    for member,path in asset_paths():
        require(sha(path)==member['sha256'],'Existing raw candidate changed: '+str(path))
        result.append(load_bank(path,stems))
    return result


@lru_cache(maxsize=1)
def code_files():
    """Reuse the actual V10 code ZIP; add the small adapter and exact dependency closure."""
    a=read(ASSET_FILE);path=ROOT/a['v10_root']/'project_version.zip'
    require(sha(path)==a['v10_project_sha256'],'Historical code ZIP changed')
    prefix,_=verify_package(path)
    provenance={'SHA256.json','README.md','submission_manifest.json','test_ids.json','independent_audit.json','frozen_config.json','final_validation.json'}
    with ZipFile(path) as z:
        files={n[len(prefix)+1:]:z.read(n) for n in z.namelist() if n[len(prefix)+1:] not in provenance}
    pending=list(NEW);visited=set()
    while pending:
        n=pending.pop()
        if n in visited:continue
        visited.add(n);files[n]=(ROOT/n).read_bytes()
        if not n.endswith('.py'):continue
        for node in ast.walk(ast.parse(files[n])):
            mods=[v.name for v in node.names] if isinstance(node,ast.Import) else ([node.module] if isinstance(node,ast.ImportFrom) and node.level==0 else [])
            for mod in filter(None,mods):
                dep=mod.replace('.','/')+'.py'
                if (ROOT/dep).is_file():pending.append(dep)
    # Exact scientific config files are runtime dependencies loaded as data, not Python imports.
    for n in ['mmd_r20_v10.json','mmd_r15_deimv2.json','mmd_r15_deimv2_revision.json']:
        files[n]=(ROOT/n).read_bytes()
    from r7_f2_code_package import check_local_dependencies
    check_local_dependencies(files)
    return files


def code_identity():return {n:hashlib.sha256(b).hexdigest() for n,b in sorted(code_files().items())}


def identity():
    return dict(schema='mmd-r29-v12-v13-shared-v1',recipes=recipes(),assets_sha256=sha(ASSET_FILE),
                source=code_identity(),test_identity_sha256=read(ASSET_FILE)['test_identity_sha256'])


def check():
    a,_,_,stems=historical();recipes();counts={};degenerate={}
    for m,p in asset_paths():
        require(sha(p)==m['sha256'],'Candidate hash changed: '+m['id'])
        bank=load_bank(p,stems);counts[m['id']]=sum(map(len,bank.values()))
        degenerate[m['id']]=sum(not valid_box(b) for rr in bank.values() for b in rr)
        if 'root' in m:
            side=read(p.with_suffix('').with_suffix('.json'))
            require(side['candidate_sha256']==m['sha256'] and side['channel']==m['id'] and side['status']=='complete' and side['image_list_sha256']==a['image_list_sha256'],'YOLO sidecar identity differs')
    smoke=read(ROOT/'runs/research/mmd-r29-astra/smoke/index.json')
    require(smoke['passed'] and smoke['images']==8,'Existing real CUDA Smoke required')
    for p,h in smoke['source'].items():require(sha(ROOT/p)==h,'Executed parent/adapter source changed: '+p)
    record=dict(passed=True,identity=identity(),counts=counts,historical_degenerate_rows_preserved=degenerate,images=1000,existing_members=16,
                no_test_image_access=True,no_detector_forward=True,gpu_started=False)
    save(PREP/'ready.json',record)
    print('V12/V13 sealed candidate and source check passed; no image access or GPU',flush=True)


def enhanced_parent(full,views,selected,mode):
    ids=range(4) if mode=='A' else selected
    local=nms(sum((unpack({'s':views[str(i)]['accepted']})['s'] for i in ids),[]),.7)
    return nms(full+local,.7)


def fused_other(others,enhanced):
    specs=read(ASSET_FILE)['members'];per=others[:12]+[old_nms(v,.7) for v in others[12:15]]+[enhanced]
    weights=[v['weight']*3.5/11 for v in specs[:12]]+[2,2,4,4]
    return submit(fuse(per,.75,weights),0)


def bind_job(job):
    ready=read(PREP/'ready.json');current=identity()
    require(ready['passed'] and ready['identity']==current,'CPU preparation/source identity changed')
    ip=job/'identity.json';job.mkdir(parents=True,exist_ok=True)
    if ip.exists():require(read(ip)==current,'Partial production identity changed')
    else:save(ip,current)
    return sha(ip)


def view_payload(record):
    v=dict(record);v.pop('payload_sha256',None);return fingerprint(v)


def read_view(path,binding,stem,view,win):
    r=read(path)
    require(r['binding']==binding and r['stem']==stem and r['view']==view and r['window']==win,'Partial view identity differs')
    require(r['payload_sha256']==view_payload(r) and len(r['raw'])==300,'Partial view content differs')
    require(sum(r['counts'].values())==300,'Raw/rejected/accepted view count differs')
    return r


def collect(job):
    binding=bind_job(job);a,identity_record,ids,stems=historical()
    parent=load_bank(ROOT/a['members'][-1]['path'],stems)
    require(sha(ROOT/a['members'][-1]['path'])==a['members'][-1]['sha256'],'Full parent changed')
    folder=job/'shared';folder.mkdir(exist_ok=True)
    if (folder/'index.json').exists():
        validate_shared(job);print('Complete shared export verified; no CUDA',flush=True);return
    import r29_astra_infer as I
    from PIL import Image
    # Exact frozen B policy is evaluated before looking at any local output.
    plan={}
    for s,name in zip(stems,ids):
        p=ROOT/a['data_root']/name;require(sha(p)==identity_record['files'][name]['sha256'],'RGB payload changed: '+s)
        with Image.open(p) as im:
            im=im.convert('RGB');plan[s]=dict(size=list(im.size),path=name,input_sha256=sha(p),windows=windows(im.size,I.CFG),**select_views(im,parent[s],I.CFG))
    if (folder/'plan.json').exists():require(read(folder/'plan.json')==plan,'Frozen window plan changed')
    else:save(folder/'plan.json',plan)
    plan_hash=sha(folder/'plan.json');budget_path=job/'gpu_budget.json'
    budget=read(budget_path) if budget_path.exists() else dict(limit_seconds=a['gpu_seconds_limit'],attempts=[])
    require(all(v['finished'] for v in budget['attempts']),'Unfinished GPU attempt: audit consumed budget before recovery')
    used=sum(v['seconds'] for v in budget['attempts']);require(used<a['gpu_seconds_limit'],'Production GPU budget exhausted')
    attempt=dict(start_ns=time.time_ns(),finished=False,seconds=0,completed_views=0);budget['attempts'].append(attempt);save(budget_path,budget)
    started=time.monotonic();shards={};timing=[];torch=None
    try:
        torch,conf,model,transform,_=I.load();require(torch.cuda.is_available(),'CUDA unavailable');model=model.cuda();torch.cuda.reset_peak_memory_stats()
        for s in stems:
            r=plan[s];p=ROOT/a['data_root']/r['path'];require(sha(p)==r['input_sha256'],'Input changed after planning')
            with Image.open(p) as im:
                im=im.convert('RGB')
                for k,win in enumerate(r['windows']):
                    dest=folder/'views'/s/f'{k}.json.gz'
                    if dest.exists():
                        view=read_view(dest,binding,s,k,win);require(view['plan_sha256']==plan_hash,'View plan changed')
                    else:
                        if (job/'stop.requested').exists():raise SystemExit(75)
                        require(time.monotonic()-started+used<a['gpu_seconds_limit'],'Production GPU budget exhausted')
                        x=I.tensor(transform,im.crop(win),torch).cuda();sz=torch.tensor([[win[2]-win[0],win[3]-win[1]]],device='cuda')
                        torch.cuda.synchronize();t=time.monotonic()
                        with torch.inference_mode():
                            raw=model(x);require(raw['pred_logits'].shape==(1,300,12) and raw['pred_boxes'].shape==(1,300,4),'Native output shape changed')
                            post=conf.postprocessor(raw,sz)[0]
                        torch.cuda.synchronize();seconds=time.monotonic()-t
                        view=dict(binding=binding,stem=s,view=k,window=win,plan_sha256=plan_hash,seconds=seconds,**I.encode(post,win,r['size'],True))
                        view['payload_sha256']=view_payload(view);save(dest,view);attempt['completed_views']+=1
                        require(torch.cuda.max_memory_reserved()<=a['reserved_gib_limit']*2**30,'Reserved memory limit exceeded')
                    shards[f'{s}/{k}']=sha(dest);timing.append(dict(stem=s,view=k,seconds=view['seconds']))
            if len(shards)%400==0:print('Shared crop views',len(shards),'/4000',flush=True)
        save(folder/'index.json',dict(binding=binding,plan_sha256=plan_hash,images=1000,views=4000,shards=shards,timing=timing,
            allocated_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved(),seconds=time.monotonic()-started))
    finally:
        attempt.update(finished=True,seconds=time.monotonic()-started);save(budget_path,budget)


def validate_shared(job):
    binding=bind_job(job);index=read(job/'shared/index.json');plan=read(job/'shared/plan.json')
    require(index['binding']==binding and index['images']==1000 and index['views']==4000,'Shared coverage/binding changed')
    require(index['plan_sha256']==sha(job/'shared/plan.json'),'Window plan changed')
    _,_,_,stems=historical();require(set(plan)==set(stems),'Shared input coverage differs')
    require(set(index['shards'])=={f'{s}/{k}' for s in stems for k in range(4)},'Shared view coverage differs')
    for key,h in index['shards'].items():require(sha(job/'shared/views'/f'{key}.json.gz')==h,'Shared candidate changed: '+key)
    return index,plan


def views_for(job,stem,plan,binding):
    return {str(k):read_view(job/'shared/views'/stem/f'{k}.json.gz',binding,stem,k,win) for k,win in enumerate(plan[stem]['windows'])}


def project_files(job,version):
    files=dict(code_files());dst=job/version
    for n in ['submission_manifest.json','test_ids.json','independent_audit.json','frozen_config.json']:files[n]=(dst/n).read_bytes()
    files['shared_identity.json']=(job/'identity.json').read_bytes()
    files['README.md']=(f'# {version}: authorized experimental submission\n'
        'One shared four-crop Best87 export produces V12/Replace-A and V13/Replace-B. B uses full-image candidates and RGB only.\n'
        'Run r29_astra_production_windows.ps1. Use the pinned environments, external hash-bound V10 raw caches/data/checkpoint.\n'
        'r29_astra_production.py check is metadata-only. collect/finish require explicit production authorization.\n'
        'Scientific admission failed; this is a separate user-approved experimental submission. No automated platform upload.\n').encode()
    files['SHA256.json']=json.dumps({n:dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for n,v in files.items()},indent=2).encode()
    return files


def write_project(path,version,files):
    tmp=path.with_suffix('.partial')
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        for n,b in files.items():z.writestr(version+'/'+n,b)
    verify_package(tmp);tmp.replace(path)


def finish(job):
    index,plan=validate_shared(job);a,_,ids,stems=historical();bank=banks(stems);rs=recipes();outputs={v:{} for v in rs};binding=sha(job/'identity.json')
    # CPU fusion only, same source order; enhanced parent never passed through submit/top100 first.
    for s in stems:
        if (job/'stop.requested').exists():raise SystemExit(75)
        views=views_for(job,s,plan,binding)
        for version,r in rs.items():
            ep=enhanced_parent(bank[-1][s],views,plan[s]['selected'],r['local_mode'])
            outputs[version][s]=fused_other([b[s] for b in bank[:-1]],ep)
    for version,r in rs.items():
        dst=job/version;dst.mkdir(exist_ok=True);write_predictions(dst/'fused_predictions.json.gz',outputs[version])
        if not (dst/'results.zip').exists():
            partial=dst/'results.partial.zip'
            write_archive(outputs[version],partial);check_archive(partial,stems)
            partial.replace(dst/'results.zip')
        parsed=check_archive(dst/'results.zip',stems);save(dst/'test_ids.json',ids);save(dst/'frozen_config.json',r)
        # Independent assembly from frozen config and views, not fused_other()/enhanced_parent().
        with ZipFile(dst/'results.zip') as z:
            for s in stems:
                views=views_for(job,s,plan,binding);chosen=list(range(4)) if version=='V12' else plan[s]['selected']
                loc=nms([b for k in chosen for b in unpack({'s':views[str(k)]['accepted']})['s']],r['nms_iou'])
                enhanced=nms(bank[-1][s]+loc,r['nms_iou'])
                per=[b[s] for b in bank[:12]]+[old_nms(b[s],r['nms_iou']) for b in bank[12:15]]+[enhanced]
                weights=[m['weight']*3.5/11 for m in a['members'][:12]]+[2,2,4,r['parent_weight']]
                rows=submit(fuse(per,r['wbf_iou'],weights),0)
                text=''.join(f'{b.category} '+' '.join(f'{x:.8f}' for x in (*b.xywh,b.confidence))+'\n' for b in rows).encode()
                require(z.read(s+'.txt')==text,'Independent production row replay failed: '+s)
        manifest=dict(schema='mmd-r29-experimental-submission-v1',version=version,recipe=r,recipe_sha256=sha(ROOT/f'mmd_r29_{version.lower()}.json'),
            shared_identity_sha256=binding,shared_index_sha256=sha(job/'shared/index.json'),source_assets_sha256=sha(ASSET_FILE),
            v10_manifest_sha256=a['v10_manifest_sha256'],code_sha256=code_identity(),images=1000,boxes=sum(map(len,parsed.values())),
            archive_sha256=sha(dst/'results.zip'),fused_sha256=sha(dst/'fused_predictions.json.gz'),test_ids_sha256=sha(dst/'test_ids.json'),
            scientific_admission=False,experimental_user_authorization=True,manual_submission_only=True)
        save(dst/'submission_manifest.json',manifest)
        save(dst/'independent_audit.json',dict(passed=True,images=1000,all_rows_match=True,archive_sha256=manifest['archive_sha256'],exit_code=0))
        files=project_files(job,version)
        if not (dst/'project_version.zip').exists():write_project(dst/'project_version.zip',version,files)
        prefix,_=verify_package(dst/'project_version.zip');require(prefix==version,'Code ZIP prefix changed')
        with ZipFile(dst/'project_version.zip') as z:
            require(all(z.read(version+'/'+n)==b for n,b in files.items()),'Code ZIP differs from frozen runtime/provenance')
        save(dst/'final_validation.json',dict(passed=True,version=version,images=1000,boxes=manifest['boxes'],results_sha256=sha(dst/'results.zip'),
            project_sha256=sha(dst/'project_version.zip'),exit_code=0,experimental=True,scientific_admission=False))
    print('V12/V13 CPU fusion, archive replay and code packages completed',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['check','collect','finish']);p.add_argument('--job',type=Path);p.add_argument('--authorize-production',action='store_true');args=p.parse_args()
    os.chdir(ROOT)
    if args.phase!='check' and not args.authorize_production:p.error('Separate user GPU production authorization required before Test1000 access or submission generation')
    os.environ['CUDA_VISIBLE_DEVICES']='0' if args.phase=='collect' else '-1'
    if args.phase=='check':check()
    else:
        if args.job is None:p.error('--job required')
        globals()[args.phase](args.job.resolve())


if __name__=='__main__':main()
