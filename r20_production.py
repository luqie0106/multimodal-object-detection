"""V10/V11 frozen production: reuse V09 raw banks; only collect calls CUDA."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

import r14_v09_submission as v09
from r14_test_identity import load as test_identity, verify_payloads, historical_v09_code
from r4b_collect_candidates import digest, save_candidates, inputs
from e05_competition_eval import Box, CLASSES, valid_box
from postproc_eval import fuse, submit
from r9_cpu.d2_rt_duplicates_lib import nms
from make_results_zip import write_archive, check_archive
from r4b_submission import verify_package

ROOT=Path(__file__).resolve().parent
NEW=('r20_production.py','run_mmd_r20_production_windows.ps1','mmd_r20_v10.json','mmd_r20_v11.json',
     'r14_test_identity.py','r15_deimv2.py','r11_deim.py','r11_deim_runtime.py','r12_deim_transforms.py',
     'mmd_r15_deimv2.json','mmd_r15_deimv2_revision.json','r18_windows_gpu.ps1')

def read(p):return json.loads(Path(p).read_bytes())
def dump(p,v):v09.dump(p,v)
def require(x,msg):
    if not x:raise ValueError(msg)

def recipe(version):
    r=read(ROOT/f'mmd_r20_{version.lower()}.json')
    tag,epoch,checkpoint,ema=('best',87,'9c07f225367b47120a10c93e588d62f496ebe439d42cd519a017e26293c71eb3','f15d4e7bccc5dde9ba8241b831c1d634e4b89f91d3f8880506618fcbc4cdbfa5') if version=='V10' else ('final',100,'2a7062702a43803525025bb9ffdc5d9a21b53329ce93fda2f7b49d5f8b6450d4','4e30c64bc076b4515eac353d395e69d48cb257e9b467408fc466233ecabe3d86')
    p={'yolo_budget':3.5,'f3_scale':3.5/11,'rt_weight':2,'deim_weight':2,'rf_weight':4,'deimv2_weight':4,'nms_iou':.7,'wbf_iou':.75,'conf_type':'avg','allows_overflow':False,'total_weight':15.5,'top':100,'confidence':.001}
    require(r['schema']=='mmd-r20-production-v1' and r['version']==version and r['weights']==tag and r['policy']==p,'Frozen production recipe differs')
    require(r['deimv2']['checkpoint_sha256']==checkpoint and r['deimv2']['checkpoint_epoch']==epoch and r['deimv2']['loaded_ema_sha256']==ema,'Frozen checkpoint identity differs')
    require(r['source_v09_job']=='runs/val/mmd-r14-v09-jobs/job-20261128-224548' and r['base_recipe']=='mmd_r14_v09.json','V09 source job differs')
    ref=ROOT/r['reference_report'];require(digest(ref)==r['reference_report_sha256'],'R15 reference report changed')
    rr=read(ref)
    require(all(rr[k]==r['deimv2'][k] for k in r['deimv2']) and rr['inference']==r['inference'] and rr['identity']['run']==r['run'],'R15 native reference differs')
    v09.recipe()
    return r

def args(job,version,identity,dataset=Path('datasets/Test1000')):
    return SimpleNamespace(job=Path(job),version=version,result_dir=Path(job)/version,cache=Path(job)/version/'deimv2-candidates',
                           test_identity=Path(identity),dataset=Path(dataset),stop_file=Path(job)/'stop.requested')

def source_files():
    files=v09.source_files()
    for n in NEW:files[n]=(ROOT/n).read_bytes()
    p=read(ROOT/'mmd_r15_deimv2.json');archive=p['source_archive']
    require(digest(ROOT/archive)==p['source_archive_sha256'],'DEIMv2 source ZIP changed')
    files[archive]=(ROOT/archive).read_bytes()
    # Reuse the repository's dependency check; include actual local dependencies
    # of the new adapter (without changing any upstream production source).
    import ast
    pending=[n for n in files if n.endswith('.py') and '/' not in n]
    while pending:
        n=pending.pop()
        for node in ast.walk(ast.parse(files[n])):
            mods=([x.name for x in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.level==0 else [])
            for mod in mods:
                if not mod:continue
                dep=mod.replace('.','/')+'.py'
                if dep not in files and (ROOT/dep).is_file():
                    files[dep]=(ROOT/dep).read_bytes();pending.append(dep)
    v09.check_local_dependencies(files)
    return files

def code_identity():return {n:sha256(b).hexdigest() for n,b in sorted(source_files().items())}

def base(a,load=True):
    r=recipe(a.version);identity=test_identity(a.test_identity,a.dataset)
    result=ROOT/r['source_v09_job']/'V09'
    historical_v09_code(result,identity)
    old=v09.arguments(ROOT/r['source_v09_job'],a.test_identity);old.dataset=a.dataset
    data=v09.sources(old,load=load)
    rf,bank=v09.rf_cache(old,data[2],data[4])
    m=read(result/'submission_manifest.json')
    require(data[5]==m['rt_candidate'] and data[7]==m['deim_candidate'] and rf==m['rf_candidate'],'V09 raw source reports differ')
    return data,bank,{'v09_manifest_sha256':digest(result/'submission_manifest.json'),'v09_result_sha256':m['archive_sha256'],'rf':rf}

def checkpoint(a):
    r=recipe(a.version);path=ROOT/'runs/rgbdt'/r['run']/('best.pth' if r['weights']=='best' else 'last.pth')
    require(digest(path)==r['deimv2']['checkpoint_sha256'],'Production checkpoint SHA differs')
    return path

def preflight(a):
    r=recipe(a.version);identity=test_identity(a.test_identity,a.dataset);verify_payloads(identity,a.dataset)
    checkpoint(a);data,_,old=base(a,False);code_identity()
    dump(a.result_dir/'preflight.json',{'passed':True,'version':a.version,'recipe':r,'stems':data[2],'image_list_sha256':data[4],'reused':old,'exit_code':0})

def read_cache(a,stems,image_hash):
    r=recipe(a.version);rep=read(a.cache/'report.json')
    expected={'schema':'mmd-r20-test-candidates-v1','version':a.version,'image_stems':stems,'image_list_sha256':image_hash,'checkpoint':r['deimv2'],'inference':r['inference'],'recipe_sha256':digest(ROOT/f'mmd_r20_{a.version.lower()}.json')}
    require(all(rep.get(k)==v for k,v in expected.items()),'DEIMv2 cache identity differs')
    require(digest(a.cache/'candidates.json.gz')==rep['candidate_sha256'],'DEIMv2 candidate hash changed')
    import gzip,math
    raw=json.loads(gzip.decompress((a.cache/'candidates.json.gz').read_bytes()));require(set(raw)==set(stems),'Candidate coverage differs')
    result={}
    for s in stems:
        require(len(raw[s])<=300,'raw top300 exceeded');rows=[]
        for v in raw[s]:
            require(len(v)==6 and not isinstance(v[0],bool) and v[0]==int(v[0]),'Invalid class row')
            b=Box(int(v[0]),tuple(v[1:5]),v[5]);require(valid_box(b) and all(math.isfinite(x) for x in v) and all(-1e-7<=x<=1+1e-7 for x in b.xyxy),'Invalid raw candidate')
            rows.append(b)
        result[s]=rows
    return rep,result

def test_document(images):
    from PIL import Image
    doc={'images':[],'annotations':[],'categories':[{'id':i,'name':c} for i,c in enumerate(CLASSES)]}
    for i,path in enumerate(images,1):
        with Image.open(path) as im:w,h=im.size
        doc['images'].append({'id':i,'file_name':str(path.resolve()),'width':w,'height':h})
    return doc

def loader_config(cfg,doc_path,image_root):
    c=cfg.yaml_cfg['val_dataloader']
    c['dataset']['img_folder']=str(image_root.resolve());c['dataset']['ann_file']=str(doc_path.resolve())
    c.update(num_workers=0,persistent_workers=False,total_batch_size=1)

def load_model(a):
    import torch
    import r15_deimv2 as deim
    r=recipe(a.version);p=deim.plan(SimpleNamespace(config=ROOT/r['training_config'],name=r['run']))
    deim.runtime(p);run=ROOT/'runs/rgbdt'/r['run']
    ck=deim.load_checkpoint(checkpoint(a),deim.identity(SimpleNamespace(config=ROOT/r['training_config'],name=r['run']),p),p)
    require(ck['last_epoch']+1==r['deimv2']['checkpoint_epoch'],'EMA epoch differs')
    cfg=deim.configuration(p,run);model=cfg.model;state=ck['ema']['module'];model.load_state_dict(state,strict=True)
    deim.verify_qkv_masks(model.state_dict(),state);h=sha256()
    for k,v in model.state_dict().items():
        require(torch.equal(v,state[k]),'Loaded EMA differs: '+k);h.update(k.encode());h.update(v.contiguous().numpy().tobytes())
    require(h.hexdigest()==r['deimv2']['loaded_ema_sha256'],'EMA fingerprint differs')
    return cfg,model.eval()

def adapter_check(a):
    """Windows CPU-only: official H600 loader vs empty-target adapter, no model forward."""
    import torch
    from itertools import islice
    import r15_deimv2 as deim
    r=recipe(a.version);p=deim.plan(SimpleNamespace(config=ROOT/r['training_config'],name=r['run']));deim.runtime(p)
    from r12_deim_transforms import configure_workers
    cfg=deim.configuration(p,ROOT/'runs/rgbdt'/r['run']);configure_workers(cfg)  # spawned Windows workers need the transform adapter
    original=list(islice(cfg.val_dataloader,3))
    ann=read(ROOT/p['data_root']/'val.json');lookup={v['id']:v for v in ann['images']}
    paths=[Path(cfg.yaml_cfg['val_dataloader']['dataset']['img_folder'])/lookup[int(t[0]['image_id'])]['file_name'] for _,t in original]
    folder=a.result_dir/'adapter-check';folder.mkdir(parents=True,exist_ok=True);dump(folder/'images.json',test_document(paths))
    fresh=deim.configuration(p,ROOT/'runs/rgbdt'/r['run']);loader_config(fresh,folder/'images.json',Path('.'))
    records=[]
    for (x,t),(y,u) in zip(original,fresh.val_dataloader):
        require(torch.equal(x,y) and torch.equal(t[0]['orig_size'],u[0]['orig_size']),'Official adapter tensor/size differs')
        require(len(u[0]['labels'])==0,'Adapter must have empty labels');records.append({'tensor_exact':True,'orig_size':u[0]['orig_size'].tolist()})
    require(len(records)==3,'Adapter probe coverage differs');dump(folder/'report.json',{'passed':True,'records':records,'no_model_forward':True})

def collect(a):
    r=recipe(a.version);identity=test_identity(a.test_identity,a.dataset);images,image_hash=inputs('test',a.dataset);stems=[p.stem for p in images]
    require(stems==[Path(n).stem for n in identity['official_visible_ids']],'Official test order differs')
    if (a.cache/'report.json').exists():read_cache(a,stems,image_hash);return
    require(read(a.result_dir/'adapter-check/report.json')['passed'],'CPU adapter check required')
    cfg,model=load_model(a)
    import torch
    from r7_rtdetr import candidate_box
    a.cache.mkdir(parents=True,exist_ok=True)
    doc=test_document(images);dp=a.cache/'images.json';dump(dp,doc);loader_config(cfg,dp,a.dataset/'visible')
    bind={'schema':'mmd-r20-test-candidates-v1','version':a.version,'image_stems':stems,'image_list_sha256':image_hash,'checkpoint':r['deimv2'],'inference':r['inference'],'recipe_sha256':digest(ROOT/f'mmd_r20_{a.version.lower()}.json'),'code_sha256':code_identity()}
    ip=a.cache/'identity.json'
    if ip.exists():require(read(ip)==bind,'Partial export identity changed')
    else:dump(ip,bind)
    model=model.cuda().float();postprocess=cfg.postprocessor;values={};items={};lookup={v['id']:v for v in doc['images']}
    folder=a.cache/'images';folder.mkdir(exist_ok=True)
    with torch.inference_mode():
        for samples,targets in cfg.val_dataloader:
            v09.stop(a);image=lookup[int(targets[0]['image_id'])];s=Path(image['file_name']).stem;w,h=image['width'],image['height'];path=folder/(s+'.json')
            require(targets[0]['orig_size'].tolist()==[w,h] and len(targets[0]['labels'])==0,'Native test loader size/labels differ')
            expected={'identity_sha256':digest(ip),'input_sha256':identity['files']['visible/'+Path(image['file_name']).name]['sha256']}
            if path.exists():
                item=read(path);require(all(item[k]==vv for k,vv in expected.items()),'Per-image cache changed')
                require(item['rows_sha256']==sha256(json.dumps(item['rows'],separators=(',',':')).encode()).hexdigest(),'Per-image rows changed')
                rows=[Box(int(v[0]),tuple(v[1:5]),v[5]) for v in item['rows']]
            else:
                raw=model(samples.cuda().float());require(raw['pred_logits'].shape==(1,300,12) and raw['pred_boxes'].shape==(1,300,4),'Unexpected native query geometry')
                size=torch.stack([t['orig_size'] for t in targets]).cuda();post=postprocess(raw,size)[0]
                require(all(torch.isfinite(v).all() for v in post.values()),'Nonfinite native predictions');rows=[]
                for box,label,score in zip(post['boxes'].tolist(),post['labels'].tolist(),post['scores'].tolist()):
                    b=candidate_box(label,(box[0]/w,box[1]/h,box[2]/w,box[3]/h),score)
                    if b is not None:rows.append(b)
                rr=[[b.category,*b.xywh,b.confidence] for b in rows]
                item={**expected,'rows':rr,'rows_sha256':sha256(json.dumps(rr,separators=(',',':')).encode()).hexdigest()}
                tmp=path.with_suffix('.partial');dump(tmp,item);tmp.replace(path)
            values[s]=rows;items[s]=digest(path)
            if len(values)%100==0:print(a.version,'export',len(values),'/1000',flush=True)
    require(set(values)==set(stems),'Incomplete test collection');save_candidates(a.cache/'candidates.json.gz',{s:values[s] for s in stems})
    dump(a.cache/'report.json',{**bind,'candidate_sha256':digest(a.cache/'candidates.json.gz'),'per_image_sha256':items,'images':1000,'identity_sha256':digest(ip)})
    read_cache(a,stems,image_hash)

def fused(yolo,weights,rt,deim,rf,new):
    return submit(fuse([*yolo,nms(rt,.7),nms(deim,.7),nms(rf,.7),nms(new,.7)],.75,[*[w*3.5/11 for w in weights],2,2,4,4]),0)

def bundle(a,data,old,new):
    return {'schema':'mmd-r20-submission-v1','version':a.version,'recipe':recipe(a.version),'recipe_sha256':digest(ROOT/f'mmd_r20_{a.version.lower()}.json'),
            'base':old,'image_list_sha256':data[4],'code_sha256':code_identity(),'deimv2_report_sha256':digest(a.cache/'report.json'),'deimv2_candidate_sha256':new['candidate_sha256'],'manual_submission_only':True}

def pack(a):
    if (a.result_dir/'submission_manifest.json').exists():verify(a);return
    data,rf,old=base(a);_,banks,stems,ids,image_hash,_,rt,_,deim=data;rep,new=read_cache(a,stems,image_hash)
    specs=v09.v08.base.f3.registration()['variants']['F3']['members'];rows={}
    for s in stems:
        v09.stop(a);rows[s]=fused([banks[v09.v08.base.candidate_id(v)][s] for v in specs],[v['weight'] for v in specs],rt[s],deim[s],rf[s],new[s])
    a.result_dir.mkdir(parents=True,exist_ok=True);save_candidates(a.result_dir/'fused_predictions.json.gz',rows)
    dump(a.result_dir/'frozen_config.json',recipe(a.version))
    write_archive(rows,a.result_dir/'results.zip');parsed=check_archive(a.result_dir/'results.zip',stems);dump(a.result_dir/'test_ids.json',ids)
    dump(a.result_dir/'submission_manifest.json',{**bundle(a,data,old,rep),'images':1000,'boxes':sum(map(len,parsed.values())),'archive_sha256':digest(a.result_dir/'results.zip'),'test_ids_sha256':digest(a.result_dir/'test_ids.json'),'fused_sha256':digest(a.result_dir/'fused_predictions.json.gz')})

def verify(a):
    data,_,old=base(a,False);rep,_=read_cache(a,data[2],data[4]);r=read(a.result_dir/'submission_manifest.json')
    require(read(a.result_dir/'frozen_config.json')==recipe(a.version),'Saved version configuration changed')
    require(all(r.get(k)==v for k,v in bundle(a,data,old,rep).items()),'Production manifest changed')
    for n,key in [('results.zip','archive_sha256'),('test_ids.json','test_ids_sha256'),('fused_predictions.json.gz','fused_sha256')]:require(digest(a.result_dir/n)==r[key],'Production artifact hash changed: '+n)
    require(read(a.result_dir/'test_ids.json')==data[3],'Official IDs changed')
    parsed=check_archive(a.result_dir/'results.zip',data[2]);require(sum(map(len,parsed.values()))==r['boxes'],'Box count changed')
    return r

def audit(a):
    r=verify(a);data,rf,_=base(a);_,banks,stems,_,image_hash,_,rt,_,deim=data;_,new=read_cache(a,stems,image_hash)
    specs=v09.v08.base.f3.registration()['variants']['F3']['members'];p=recipe(a.version)['policy']
    with ZipFile(a.result_dir/'results.zip') as z:
        for s in stems:
            streams=[banks[v09.v08.base.candidate_id(v)][s] for v in specs]+[nms(b[s],p['nms_iou']) for b in [rt,deim,rf,new]]
            weights=[v['weight']*p['f3_scale'] for v in specs]+[p[k] for k in ['rt_weight','deim_weight','rf_weight','deimv2_weight']]
            rows=submit(fuse(streams,p['wbf_iou'],weights),0)
            text=''.join(f'{b.category} '+' '.join(f'{x:.8f}' for x in (*b.xywh,b.confidence))+'\n' for b in rows).encode()
            require(z.read(s+'.txt')==text,'Independent row replay differs: '+s)
    dump(a.result_dir/'independent_audit.json',{'passed':True,'images':1000,'archive_sha256':r['archive_sha256'],'exit_code':0})

def project(a):
    r=verify(a);files=source_files()
    for n in ['submission_manifest.json','test_ids.json','independent_audit.json','frozen_config.json']:files[n]=(a.result_dir/n).read_bytes()
    files['test1000_identity.json']=a.test_identity.read_bytes()
    files['README.md']=(f'# {a.version}\nFrozen V09 plus DEIMv2 {recipe(a.version)["weights"]} W4; total15.5.\nRun run_mmd_r20_production_windows.ps1. Data, checkpoints and raw candidates are external hash-bound assets. No automatic submission.\n').encode()
    files['SHA256.json']=json.dumps({n:{'bytes':len(v),'sha256':sha256(v).hexdigest()} for n,v in files.items()},indent=2).encode()
    path=a.result_dir/'project_version.zip'
    if not path.exists():
        tmp=path.with_suffix('.partial')
        with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
            for n,b in files.items():z.writestr(a.version+'/'+n,b)
        verify_package(tmp);tmp.replace(path)
    prefix,_=verify_package(path);require(prefix==a.version,'Project version prefix differs')
    with ZipFile(path) as z:
        for n,h in r['code_sha256'].items():require(sha256(z.read(prefix+'/'+n)).hexdigest()==h,'Packaged code changed: '+n)
        for n in ['submission_manifest.json','test_ids.json','independent_audit.json','frozen_config.json']:require(z.read(prefix+'/'+n)==(a.result_dir/n).read_bytes(),'Packaged provenance differs')

def final(a):
    r=verify(a);audit_record=read(a.result_dir/'independent_audit.json')
    require(audit_record['passed'] and audit_record['archive_sha256']==r['archive_sha256'],'Independent audit failed');project(a)
    dump(a.result_dir/'final_validation.json',{'version':a.version,'images':r['images'],'boxes':r['boxes'],'recipe':recipe(a.version),'results_sha256':r['archive_sha256'],'project_sha256':digest(a.result_dir/'project_version.zip'),'exit_code':0,'manual_submission_only':True})

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['source-identity','preflight','adapter_check','collect','pack','verify','audit','project','final']);p.add_argument('--version',choices=['V10','V11'],default='V10');p.add_argument('--job',type=Path);p.add_argument('--test-identity',type=Path,default=Path('runs/data/mmd-test1000-identity/identity.json'));p.add_argument('--dataset',type=Path,default=Path('datasets/Test1000'));v=p.parse_args()
    if v.phase=='source-identity':print(json.dumps(code_identity(),sort_keys=True,separators=(',',':')));return
    if v.job is None:p.error('--job required')
    a=args(v.job,v.version,v.test_identity,v.dataset);globals()[v.phase](a);print(a.version,v.phase,'complete',flush=True)

if __name__=='__main__':main()
