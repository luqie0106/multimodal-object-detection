"""One admitted detector per process, using its own environment. No GPU/import-time input reads.

admit: CPU-only tensor/size/class/EMA/postprocessor admission; no detector forward.
collect: sealed IDs, actual input payload hashes, no labels; freeze + independent authorization.
"""
import argparse
from copy import deepcopy
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import tempfile
import sys

from r32_production import ROOT, read, checked, sha, require, bound, freeze, check_hash

AVAILABLE=('XFinal','XBest')


def runtime_code():
    return {n:sha(ROOT/n) for n in ('r32_production_export.py','r29_astra_infer.py','r15_deimv2.py','r12_deim_transforms.py',
                                     'r7_rtdetr.py','r24_data.py','r15_score.py','r28_deimv2.py','r11_deim.py','r11_deim_runtime.py','e05_competition_eval.py')}


def profile_check(k,p):
    require(k in AVAILABLE and p['schema']=='mmd-r32-export-profile-v1' and p['source']==k,'Wrong or unavailable source profile')
    for n in ('checkpoint','h600','config','h600_report','r28_score','native_score'): check_hash(p[n]['sha256'])
    check_hash(p['x_matrix_admission']['sha256'])
    return p


def snapshot_hashes(k,p):
    result={'model_config.yml':p['config']['sha256'],'h600_reference.json':p['h600_report']['sha256']}
    result['x_matrix_admission.json']=p['x_matrix_admission']['sha256']
    result.update({n+'.json':p[n]['sha256'] for n in ('native_score','r28_score')})
    return result


def admitted(k,r):
    p=profile_check(k,read(bound(r['profile']))); a=read(bound(r['admission']))
    require(a['schema']=='mmd-r32-cpu-export-admission-v1' and a['source']==k and a['profile_sha256']==r['profile']['sha256'] and
            a['passed'] is True and a['adapter_sha256']==sha(__file__) and a['code']==runtime_code() and a['checkpoint_sha256']==p['checkpoint']['sha256'] and
            a['cuda_initialized'] is False and a['detector_forwards']==0 and len(a['tensors'])==8 and all(v['tensor_exact'] for v in a['tensors'].values()),'Wrong CPU export admission')
    return p,a


def binding(k,r,digest,assets,a):
    return dict(schema='mmd-r32-test-export-v1',source=k,freeze_sha256=digest,profile_sha256=r['profile']['sha256'],
                admission_sha256=r['admission']['sha256'],adapter_sha256=a['adapter_sha256'],checkpoint_sha256=a['checkpoint_sha256'],
                test_identity_sha256=assets['test_identity_sha256'],image_list_sha256=assets['image_list_sha256'],
                native_queries=300,precision='FP32',ir='unused',classwise_nms=False)


def x_profile(k, admission, out):
    """Derive paths only from the completed R32 H600 matrix and the actual R28 run."""
    from r24_data import save
    require(k in AVAILABLE and not out.exists(),'Choose a fresh X profile')
    adm=read(admission); record=adm['identities'][k[1:]]; root=Path(adm['managed_complete']).parent
    checked(root/'complete.json',adm['config']['complete_sha256'])
    path=root/k[1:].lower()/'report.json'; report=read(checked(path,record['report_sha256']))
    score=checked(root/(k[1:].lower()+'-score-output')/'report.json',record['r28_score_sha256']); sc=read(score)
    native=checked(path.parent/'native-score.json',sc['native_score']['sha256']); require(sc['exit_code']==0 and not sc['preview'] and sc['candidate']==report,'R28 score/report differs')
    run=ROOT/'runs/rgbdt'/report['identity']['run']; cfg=run/'effective_config.yml'
    ck=checked(report['checkpoint_path'],record['checkpoint_sha256']); h600=checked(path.parent/'candidates.json.gz',record['candidate_sha256'])
    def ref(path): return dict(path=str(path),sha256=sha(path))
    p=dict(schema='mmd-r32-export-profile-v1',source=k,x_matrix_admission=ref(admission),config=ref(cfg),
           h600_report=ref(path),h600=ref(h600),checkpoint=ref(ck),r28_score=ref(score),native_score=ref(native),train2000=read(cfg)['val_dataloader']['dataset']['img_folder'])
    p['train2000']=str(Path(p['train2000']).parent); profile_check(k,p); save(out,p)


def assets(k,p):
    ck,config,report=bound(p['checkpoint']),bound(p['config']),bound(p['h600_report'])
    meta=read(report); files={'model_config.yml':config,'h600_reference.json':report}
    require(meta['checkpoint_sha256']==sha(ck) and meta['candidate_sha256']==p['h600']['sha256'],'Reference and actual weights differ')
    adm=bound(p['x_matrix_admission']); files['x_matrix_admission.json']=adm
    rec=read(adm)['identities'][k[1:]]
    for n in ('native_score','r28_score'): files[n+'.json']=bound(p[n])
    sc=read(files['r28_score.json']); ns=read(files['native_score.json'])
    require(sc['candidate']==meta and sc['exit_code']==0 and not sc['preview'] and rec['r28_score_sha256']==p['r28_score']['sha256'] and
            sc['native_score']['sha256']==p['native_score']['sha256'] and ns['images']==600 and not ns['preview'] and
            abs(ns['checkpoint_ap_delta'])<=ns['checkpoint_ap_sanity_bound'] and meta['inference']['precision']=='FP32','Original full FP32 native/converted validation differs')
    require(rec['gate']['fusion_eligible'] and rec['gate']['checkpoint_hash_verified'] and
            rec['report_sha256']==p['h600_report']['sha256'] and rec['candidate_sha256']==meta['candidate_sha256'] and
            rec['checkpoint_sha256']==meta['checkpoint_sha256'] and rec['loaded_ema_sha256']==meta['loaded_ema_sha256'], 'X matrix admission differs')
    require(meta['architecture']=='DEIMv2-DINOv3-X' and meta['training_images']==1400 and meta['images']==600 and not meta['h600_training_overlap'] and
            meta['checkpoint_selection_bias'] is (k=='XBest') and (k!='XFinal' or meta['checkpoint_epoch']==100),'Wrong R28 endpoint')
    return ck,config,meta,files


def load_cpu(k,p,*,admit=False):
    import torch
    ck,cfg_path,meta,files=assets(k,p)
    torch.set_num_threads(2)
    env={n:version(n) for n in ('torch','torchvision','numpy','Pillow')}
    import r15_deimv2 as D
    pp=meta['identity']['recipe']; D.runtime(pp)
    from engine.core import YAMLConfig
    if admit:
        from r28_deimv2 import configuration
        require(cfg_path.name=='effective_config.yml','Use the original R28 config')
        cfg=configuration(pp,cfg_path.parent)  # exact read-only comparison to the official R28 effective recipe
    else: cfg=YAMLConfig(str(cfg_path))
    require(cfg.yaml_cfg['DINOv3STAs']['weights_path'] is None and cfg.yaml_cfg['HGNetv2']['pretrained'] is False and
          cfg.yaml_cfg['eval_spatial_size']==[1024]*2 and pp['imgsz']==1024 and
          pp['upstream_config']=='configs/deimv2/deimv2_dinov3_x_coco.yml','Wrong X1024 config')
    state=torch.load(ck,map_location='cpu',mmap=True,weights_only=False); model=cfg.model
    ema=state['ema']['module']; model.load_state_dict(ema,strict=True)
    require(state['last_epoch']==meta['checkpoint_epoch']-1,'Wrong native epoch')
    D.verify_qkv_masks(model.state_dict(),ema)
    h=hashlib.sha256()
    for n,t in model.state_dict().items():
        require(torch.equal(t,ema[n]) and (not t.is_floating_point() or t.dtype==torch.float32),'Wrong loaded FP32 EMA tensor: '+n)
        h.update(n.encode()); h.update(t.contiguous().numpy().tobytes())
    require(h.hexdigest()==meta['loaded_ema_sha256'],'Loaded X EMA differs from actual H600 export')
    del ema,state
    from engine.data.transforms import Compose
    ops=deepcopy(cfg.yaml_cfg['val_dataloader']['dataset']['transforms']['ops'])
    require([v['type'] for v in ops]==['Resize','ConvertPILImage','Normalize'] and ops[0]['size']==[1024,1024], 'Wrong official validation transform')
    from e05_competition_eval import CLASSES
    require(meta['classes']==list(CLASSES),'H600 class order differs from competition')
    post=cfg.postprocessor
    require(type(post).__module__=='engine.deim.postprocessor' and type(post).__name__=='PostProcessor' and post.num_classes==12 and
            post.num_top_queries==300 and post.use_focal_loss and not post.remap_mscoco_category and not post.deploy_mode,'Wrong native postprocess')
    return cfg,model.float().eval(),Compose(ops),post,files,env


def build(k,p):
    from PIL import Image
    import torch
    from r7_rtdetr import candidate_box
    cfg,model,transform,post,files,env=load_cpu(k,p)
    require(torch.cuda.is_available(),'CUDA unavailable'); model=model.cuda()

    @torch.inference_mode()
    def predict(rgb):
        with Image.open(rgb) as frame: rgb_image=frame.convert('RGB'); w,h=frame.size
        from r29_astra_infer import tensor
        raw=model(tensor(transform,rgb_image,torch).cuda()); require(raw['pred_logits'].shape==(1,300,12) and raw['pred_boxes'].shape==(1,300,4),'Wrong native query shape')
        result=post(raw,torch.tensor([[w,h]],device='cuda'))[0]; labels,boxes,scores=(result[n] for n in ('labels','boxes','scores'))
        require(labels.shape==(300,) and boxes.shape==(300,4) and scores.shape==(300,), 'Raw postprocess is not top300')
        rows=[]
        for label,(x1,y1,x2,y2),score in zip(labels.tolist(),boxes.tolist(),scores.tolist()):
            b=candidate_box(label,(x1/w,y1/h,x2/w,y2/h),score)
            if b is not None: rows.append(b)
        return rows,[w,h]
    return predict,files,env


def admit(k,profile_path,out):
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    import torch
    from PIL import Image
    from r4b_collect_candidates import inputs
    from e05_competition_eval import CLASSES
    from r29_astra_infer import tensor
    from r24_data import save
    p=profile_check(k,read(profile_path)); require(not out.exists(),'Do not overwrite an admission')
    train=Path(p['train2000']).resolve(strict=True); require(train.name.casefold()=='train2000','CPU admission requires official Train2000 root')
    images,_=inputs('holdout',train); require(len(images)==600,'Expected H600')
    bound(p['h600']); cfg,model,transform,post,_,env=load_cpu(k,p,admit=True); tensors={}
    cfg.yaml_cfg['val_dataloader'].update(num_workers=0,persistent_workers=False,total_batch_size=1)
    loader=cfg.val_dataloader; ds=loader.dataset; lookup={Path(ds.coco.imgs[i]['file_name']).stem:j for j,i in enumerate(ds.ids)}
    require(loader.num_workers==0 and len(ds)==600 and ds.coco.cats.keys()==set(range(12)) and
            [ds.coco.cats[i]['name'] for i in range(12)]==list(CLASSES) and set(lookup)=={im.stem for im in images},'Official H600 loader/classes differ')
    for im in images[::75]:
        native,target=ds[lookup[im.stem]]
        with Image.open(im) as image:
            x=tensor(transform,image.convert('RGB'),torch)
            require(torch.equal(x[0],native) and target['orig_size'].tolist()==list(image.size),'Official input tensor/size differs: '+im.stem)
            tensors[im.stem]=dict(tensor_exact=True,width_height=list(image.size),tensor_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest())
    # Deterministic synthetic logits distinguish all 12 labels and their flattened query indices; no model forward.
    logits=torch.full((1,300,12),-10.); ids=torch.arange(300); logits[0,ids,ids%12]=torch.linspace(4.,1.,300)
    boxes=torch.full((1,300,4),.25); got=post(dict(pred_logits=logits,pred_boxes=boxes),torch.tensor([[640,360]]))[0]
    require(torch.equal(got['labels'],ids%12) and torch.allclose(got['scores'],torch.sigmoid(logits[0,ids,ids%12]),rtol=0,atol=1e-7) and
            torch.equal(got['boxes'],torch.tensor([80.,45.,240.,135.]).expand(300,4)), 'Native class/top300/width-height probe differs')
    require(all(v.device.type=='cpu' for v in model.parameters()) and not torch.cuda.is_initialized(),'Unexpected accelerator use')
    save(out,dict(schema='mmd-r32-cpu-export-admission-v1',source=k,passed=True,profile_sha256=sha(profile_path),
                  adapter_sha256=sha(__file__),code=runtime_code(),checkpoint_sha256=p['checkpoint']['sha256'],tensors=tensors,runtime=env,
                  class_order=list(CLASSES),loaded_ema_sha256=read(bound(p['h600_report']))['loaded_ema_sha256'],
                  native_top300_probe=True,cuda_initialized=False,detector_forwards=0))


def collect(k,f,digest,cache):
    from r24_data import save,write_predictions,packed,unpack,read as read_gz
    from r29_astra_production import sealed_identity,ASSET_FILE,fingerprint
    require(k in f['sources'],'Detector not in the selection'); r=f['sources'][k]; p,a=admitted(k,r); bound(f['selection'])
    shared=read(ASSET_FILE); bind=binding(k,r,digest,shared,a); dest=cache/k
    if dest.exists():
        rep=read(dest/'report.json'); require(all(rep.get(n)==v for n,v in bind.items()),'Existing export has different identity')
        checked(dest/'candidates.json.gz',rep['candidate_sha256']); return
    identity,ids,stems=sealed_identity(); root=ROOT/shared['data_root']; predict,files,env=build(k,p)
    require(env==a['runtime'],'Export environment differs from H600 admission')
    cache.mkdir(parents=True,exist_ok=True)
    parts=cache/(k+'.partial'); parts.mkdir(exist_ok=True); ip=parts/'identity.json'
    if ip.exists(): require(read(ip)==bind,'Partial source bound to different freeze')
    else: save(ip,bind)
    identity_hash=sha(ip)
    with tempfile.TemporaryDirectory(dir=cache,prefix='.'+k+'-') as tmp:
        stage=Path(tmp)/k; (stage/'source').mkdir(parents=True)
        for name,path in files.items(): shutil.copyfile(path,stage/'source'/name); checked(stage/'source'/name,snapshot_hashes(k,p)[name])
        rows={}
        for name,s in zip(ids,stems):
            if (cache/'stop.requested').exists(): raise SystemExit(75)
            wanted=identity['files'][name]['sha256']; sp=parts/(s+'.json.gz')
            if sp.exists():
                r=read_gz(sp); h=r.pop('payload_sha256'); require(r['binding']==identity_hash and r['stem']==s and r['input_sha256']==wanted and fingerprint(r)==h,'Corrupt partial candidate: '+s)
                rows[s]=unpack({s:r['rows']})[s]
            else:
                checked(root/name,wanted); rows[s],_=predict(root/name)
                r=dict(binding=identity_hash,stem=s,input_sha256=wanted,rows=packed({s:rows[s]})[s]); save(sp,{**r,'payload_sha256':fingerprint(r)})
        write_predictions(stage/'candidates.json.gz',rows)
        save(stage/'report.json',dict(**bind,images=len(rows),rows=sum(map(len,rows.values())),candidate_sha256=sha(stage/'candidates.json.gz'),runtime=env))
        stage.rename(dest)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('phase',choices=['profile','admit','collect']); parser.add_argument('--source',choices=AVAILABLE,required=True)
    parser.add_argument('--matrix-admission',type=Path); parser.add_argument('--profile',type=Path); parser.add_argument('--out',type=Path); parser.add_argument('--cache',type=Path)
    parser.add_argument('--freeze',type=Path); parser.add_argument('--sha256'); parser.add_argument('--authorize-production',action='store_true'); args=parser.parse_args()
    os.chdir(ROOT); require(__debug__,'Assertions required')
    if args.phase=='profile':
        if not (args.matrix_admission and args.out): parser.error('--matrix-admission and fresh --out required')
        x_profile(args.source,args.matrix_admission,args.out); return
    if args.phase=='admit':
        if not (args.profile and args.sha256 and args.out): parser.error('CPU admit needs --source, --profile, --sha256, --out')
        admit(args.source,checked(args.profile,args.sha256),args.out); return
    if not (args.authorize_production and args.freeze and args.sha256 and args.cache and args.source): parser.error('collect requires a production-authorized frozen digest, cache and source')
    collect(args.source,freeze(args.freeze,args.sha256),args.sha256,args.cache)


if __name__=='__main__':
    try: main()
    except Exception as exc:
        torch=sys.modules.get('torch')
        if torch is not None and isinstance(exc,torch.cuda.OutOfMemoryError):
            print('typed CUDA OOM: '+str(exc),file=sys.stderr); sys.exit(86)
        raise
