"""Owner-approved preparatory CPU checks, strictly no forward or model update."""
import argparse
from collections import defaultdict
import json,os,resource,sys,time
from pathlib import Path
from checkpoint import publish,sha
from runtime import ROOT,OUT,SOURCE,ARM,contract,sha_init,checked,checked_ready
from fit import CFG,ORIG_SOURCE,SCRIPTS,check_assets
from export_native import images
from context import area,bind_train_dataset,cap_box,crop_plan
from preflight import ANN,ANN_SHA,read_exact

def runtime_path():
    sys.path[:0]=[str(ROOT/ORIG_SOURCE),str(ROOT/SCRIPTS),str(ROOT)]
    import torch
    from engine.core import YAMLConfig
    from engine.solver.ec_engine import train_one_epoch
    from ecdet_adapter import native_to_rows,nms_top100
    from formal_loop import TrainingGuard
    from train_formal import capture_formal_rng,restore_formal_rng,verify_raw_loss_guard
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    return torch,YAMLConfig

def validate(mode):
    t=time.perf_counter()
    check_assets(ROOT); ims=images(ROOT)
    if mode=='light':
        # Exercise imports of queue parent, real child, scorer and original train entry.
        import score,fit,export_native
        torch,YAMLConfig=runtime_path()
        cfg=YAMLConfig(str(ROOT/CFG))
        train=cfg.yaml_cfg['train_dataloader']
        assert cfg.yaml_cfg['num_classes']==12 and train['total_batch_size']==2
        proof=dict(outcome='COLD_CUDA_HIDDEN_NATIVE_CLOSURE',images=len(ims),torch=torch.__version__,
                   root_source=contract()['source_commit'],cuda_initialized=torch.cuda.is_initialized(),model_created=False)
    else:
        from runtime import parent_verified
        z=sha_init() if mode=='parent' else parent_verified(ROOT,OUT)
        torch,YAMLConfig=runtime_path()
        p=ROOT/'runs/research/ecdet_x_migration_20261209/formal-final-20261209a/final.pth'
        old=torch.load(p,weights_only=True,map_location='cpu',mmap=True)
        expected=contract()
        assert (old['last_epoch'],old['ema']['updates'],len(old['ema']['module']))==(49,35000,775)
        proof=dict(initialization=z,epoch=old['last_epoch']+1,initialization_ema_updates=old['ema']['updates'],
                   initialized_tensors=len(old['ema']['module']),model_created=False)
        if mode=='shape':
            c=YAMLConfig(str(ROOT/CFG)); m=c.model
            found=m.load_state_dict(old['ema']['module'],strict=True)
            assert not found.missing_keys and not found.unexpected_keys
            optimizer=c.optimizer
            lrs=[g['lr'] for g in optimizer.param_groups]
            assert [len(g['params']) for g in optimizer.param_groups]==[56,109,131,229,6,5]
            assert all(abs(x-4*y)<1e-15 for x,y in zip(lrs,expected['base_learning_rates'],strict=True))
            em=c.ema
            assert em.decay==.9999 and em.warmups==1000 and em.updates==0
            del old,m,optimizer,em,c
            # Pick the first deterministically eligible real Train1400 crop
            # in original native COCO ID order; no sampling from H600.
            j=json.loads(read_exact(ROOT/ANN,ANN_SHA)); labels=defaultdict(list)
            for x in j['annotations']:
                if not x.get('iscrowd',0):labels[x['image_id']].append(x)
            selected=None
            for i,im in enumerate(sorted(j['images'],key=lambda x:x['id'])):
                available=[]
                for x in labels[im['id']]:
                    a,b,w,h=x['bbox']
                    box=cap_box((a,b,a+w,b+h),im['width'],im['height'])
                    if area(box):available.append((box,x['category_id']))
                p=crop_plan([x[0] for x in available],[x[1] for x in available],
                            im['width'],im['height'],im['id'],0,expert=True)
                if p.rect is not None:
                    selected=(i,im,p);break
            assert selected is not None
            i,im,plan=selected
            # Real native loader entry end-to-end, no accelerator/labels from H600.
            for arm in ARM:
                c=YAMLConfig(str(ROOT/CFG)); tr=c.yaml_cfg['train_dataloader']; ds=tr['dataset']
                ds['ann_file']=str(ROOT/ANN);ds['img_folder']=str(ROOT/'datasets/Train2000/visible')
                tr['num_workers']=0;tr['persistent_workers']=False;f=ds['transforms']
                f['ops']=[x for x in f['ops'] if x['type'] in expected['native_shared_transforms']]
                f['mosaic_epoch']=0;f['mosaic_prob']=0.
                loader=c.train_dataloader; loader.set_epoch(0)
                bind_train_dataset(loader.dataset,expert=arm=='CONTEXT')
                raw,rawt=loader.dataset.load_item(i)
                xx,y=loader.dataset[i]
                assert int(rawt['image_id'].item())==int(y['image_id'].item())==im['id']
                assert tuple(xx.shape)==(3,1024,1024) and y['boxes'].shape[-1]==4
                a,b,u,v=plan.rect
                assert raw.size==((u-a,v-b) if arm=='CONTEXT' else (im['width'],im['height']))
                if arm=='CONTEXT':assert len(rawt['labels'])==len(plan.kept)
                proof.setdefault('real_native_train_samples',{})[arm]=dict(id=im['id'],
                     rows=len(y['boxes']),raw_wh=list(raw.size),shape=list(xx.shape))
            proof.update(model_created=True,optimizer_group_lrs=lrs)
        proof.update(outcome='COLD_CUDA_HIDDEN_'+mode.upper()+'_PASS',images_only_h600=len(ims),
                     torch=torch.__version__,cuda_initialized=torch.cuda.is_initialized())
    r=resource.getrusage(resource.RUSAGE_SELF)
    proof.update(real_forward=False,optimizer_updates=0,wall_s=time.perf_counter()-t,cpu_core_s=r.ru_utime+r.ru_stime,
                 ram_RUSAGE_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    publish(OUT/f'predeploy-{mode}.json',proof)
    print(json.dumps(proof))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('light','parent','shape'));a=p.parse_args()
    validate(a.mode)
