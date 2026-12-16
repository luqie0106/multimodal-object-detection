"""Use plain frozen F0; no input other than each sealed source RGB crop."""
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as vf, InterpolationMode

from common import (ROOT,JOB,FA,CK,Q,PRIOR,RGB,UP,HASHES,BUDGET,read,write,sha,stamp,convert)

OPS=['Resize','ConvertPILImage','Normalize']
MEAN=(.485,.456,.406)
STD=(.229,.224,.225)
EPS=2*np.finfo(np.float32).eps
M=time.monotonic


def tensor(im):
    return vf.normalize(vf.pil_to_tensor(vf.resize(im,[1024,1024],interpolation=InterpolationMode.BILINEAR)).float()/255.,
                        MEAN,STD)


def getim(frame):
    n=frame['file_name']
    assert not Path(n).is_absolute() and '..' not in Path(n).parts
    p=RGB/n
    assert p.resolve().is_relative_to(RGB.resolve())
    with Image.open(p) as a:
        assert a.size==(frame['width'],frame['height'])
        return a.convert('RGB')


def rows(v,post,w,h):
    b,l=v['pred_boxes'].float(),v['pred_logits'].float()
    assert b.shape==(1,300,4) and l.shape==(1,300,12)
    assert bool(torch.isfinite(b).all() and torch.isfinite(l).all())
    p,flat=l.sigmoid().flatten(1).topk(300,dim=-1)
    native=post({'pred_boxes':b,'pred_logits':l},l.new_tensor([[w,h]]))[0]
    assert native['boxes'].shape==(300,4) and torch.equal(native['scores'],p[0])
    assert torch.equal(native['labels'],flat[0]%12)
    return native,flat[0].cpu().tolist()


def peak():
    p=torch.cuda.max_memory_reserved()
    assert p<=BUDGET['reserved'],p
    return p


def run():
    t0=M()
    limit=float(os.environ['ZROI_GPU_DEADLINE'])
    wl=float(os.environ['ZROI_WALL_DEADLINE'])
    cg=Path(os.environ['ZROI_CGROUP']); cpu0=float(os.environ['ZROI_CPU_ORIGIN'])
    def cpu():
        return int(dict(z.split() for z in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6-cpu0
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    proof=read(JOB/'identity.json'); plan=read(JOB/'windows.json')
    assert sha(JOB/'windows.json')==proof['plan_sha256']
    for p in (CK,Q/'B-images.json',Q/'native.json.gz',Q/'queries.npz',PRIOR/'B.json'):
        assert stamp(p)==proof['verified'][str(p)]['stat']
    assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(BUDGET['reserved']/torch.cuda.get_device_properties(0).total_memory)
    sys.path[:0]=[str(FA/'src'),str(ROOT)]
    import quality as q
    from engine.edgecrafter import decoder
    assert Path(decoder.__file__).resolve()==(UP/'engine/edgecrafter/decoder.py').resolve()
    cfg=q.cfg()
    data=cfg.yaml_cfg['val_dataloader']['dataset']
    assert Path(data['img_folder']).resolve()==RGB.resolve()
    cfgops=data['transforms']['ops'];assert [x['type'] for x in cfgops]==OPS
    assert tuple(cfgops[0]['size'])==(1024,1024) and cfgops[1].get('scale',True) and cfgops[1].get('dtype','float32')=='float32'
    assert tuple(cfgops[2]['mean'])==MEAN and tuple(cfgops[2]['std'])==STD
    data['ann_file']=str(Q/'B-images.json')
    ds=cfg.val_dataloader.dataset
    meta=read(Q/'B-images.json'); frames=meta['images']; assert not meta['annotations']
    pos={k:i for i,k in enumerate(ds.ids)}
    assert len(pos)==700 and set(pos)=={i['id'] for i in frames}
    model=cfg.model;post=cfg.postprocessor.eval().cuda()
    assert post.num_classes==12 and post.num_top_queries==300 and post.use_focal_loss and not post.remap_mscoco_category
    ck=torch.load(CK,map_location='cpu',weights_only=False)
    assert ck['last_epoch']==49 and ck['ema']['updates']==17500
    model.load_state_dict(ck['ema']['module'],strict=True);del ck
    model.requires_grad_(False).eval().cuda()
    outer=model.decoder
    assert outer.decoder.eval_idx==3 and outer.query_select_method=='default' and not outer.learn_query_content
    arch=read(Q/'native.json.gz')
    stems=[Path(f['file_name']).stem for f in frames]
    assert arch['stems']==stems and arch['arms'][0]=='F0'
    frozen=np.load(Q/'queries.npz',allow_pickle=False)
    grids=frozen['grid']; pred=frozen['pred'][:,0].copy();frozen.close()
    assert grids.shape==(700,300) and pred.shape==(700,300,16)
    original=read(PRIOR/'B.json')['rows']
    n32=min(32,plan['routed'])
    assert n32>0
    count=0; steps=0; full=0; rejects=Counter(); par=[]; t8=None
    with torch.inference_mode():
        for i,frame in enumerate(frames[:8]):
            name=stems[i];w,h=frame['width'],frame['height']; image=getim(frame)
            xi,tar=ds[pos[frame['id']]]
            assert tuple(tar['orig_size'].tolist())==(w,h) and int(tar['image_id'])==frame['id']
            tx=tensor(image)
            assert tx.shape==(3,1024,1024) and torch.equal(xi,tx)
            assert torch.equal(tx,tensor(image.crop((0,0,w,h))))
            assert len(set(grids[i]))==300
            a=torch.from_numpy(pred[i]).cuda()
            out,flat=rows({'pred_boxes':a[None,:,:4],'pred_logits':a[None,:,4:]},post,w,h)
            rr=np.asarray(q.native_to_rows(out,w,h))
            x,y=np.asarray(arch['raw'][i][0]),np.asarray(original[name])
            valid=out['boxes'].clamp(min=0).minimum(out['boxes'].new_tensor([w,h,w,h]))
            ix=torch.where((valid[:,2:]>valid[:,:2]).all(1))[0].cpu().tolist()
            assert rr.shape==x.shape==y.shape and [flat[j] for j in ix]==arch['flat'][i][0]
            assert np.array_equal(rr[:,0],x[:,0]) and np.array_equal(rr[:,0],y[:,0])
            err=float(max(np.abs(rr-x).max(initial=0),np.abs(rr-y).max(initial=0)))
            assert err<=EPS
            inv=[convert(w,h,(0,0,w,h),k,xy,p)[0]
                 for k,xy,p in zip(out['labels'].cpu().tolist(),out['boxes'].cpu().tolist(),
                                    out['scores'].cpu().tolist())]
            inverse=np.asarray([r for r in inv if r is not None])
            assert inverse.shape==rr.shape and np.abs(inverse-rr).max(initial=0)<=EPS
            par.append(err)
        write(JOB/'parity.json',dict(images=8,input_exact=True,max_archive_post_error=max(par),
                                   fp32_post_epsilon=float(EPS),whole_image_new_forwards=0))
        del arch,original,pred,grids
        assert convert(200,100,(0,0,100,50),0,[0,5,10,25],.5)[1]=='kept'
        assert convert(200,100,(50,0,150,50),0,[0,5,10,25],.5)[1]=='artificial_edge'
        assert convert(200,100,(50,0,150,50),0,[50,5,60,25],.5)==([0,.525,.15,.05,.2,.5],'kept')
        tmp=JOB/'crops-partial.jsonl.gz'
        import gzip,json
        with gzip.open(tmp,'wt',compresslevel=1) as fp:
            for name,frame in zip(stems,frames):
                item=plan['frames'][name]; full+=1
                if item is None: continue
                w,h=frame['width'],frame['height']
                image=getim(frame); memo={};out={}
                for arm,win in item['windows'].items():
                    key=tuple(win)
                    if key not in memo:
                        crop=image.crop(key);cw,ch=crop.size
                        assert (cw,ch)==(win[2]-win[0],win[3]-win[1])
                        xi=tensor(crop).unsqueeze(0).cuda()
                        with torch.autocast('cuda',dtype=torch.bfloat16): y=model(xi)
                        py,flat=rows(y,post,cw,ch);steps+=1
                        seq=[]
                        for i,(k,xy,pr) in enumerate(zip(py['labels'].cpu().tolist(),py['boxes'].cpu().tolist(),
                                                        py['scores'].cpu().tolist())):
                            r,tag=convert(w,h,win,k,xy,pr)
                            seq.append([flat[i],xy,pr,r,tag])
                        assert len(seq)==300 and len(set(flat))==300
                        memo[key]=seq
                    out[arm]=memo[key]
                    rejects.update((arm,r[-1]) for r in out[arm])
                fp.write(json.dumps([name,out],allow_nan=False,separators=(',',':'))+'\n')
                count+=1
                res=peak();now=M()
                if count==8:
                    t8=(now,cpu(),steps)
                if count==n32:
                    a1,a2,a3=t8 if n32>8 else (t0,0.,0)
                    # Wall/CPU rates based on actual activated images, using the frozen count of
                    # unique physical windows for budget projection. First 32 not repeated.
                    rest=plan['physical']-steps; scale=rest/max(1,steps-a3)*1.2
                    dur=(now-a1)*scale+12
                    e_cpu=(cpu()-a2)*scale+12
                    d=dict(routed_prefix=count,unique_prefix=steps,projected_crop_wall_s=dur,
                           projected_crop_cpu_s=e_cpu,gpu_elapsed_s=now-t0,peak_reserved_bytes=res,
                           remaining_gpu_s=limit-now,cpu_used_s=cpu(),wall_remaining_s=wl-now,
                           reserve_score_cpu_s=300,reserve_score_wall_s=300)
                    d['passed']=dur<limit-now and dur+300<wl-now and e_cpu+300<BUDGET['cpu_s']-cpu()
                    write(JOB/'admission.json',d);print('ADMISSION',d,flush=True)
                    if not d['passed']: raise TimeoutError('remaining frozen experiment outside hardware budget')
                assert now+1<limit
                if count%100==0: print('PROGRESS',count,steps,now-t0,res,flush=True)
    assert full==700 and count==plan['routed'] and steps==plan['physical']
    tmp.rename(JOB/'crops.jsonl.gz')
    write(JOB/'forward.json',dict(images=full,routed=count,logical_forwards=2*count,
          physical_forwards=steps,f0_forwards=0,peak_reserved_bytes=peak(),stage_seconds=M()-t0,
          input_window_sha256=proof['plan_sha256'],crop_sha256=sha(JOB/'crops.jsonl.gz'),
          statuses={f'{k[0]}:{k[1]}':v for k,v in rejects.items()}))


if __name__=='__main__': run()
