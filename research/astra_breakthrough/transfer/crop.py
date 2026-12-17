"""One authorized, label-free H600 corner crop from the original A700 F_A."""
import gzip,json,sys,time,os
from pathlib import Path
from collections import Counter
root=Path.cwd()
runs=root/'runs/research'
job=Path(__file__).resolve().parent
stage=runs/'mature-replay-20261217a/stage2'
src=runs/'z-roi-b700-20261216a-resume/source'
sys.path[:0]=[str(src),str(root)]
from common import windows,CK,sha,FA
from e05_competition_eval import Box,top_predictions
from r9_cpu.d2_rt_duplicates_lib import nms
def plan():
    data=stage/'exports/F_A'
    meta=json.loads((data/'native.meta.json').read_text())
    assert meta['phase']=='H600' and meta['train_image_overlap']==0
    assert meta['checkpoint_sha256']=='4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'
    assert sha(data/'native.json.gz')==meta['native_sha256']
    raw=json.load(gzip.open(data/'native.json.gz'))
    frames=json.loads((runs/'z-roi-k-mature-20261216a/metadata.json').read_text())
    assert not frames.get('annotations')
    table={Path(x['file_name']).stem:x for x in frames['images']}
    assert set(table)==set(raw) and len(raw)==600
    selected={}
    for s,im in table.items():
        bs=[Box(int(r[0]),tuple(r[1:5]),r[5]) for r in raw[s]]
        orig={id(b):i for i,b in enumerate(bs)}
        ss=top_predictions(nms([b for b in bs if b.confidence>=.001],.70))
        b=min((v for v in ss if v.confidence>=.05 and 16<=1024*max(v.xywh[2:])<=128),
              key=lambda v:(-v.confidence,orig[id(v)]),default=None)
        if b is not None:
            selected[s]=windows(im['width'],im['height'],b.xywh)['K']
    return table,selected,meta
def run():
    assert os.environ.get('MMD_GPU_LOCK_FD') and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    import torch
    import forward as f
    sys.path.insert(0,str(FA/'src'))
    import quality as q
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    table,selected,meta=plan()
    assert sha(CK)==meta['checkpoint_sha256']
    cfg=q.cfg()
    ops=cfg.yaml_cfg['val_dataloader']['dataset']['transforms']['ops']
    assert [x['type'] for x in ops]==f.OPS and tuple(ops[0]['size'])==(1024,1024)
    assert tuple(ops[-1]['mean'])==f.MEAN and tuple(ops[-1]['std'])==f.STD
    model=cfg.model
    ck=torch.load(CK,map_location='cpu',weights_only=False)
    assert ck['last_epoch']==49 and ck['ema']['updates']==17500
    model.load_state_dict(ck['ema']['module'],strict=True)
    del ck
    model.requires_grad_(False).eval().cuda()
    post=cfg.postprocessor.eval().cuda()
    counts=Counter()
    out=job/'A-crops.jsonl.gz'
    with torch.inference_mode(),gzip.open(out,'xt',compresslevel=1) as fh:
        for s,win in selected.items():
            image=f.getim(table[s])
            w,h=image.size
            part=image.crop(win)
            x=f.tensor(part).unsqueeze(0).cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=model(x)
            native,ids=f.rows(y,post,*part.size)
            kept=[]
            for j,k,xy,p in zip(ids,native['labels'].tolist(),native['boxes'].tolist(),native['scores'].tolist()):
                row,status=f.convert(w,h,win,k,xy,p)
                counts[status]+=1
                if status=='kept':kept.append(row)
            fh.write(json.dumps([s,kept],separators=(',',':'))+'\n')
    assert 0<len(selected)<=600 and sum(counts.values())==len(selected)*300
    (job/'crop.json').write_text(json.dumps(dict(checkpoint=meta['checkpoint_sha256'],windows=selected,
            counts=counts,sha=sha(out),peak_reserved=torch.cuda.max_memory_reserved())))
if __name__=='__main__':
    if sys.argv[1:]==['plan']:
        table,sel,meta=plan()
        print('A700 F_A H600 images / K windows',len(table),len(sel))
    else:run()
