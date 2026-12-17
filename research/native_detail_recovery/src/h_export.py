"""Same native frozen export interface as G-C, label-free H600 manifest."""
from export import *
def run(arm):
    import quality as q
    t0=now()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(PEAK/torch.cuda.get_device_properties(0).total_memory)
    assert sha(FA/'src/quality.py')==READER
    meta=ROOT/'runs/research/mature-replay-20261217a/stage2-recovery/secondary/H600-images.json'
    assert sha(meta)=='a8e4ba669ba7652e4266ca7851c516b2501b9bc043103d40a72165f447c9a09c'
    md=read(meta);assert not md['annotations']
    frames={i['id']:i for i in md['images']}
    assert len(frames)==600
    assert not ({Path(i['file_name']).stem for i in frames.values()} & {Path(i['file_name']).stem for i in read(FA/'A.json')['images']})
    cfg=q.cfg(); model=cfg.model
    dest=JOB/arm
    checkpoint=sha(dest/'final.pth')
    assert checkpoint==read(dest/'native.json')['checkpoint_sha']==read(dest/'train.json')['final_checkpoint_sha']
    ck=torch.load(dest/'final.pth',map_location='cpu',weights_only=False)
    assert ck['updates']==ck['ema']['updates']==700
    model.load_state_dict(ck['ema']['module'],strict=True);del ck
    model.requires_grad_(False).eval().cuda()
    post=cfg.postprocessor.eval().cuda()
    ds=cfg.yaml_cfg['val_dataloader']['dataset']
    ds.update(ann_file=str(meta))
    loader=cfg.val_dataloader
    assert set(loader.dataset.ids)==set(frames) and len(loader)==600
    rows={}
    with torch.inference_mode():
        for n,(x,tt) in enumerate(loader,1):
            fr=frames[int(tt[0]['image_id'].item())];name=Path(fr['file_name']).stem
            w,h=fr['width'],fr['height']
            assert tuple(tt[0]['orig_size'].tolist())==(w,h) and tuple(x.shape)==(1,3,1024,1024)
            with torch.autocast('cuda',dtype=torch.bfloat16): pred=model(x.cuda())
            rows[name]=post_rows(pred,post,w,h,q.native_to_rows,n<=32)[0].tolist()
            assert torch.cuda.max_memory_reserved()<=PEAK
            if n%100==0:print('H600',arm,n,now()-t0,flush=True)
    assert len(rows)==600
    with gzip.open(dest/'h600.json.gz','xt',compresslevel=1) as z:json.dump(rows,z,allow_nan=False,separators=(',',':'))
    write(dest/'h600.json',dict(arm=arm,images=600,rows=sum(map(len,rows.values())),checkpoint=checkpoint,
        raw=sha(dest/'h600.json.gz'),metadata=sha(meta),reserved=torch.cuda.max_memory_reserved(),seconds=now()-t0))
if __name__=='__main__':run(sys.argv[1])
