"""Can the discarded COCO regression bank operate on Swin-B E10 RoI features?
Train-only CPU diagnostic, same 24 frames selected by hash before reading errors.
Identity vs per-RoI permutation vs native-only affine, held out by training scene.
"""
import os, sys, time, resource, json, hashlib, subprocess
from pathlib import Path

D=Path(__file__).resolve().parents[1]
ROOT=Path.home()/'projects/mmd'
RUN=ROOT/'runs/research'
B=RUN/'astra-codetr-swinb-last-stage-10e-dual-20261218a'
FROZEN=RUN/'astra-codetr-swinb-frozen-20261218a'
assert os.getenv('CUDA_VISIBLE_DEVICES')=='' and Path.cwd()==ROOT
assert subprocess.check_output(['findmnt','-T',str(D),'-no','SOURCE'],text=True).strip()=='/dev/nvme0n1p3[/MMD-Astra-Q-20261221]'
os.environ.update(GIT_OPTIONAL_LOCKS='0',MPLCONFIGDIR=str(D/'tmp'),TORCH_HOME=str(D/'tmp'),
                  XDG_CACHE_HOME=str(D/'tmp'))
sys.path[:0]=[str(B/'code'),str(FROZEN/'tx-pure')]
import torch
import torch.nn.functional as fn
import torchvision
import route_b as rb
import formal_transfer as tr

P=D/'out/swin'
E10=B/'fit/final-native.pth'
OFF=FROZEN/'input/official.pth'
SHA='8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc'
KEY='roi_head.0.bbox_head.fc_reg.'
torch.set_num_threads(1)
rb.cv2.setNumThreads(1)
rb.seed_everywhere()


def donor():
    original=rb.read_state(OFF)
    return original[KEY+'weight'].clone(),original[KEY+'bias'].clone()


@torch.no_grad()
def materialize():
    tic=time.monotonic()
    P.mkdir(exist_ok=True)
    assert rb.sha(E10)==SHA
    w,b=donor()
    model,_,_=rb.build(FROZEN/'upstream',OFF)
    state=torch.load(E10,weights_only=True,map_location='cpu',mmap=True)
    model.load_state_dict(state,strict=True)
    del state
    model.requires_grad_(False).eval()
    roi=model.roi_head[0]
    head=roi.bbox_head
    print('heads',w.shape,head.fc_reg.weight.shape)
    assert w.shape==(320,head.fc_reg.in_features) and head.fc_reg.out_features==48
    rows,labels=tr.legal_rows()
    groups=ROOT/'runs/val/mmd-r4a-scene-reviewed.json'
    assert rb.sha(groups)=='2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'
    scenes=json.loads(groups.read_bytes())['scene_groups']
    picked={}
    for row in sorted(rows,key=lambda r:hashlib.sha256(('G46'+r['file_name']).encode()).digest()):
        picked.setdefault(scenes[Path(row['file_name']).stem],row)
    docs=list(picked.items())[:24]
    for i,(scene,row) in enumerate(docs):
        path=P/f'{i}.pt'
        if path.exists():
            continue
        x,meta,gt,y=tr.pack_rgb(tr.read_rgb(row,tr.RGB),labels[row['id']])
        feats=model.query_head(model.extract_feat(x),[meta])[-1]
        p=model.rpn_head.simple_test_rpn(feats,[meta])[0][:256,:4].float()
        overlap,owner=torchvision.ops.box_iou(p,gt).max(1)
        rois=torch.cat([torch.zeros(len(p),1),p],1)
        hidden=[]
        hook=head.fc_reg.register_forward_pre_hook(lambda m,a:hidden.append(a[0].detach()))
        try:
            out=roi._bbox_forward(list(feats),rois)
        finally:
            hook.remove()
        h,=hidden
        assert torch.isfinite(h).all()
        delta=out['bbox_pred'].reshape(-1,12,4)
        expert=fn.linear(h,w,b).reshape(-1,80,4)
        assert torch.isfinite(expert).all() and torch.isfinite(delta).all()
        cat=y[owner]
        target=head.bbox_coder.encode(p,gt[owner])
        selected=delta[torch.arange(len(p)),cat]
        dec=head.bbox_coder.decode(p,selected,max_shape=meta['img_shape'])
        torch.save(dict(scene=scene,proposal=p,owner=owner,gt=gt,cat=cat,overlap=overlap,logits=out['cls_score'],
                        expert=expert,delta=delta,target=target,decoded=dec,stem=Path(row['file_name']).stem),path)
        print('real',i+1,len(p),len(gt),int((overlap>=.5).sum()),time.monotonic()-tic,resource.getrusage(0).ru_maxrss,flush=True)
    stats=dict(frames=len(docs),official=rb.WEIGHT_SHA,e10=SHA,elapsed=time.monotonic()-tic,
               rss_kib=resource.getrusage(0).ru_maxrss,cuda=torch.cuda.is_initialized(),
               source={p.name:rb.sha(p) for p in (B/'code/route_b.py',B/'code/formal_transfer.py',B/'code/ops.py')})
    (P/'extract.json').write_text(json.dumps(stats))


def evaluate():
    stats=json.loads((P/'extract.json').read_bytes())
    samples=[torch.load(P/f'{i}.pt',weights_only=True) for i in range(24)]
    assert len({r['scene'] for r in samples})==24
    groups=[]
    for i,r in enumerate(samples):
        ids=torch.where(r['overlap']>=.5)[0]
        e=r['expert'][ids].double()
        u=e-e.mean(1,keepdim=True)
        order=torch.rand(len(e),80,generator=torch.Generator().manual_seed(46+i)).argsort(1)
        delta=r['delta'][ids,r['cat'][ids]].double()
        groups.append(dict(x=delta,y=r['target'][ids].double(),T=u,
                           S=u.gather(1,order[...,None].expand_as(u)),fold=torch.full((len(ids),),i%2)))
    v={k:torch.cat([g[k] for g in groups]) for k in groups[0]}
    assert len(v['x'])>0
    diff=v['y']-v['x']
    report=[]
    for test in (0,1):
        train=v['fold']!=test
        a=dict(fold=test,fit_rows=int(train.sum()),held_rows=int((~train).sum()),
               native_mae=float(diff[~train].abs().mean()))
        for k in ('B','S','T'):
            z=torch.stack([torch.ones_like(v['x']),v['x']],1)
            if k!='B':
                z=torch.cat([z,v[k]],1)
            pred=[]
            for j in range(4):
                x=z[:,:,j]
                xt=x[train]
                # Unit intercept, encoded channel scale. Fixed ridge, no tuning.
                w=torch.linalg.solve(xt.T@xt+torch.eye(xt.size(1),dtype=x.dtype),xt.T@diff[train,j])
                pred.append(x[~train]@w)
            err=torch.stack(pred,1)-diff[~train]
            a[k+'_mae']=float(err.abs().mean())
        report.append(a)
    stats.update(results=report,gt=sum(len(r['gt']) for r in samples),
                 proposals=sum(len(r['proposal']) for r in samples),positive=len(diff),
                 expert_spread=float(v['T'].square().mean().sqrt()),reader_pid=os.getpid(),
                 input_digests=[rb.sha(P/f'{i}.pt') for i in range(24)])
    print(report)
    with (P/'result.json').open('x') as f:json.dump(stats,f,allow_nan=False)


if __name__=='__main__':
    if sys.argv[1]=='extract':
        materialize()
    else:
        evaluate()
