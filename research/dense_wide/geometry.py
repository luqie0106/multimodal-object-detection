"""W H×W=960×1728, paired Dense1400 geometry. No import-time torch/CUDA work."""
import hashlib
from pathlib import Path

HW=(960,1728)
STRIDES=(8,16,32)
GRIDS=tuple((HW[0]//s,HW[1]//s) for s in STRIDES)
COUNT=sum(r*c for r,c in GRIDS)
SPATIAL_KEYS={'decoder.anchors','decoder.valid_mask'}
POSITION_SOURCE_SHA='599a58b1624c8a8a3cdae78fcec464ff7024110b06a37dfa71086323c3d742c4'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()

def exact(p,h):
    assert sha(p)==h,'asset identity changed: '+str(p)
    return Path(p)

def position(w,h,embed_dim=256,temperature=10000.):
    """Keep the square checkpoint's channel order, but enumerate actual feature rows."""
    import torch
    assert embed_dim%4==0 and w>0 and h>0
    y,x=torch.meshgrid(torch.arange(int(h),dtype=torch.float32),
                       torch.arange(int(w),dtype=torch.float32),indexing='ij')
    omega=1./(temperature**(torch.arange(embed_dim//4,dtype=torch.float32)/(embed_dim//4)))
    r=y.flatten()[...,None]@omega[None]
    c=x.flatten()[...,None]@omega[None]
    return torch.concat([r.sin(),r.cos(),c.sin(),c.cos()],dim=1)[None,:,:]

def install_encoder(encoder,source):
    exact(source,POSITION_SOURCE_SHA)
    encoder.build_2d_sincos_position_embedding=staticmethod(position)
    return encoder

def update_config(base,historical_config_pair):
    # Keep the true 1280-clock transforms, seed/collator assumptions and loss policy.
    z=historical_config_pair(base)[1280]
    for key in ('train_dataloader','val_dataloader'):
        dl=z[key];t=dl['dataset']['transforms']
        rs=[a for a in t['ops'] if a['type']=='Resize']
        assert len(rs)==1 and tuple(rs[0]['size'])==(1280,1280)
        assert not any(x['type'] in ('Mosaic','Pad','PadToSize','LetterBox') for x in t['ops'])
        rs[0]['size']=HW
        assert dl['total_batch_size']==1 and dl['num_workers']==1 and t['mosaic_prob']==0
        if key=='train_dataloader':assert dl['collate_fn']['mixup_prob']==0
    z['eval_spatial_size']=list(HW)
    return z

def verify_layout(model):
    enc=model.encoder;dec=model.decoder
    assert tuple(enc.eval_spatial_size)==tuple(dec.eval_spatial_size)==HW
    assert tuple(enc.feat_strides)==tuple(dec.feat_strides)==STRIDES
    assert enc.use_encoder_idx==[2] and enc.num_encoder_layers==1
    assert tuple(enc.pos_embed2.shape)==(1,GRIDS[-1][0]*GRIDS[-1][1],enc.hidden_dim)
    assert tuple(dec.anchors.shape)==(1,COUNT,4) and tuple(dec.valid_mask.shape)==(1,COUNT,1)
    assert 'encoder.pos_embed2' not in model.state_dict()

def preload(ema,target):
    native={k:v for k,v in ema.items() if not k.startswith('dense_aux.')}
    assert len(native)<len(ema) and native.keys()==target.keys()
    assert SPATIAL_KEYS<=set(native)
    for k in SPATIAL_KEYS:
        assert native[k].shape[-2]==21504 and target[k].shape[-2]==COUNT
    for k in set(target)-SPATIAL_KEYS:
        assert (native[k].shape,native[k].dtype)==(target[k].shape,target[k].dtype),k
    return {k:target[k] if k in SPATIAL_KEYS else v for k,v in native.items()}

def verify_batch(x,targets):
    assert tuple(x.shape)==(1,3,*HW) and len(targets)==1,'wrong runtime rectangular canvas after collate'

def decoded(torch,model,post,x,original_wh,device):
    assert tuple(x.shape)==(1,3,*HW)
    iw,ih=map(int,original_wh)
    assert iw>0 and ih>0
    with torch.autocast(device,dtype=torch.bfloat16,enabled=device=='cuda'):
        z=model(x.to(device))
    logits=z['pred_logits'].float();boxes=z['pred_boxes'].float()
    assert logits.shape==(1,300,12) and boxes.shape==(1,300,4)
    assert torch.isfinite(logits).all() and torch.isfinite(boxes).all()
    target=torch.tensor([[iw,ih]],dtype=torch.float32,device=device)
    out=post(dict(pred_logits=logits,pred_boxes=boxes),target)[0]
    # Genuine original target W,H order and scaler equivalence, never rect canvas size.
    idx=logits.sigmoid().flatten(1).topk(300,dim=1).indices[0]//12
    b=boxes[0,idx]; corners=torch.cat((b[:,:2]-b[:,2:]/2,b[:,:2]+b[:,2:]/2),dim=1)
    torch.testing.assert_close(out['boxes']/target.repeat(1,2),corners,atol=2e-6,rtol=2e-6)
    return out
