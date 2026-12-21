"""CPU pilot only: train new center readouts on real frozen FPN and DINOv2 features."""
from points import HERE, RUN, DATA, train, labels, cv2, np, resource, time, json, hashlib
import copy
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
from torchvision.ops import box_convert, box_iou

arms=['fpn','shift','aligned']
donor=RUN/'astra-profile-cpu-20261221a/73cbd019.pth'
shape=(72,128)


class Localize(nn.Module):
    def __init__(self):
        super().__init__()
        self.fpn=nn.ModuleList([nn.Sequential(nn.Conv2d(256,24,1),nn.GroupNorm(4,24)) for _ in range(3)])
        self.dino=nn.Sequential(nn.Conv2d(384,32,1),nn.GroupNorm(4,32))
        self.body=nn.Sequential(nn.Conv2d(104,80,3,padding=1),nn.GroupNorm(8,80),nn.GELU(),
            nn.Conv2d(80,80,3,padding=1),nn.GroupNorm(8,80),nn.GELU(),
            nn.Conv2d(80,4*16,1),nn.PixelShuffle(2))
        with torch.no_grad():
            self.body[-2].bias.view(16,4)[:12].fill_(-5)

    def forward(self,features,tokens,mode):
        spatial=[p(f) for p,f in zip(self.fpn,features,strict=True)]
        u=self.dino(tokens)
        if mode=='fpn':
            u=u*0
        elif mode=='shift':
            u=u.roll(u.shape[-1]//2,-1)
        else:
            assert mode=='aligned'
        joined=torch.cat([F.interpolate(a,size=shape,mode='bilinear',align_corners=False)
                          for a in spatial+[u]],1)
        return self.body(joined).permute(0,2,3,1)

    @staticmethod
    def loss(out,truth):
        logit=out[:,:,:,:12].float()
        h=torch.zeros_like(logit)
        pts=[]
        for i,g in enumerate(truth):
            box=g[:,1:]*out.new_tensor([256,144,256,144])
            xy=box[:,:2].long()
            x,y=xy[:,0].clamp(0,255),xy[:,1].clamp(0,143)
            h[i,y,x,g[:,0].long()]=1.
            z=out[i,y,x,12:].float()
            offset=box[:,:2]-torch.stack([x,y],1)-.5
            target=torch.cat([offset,torch.log(box[:,2:]/16)],1)
            pts.append(F.smooth_l1_loss(z,target.float(),beta=.1,reduction='none'))
        p=logit.sigmoid()
        loc=torch.cat(pts)
        focal=(F.softplus(logit)*(1-h)*p.square()+F.softplus(-logit)*h*(1-p).square()).sum()/len(loc)
        return focal+loc[:,:2].mean()+loc[:,2:].mean()

    @staticmethod
    def decode(out):
        p=out[:,:,:,:12].float().permute(0,3,1,2).sigmoid()
        peak=p*(p==F.max_pool2d(p,3,1,1))
        sc,j=peak.flatten(1).topk(300)
        cat=j//(144*256)
        y=(j//256)%144
        x=j%256
        z=out[torch.arange(len(out))[:,None],y,x,12:].float()
        scale=z.new_tensor([256,144])
        xy=(torch.stack([x,y],-1)+.5+z[:,:,:2])/scale
        wh=(z[:,:,2:].exp()*16)/scale
        assert torch.isfinite(xy).all() and torch.isfinite(wh).all()
        valid=(xy>=0).all(-1)&(xy<=1).all(-1)&(sc>=.001)
        return [torch.cat([cat[i,:,None],xy[i],wh[i].clamp(max=1),sc[i,:,None]],1)[v]
                for i,v in enumerate(valid)]


@torch.no_grad()
def features(model,files):
    imgs=[]
    for p in files:
        bgr=cv2.imread(str(DATA/'visible'/p.name))
        imgs.append(torch.from_numpy(bgr[:,:,::-1].copy()).permute(2,0,1).float()/255.)
    batch,_=model.transform(imgs)
    assert all(s==(576,1024) for s in batch.image_sizes)
    f=model.backbone(batch.tensors)
    views=(F.avg_pool2d(f['0'],2),f['1'],f['2'])
    # Only a diagnostic here. No proposal coordinates enter the new detector.
    prop,_=model.rpn(batch,f)
    return views,prop


def run():
    torch.set_num_threads(1)
    torch.manual_seed(46)
    assert hashlib.sha256(donor.read_bytes()).hexdigest()=='73cbd0190fcbe3ba339921fbce2c3a0b6bb9126c9a133c85e43a2a8e060a109e'
    m=maskrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,min_size=800,max_size=1024,
                              rpn_post_nms_top_n_test=256)
    state=torch.load(donor,map_location='cpu',weights_only=True)
    m.load_state_dict(state,strict=True)
    m.requires_grad_(False).eval()
    info=dict(states=len(state),images=20)
    del state
    with np.load(HERE/'patch-0.npz') as a:
        assert a['stems'].tolist()==[p.stem for p in train[:20]]
        tokens=F.layer_norm(torch.from_numpy(a['x']).float(),(384,)).permute(0,3,1,2)
    torch.manual_seed(46)
    z=Localize()
    heads=nn.ModuleDict({k:copy.deepcopy(z) for k in arms})
    opt=torch.optim.AdamW(heads.parameters(),lr=.001,weight_decay=.01)
    sample=[]
    for start in range(0,20,2):
        files=train[start:start+2]
        gt=[torch.tensor([[b.category,*b.xywh] for b in labels(p)]).reshape(-1,5) for p in files]
        f,props=features(m,files)
        for g,p in zip(gt,props,strict=True):
            truth=box_convert(g[:,1:]*torch.tensor([1024,576,1024,576]),'cxcywh','xyxy')
            sample.extend(zip(g[:,0].tolist(),box_iou(truth,p).amax(1).tolist()))
        if start:
            continue
        record={}
        out=[heads[k](f,tokens[:2],k) for k in arms]
        info['initial_aligned_minus_shift_rms']=(out[2]-out[1]).square().mean().sqrt().item()
        for k,y in zip(arms,out,strict=True):
            loss=heads[k].loss(y,gt)
            assert torch.isfinite(loss)
            loss.backward()
            norm=nn.utils.clip_grad_norm_(heads[k].parameters(),5.,error_if_nonfinite=True)
            record[k]=dict(loss=loss.item(),grad=norm.item(),semantic_grad=heads[k].dino[0].weight.grad.norm().item())
        opt.step()
        with torch.no_grad():
            for k in arms:
                h=heads[k]
                update=(h.body[-2].weight-z.body[-2].weight).norm().item()
                assert update>0 and all(torch.isfinite(p).all() for p in h.parameters())
                pred=h.decode(h(f,tokens[:2],k))
                record[k].update(update=update,rows=list(map(len,pred)))
        assert record['fpn']['semantic_grad']==0 and min(record[k]['semantic_grad'] for k in arms[1:])>0
        info['first_pair']=record
        info['head_parameters']=sum(p.numel() for p in z.parameters())
    for key,idx in [('all',None),('light',8),('person',0),('animal',2),('car',6)]:
        u=np.asarray([i for c,i in sample if idx is None or c==idx])
        info[key]=[len(u),int((u>=.5).sum()),int((u>=.75).sum())]
    info.update(cpu_s=time.process_time(),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(info)
    (HERE/'pilot.json').write_text(json.dumps(info,indent=1)+'\n')

if __name__=='__main__':
    run()
