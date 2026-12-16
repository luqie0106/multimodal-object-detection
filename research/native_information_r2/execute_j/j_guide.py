"""J: original-image guides, local 3x3 descriptors, P3-only native BL reweight."""
from pathlib import Path
import numpy as np
from PIL import Image

ARMS=('F0','Rg','J','S','J-D','J-I')
MODS={'Rg':('R',),'J':('R','I','D'),'S':('R','I','D'),'J-D':('R','I'),'J-I':('R','D')}
SIDE=128
GUIDES=('R','I','D')


def named_pair(root, frame):
    """Bind only B image names; no directory scan, guessed extension, or pairing."""
    name=frame['file_name']
    if Path(name).name!=name:
        raise ValueError('B image identity must be the original basename')
    return (root/'infrared'/name, root/'depth'/name)


def check_orient(im, size):
    if im.size!=size or im.getexif().get(274,1)!=1:
        raise ValueError(f'nonmatching image size or unsupported orientation: {im.size}, expected {size}')


def read_depth(stream,size):
    """PNG IHDR—not Pillow's variable mode or maximum pixel value—decides depth format."""
    header=stream.read(26)
    stream.seek(0)
    with Image.open(stream) as im:
        check_orient(im,size)
        if im.format=='PNG' and (len(header)!=26 or header[:16]!=b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'):
            raise ValueError('malformed depth PNG header')
        if im.format!='PNG' or header[24:26]!=b'\x10\x00':
            return None,(f'PNG/{header[24]}/{header[25]}' if im.format=='PNG' else str(im.format))
        z=np.asarray(im)
        if z.shape!=size[::-1] or z.dtype.kind not in 'ui' or z.min(initial=0)<0 or z.max(initial=0)>65535:
            raise ValueError('16-bit grayscale PNG did not decode losslessly to integral specimen')
        # torch CUDA integer indexing is not guaranteed for uint16; int32 preserves all values.
        return z.astype(np.int32,copy=True),'PNG/16/0'


def read_guides(root,frame,rgb):
    size=(frame['width'],frame['height'])
    check_orient(rgb,size)
    ir,depth=named_pair(root,frame)
    with Image.open(ir) as i:
        check_orient(i,size)
        I=np.array(i.convert('RGB'),dtype=np.uint8,copy=True)
    with depth.open('rb') as stream:
        D,fmt=read_depth(stream,size)
    R=np.array(rgb.convert('RGB'),dtype=np.uint8,copy=True)
    return R,I,D,fmt


def desc(img, pix, offsets, depth=False):
    """GPU sparse exact median of a clipped 3×3 (positive samples only for depth)."""
    import torch
    h,w=img.shape[:2]
    a=pix[...,None,:]+offsets
    x,y=a.unbind(-1)
    within=(x>=0)&(x<w)&(y>=0)&(y<h)
    v=img[y.clamp(0,h-1),x.clamp(0,w-1)].float()
    mask=within if not depth else within&(v[...,0]>0)
    n=mask.sum(-1)
    lo=((n-1).clamp_min(0)//2)[...,None,None].expand(-1,1,v.shape[-1])
    hi=(n//2)[...,None,None].expand_as(lo)
    sv=v.masked_fill(~mask[...,None],float('inf')).sort(dim=-2).values
    med=(sv.gather(-2,lo)+sv.gather(-2,hi)).squeeze(-2)*.5
    if depth:
        valid=(n>0)&(2*n>=within.sum(-1))
        med=torch.where(valid[...,None],med,1.).log()
        return med,valid
    return med,None


def preference(target, neighbours, valid=None):
    d=(target[:,None,:]-neighbours).abs().mean(-1)
    hi=d.amax(-1,keepdim=True)
    span=hi-d.amin(-1,keepdim=True)
    keep=(span>0)
    if valid is not None:
        keep=keep&valid[:,None]
    return (hi-d)/span.masked_fill(~keep,1.)*keep


class ImageGuides:
    """One raw image triplet resident, one P3 centre cache, no dense feature expansion."""
    def __init__(self, packed, device):
        import torch
        R,I,D,fmt=packed
        self.format=fmt
        h,w=R.shape[:2]
        self.pixscale=torch.tensor([w,h],device=device,dtype=torch.float32)
        self.pixbounds=torch.tensor([w-1,h-1],device=device)
        self.offsets=torch.tensor([(x,y) for y in range(-1,2) for x in range(-1,2)],device=device)
        axis=(torch.arange(SIDE,device=device,dtype=torch.float32)+.5)/SIDE
        yy,xx=torch.meshgrid(axis,axis,indexing='ij')
        centers=self.pixel(torch.stack((xx,yy),-1).reshape(-1,2))
        self.mods={}
        for key,a in zip(GUIDES,(R,I,None if D is None else D[...,None])):
            if a is not None:
                image=torch.from_numpy(a).to(device)
                cache,ok=desc(image,centers,self.offsets,key=='D')
                self.mods[key]=(image,cache,ok)

    def pixel(self,xy):
        return (xy.float()*self.pixscale).floor().long().maximum(self.pixbounds*0).minimum(self.pixbounds)

    def weights(self, loc, arm):
        """Outputs [heads,Q,3,4]; candidate order TL,TR,BL,BR throughout."""
        import torch
        dims=loc.shape[:-1]
        u=loc.reshape(-1,2).float()
        f=u*SIDE-.5
        left=f.floor().long()
        delta=f-left
        x,y=left.unbind(-1)
        dx,dy=delta.unbind(-1)
        interior=(x>=0)&(x<SIDE-1)&(y>=0)&(y<SIDE-1)
        # Invalid corner IDs are used only in gathers whose results are masked off subsequently.
        xs=torch.stack((x,x+1,x,x+1),-1).clamp(0,SIDE-1)
        ys=torch.stack((y,y,y+1,y+1),-1).clamp(0,SIDE-1)
        idx=ys*SIDE+xs
        b=torch.stack(((1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy),-1)
        k=torch.ones_like(b)
        votes=torch.zeros((3,len(u)),dtype=torch.bool,device=u.device)
        if arm!='F0':
            xy=self.pixel(u)
            for m,key in enumerate(GUIDES):
                if key not in MODS[arm] or key not in self.mods:
                    continue
                raw,cache,ok=self.mods[key]
                target,tok=desc(raw,xy,self.offsets,depth=key=='D')
                valid=None if tok is None else tok & ok[idx].all(-1)
                a=preference(target,cache[idx],valid)
                votes[m]=interior if valid is None else interior & valid
                if arm=='S' and key!='R':
                    a=a.flip(-1)
                k=k+a*(1./3.)
        bp=b*k
        bp=bp/bp.sum(-1,keepdim=True)
        # Constant guidance, or equivalent reweighting, must preserve native rounding exactly.
        active=interior & (k.amax(-1)!=k.amin(-1)) & ((bp-b).abs().amax(-1)>0)
        return idx.reshape(*dims,4), b.reshape(*dims,4),bp.reshape(*dims,4),active.reshape(dims),votes

    def core(self,value,shapes,locations,weights,ns,arm,read_stats):
        """Pinned native aggregator, only P3 interior substituted for nontrivial guidance."""
        import torch
        import torch.nn.functional as F
        batch,heads,channels,_=value[0].shape
        if tuple(map(tuple,shapes))!=((128,128),(64,64),(32,32)) or tuple(ns)!=(3,6,3):
            raise ValueError('not pinned ECDet-X P3/P4/P5')
        if batch!=1 or heads!=8 or channels!=32 or locations.shape[1:]!=(300,8,12,2):
            raise ValueError('unexpected Q/H/point or format')
        q=locations.shape[1]
        grids=(2*locations-1).permute(0,2,1,3,4).flatten(0,1).split(ns,-2)
        loc=locations[0,:,:,:3].permute(1,0,2,3)
        vals=[]
        for i,(h,w) in enumerate(shapes):
            v=value[i].reshape(batch*heads,channels,h,w)
            a=F.grid_sample(v,grids[i],mode='bilinear',padding_mode='zeros',align_corners=False)
            if i==0:
                idx,b,bp,active,votes=self.weights(loc,arm)
                vh=value[i].reshape(heads,channels,SIDE*SIDE)
                # Only one [H,C,Q,3] corner temporary at a time; no H×W×C copy.
                # Native dtype is retained for border and all identity cases.
                bc=torch.zeros_like(a,dtype=torch.float32)
                for corner in range(4):
                    ids=idx[...,corner].flatten(1,2)[:,None,:].expand(-1,channels,-1)
                    bval=vh.gather(2,ids).reshape_as(a).float()
                    bc=bc+bval*bp[...,corner][:,None,:,:]
                out=torch.where(active[:,None,:,:],bc.to(a.dtype),a)
                if read_stats is not None:
                    read_stats.append(torch.stack((
                        active.sum().float(),(votes.sum(-1))[0].float(),votes.sum(-1)[1].float(),
                        votes.sum(-1)[2].float(),((bp-b).abs().sum(-1)*active).sum(),
                        (out.float()-a.float()).abs().mean(1).sum(),
                        ((out!=a).any(dim=1)).sum().float(),
                    )))
                a=out
            vals.append(a)
        wts=weights.permute(0,2,1,3).reshape(batch*heads,1,q,sum(ns))
        out=(torch.cat(vals,dim=-1)*wts).sum(-1).reshape(batch,heads*channels,q)
        return out.permute(0,2,1)
