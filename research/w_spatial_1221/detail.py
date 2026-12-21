"""A stride-4 read path inside the detector. Does not edit exported coordinates."""
import torch
from torch import nn
from torch.nn import functional as F


def profiles(feature, refs, fine):
    """[B,C,256,256] + [B,Q,4] -> [B,Q,4,8] outward feature jumps.
    Exact centre of cell 0 for the two pad1 stride2 convs: 0.5 input pixels.
    """
    f = feature.float()
    step = 4
    if not fine:
        # Matched origin, low pass then decimate every other cell.
        v = f.new_tensor([.25,.5,.25])
        filt = (v[:, None]*v[None,:]).expand(f.shape[1],1,3,3)
        f = F.conv2d(F.pad(f,(1,1,1,1),mode='replicate'),filt,stride=2,groups=f.shape[1])
        step = 8
    centres, size = (refs.detach().float()*1024).chunk(2,-1)
    normals = f.new_tensor([[-1,0],[0,-1],[1,0],[0,1]])
    tangents = 1-normals.abs()
    base = centres[:,:,None] + normals*size[:,:,None]/2
    # Parallel samples avoid the corners. Outward distance in input pixels.
    along = f.new_tensor([-.36,-.18,0,.18,.36])
    offset = torch.arange(-8,9,2,device=f.device,dtype=f.dtype)
    line = base[...,None,:] + tangents[:,None,:]*size[:,:,None,None,:]*along[:,None]
    grid = line[...,None,:] + normals[:,None,None,:]*offset[:,None]
    g = ((grid-.5)/step+.5)*(2/f.shape[-1])-1
    x = F.grid_sample(f,g.flatten(1,2).flatten(2,3),padding_mode='border',align_corners=False)
    x = x.view(len(f),f.shape[1],refs.shape[1],4,5,9)
    return x.diff(dim=-1).abs().mean((1,4))


class Detail(nn.Module):
    """A separate adapter with identity initialization. Train/checkpoint it separately."""
    def __init__(self, fine):
        super().__init__()
        self.fine = fine
        self.read = nn.Sequential(nn.LayerNorm(32), nn.Linear(32,64), nn.SiLU(), nn.Linear(64,256))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def attach(self, model):
        saved = []
        def capture(module, args, out):
            saved.append(out.detach())
        def inject(module, args):
            hidden, refs = args[:2]
            with torch.autocast(hidden.device.type,enabled=False):
                v = profiles(saved.pop(), refs.squeeze(2), self.fine)
                change = self.read(v.flatten(2)).to(hidden.dtype)
            return (hidden + change, *args[1:])
        return (model.backbone.backbone.stem.convs[1].register_forward_hook(capture),
                model.decoder.decoder.layers[-1].register_forward_pre_hook(inject))
