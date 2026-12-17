"""Single original-coordinate decoder memory. No detector/trainer patch.
Clean features produce reference boxes and queries before this module is used.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def pullback(zoom,axes_per_image):
    # Grid coordinates in the clean P3 chart look up locations in the zoomed chart.
    # Normalized cell centers, not endpoints, under align_corners=False.
    _,_,h,w = zoom.shape
    grids = []
    for xy in axes_per_image:
        uv = []
        for f,n in zip(xy,(w,h)):
            L = len(f)-1
            p = (np.arange(n)+.5)*L/n
            uv.append(2*np.interp(p,np.arange(L+1),f)/L-1)
        grids.append(np.stack(np.meshgrid(*uv),-1))
    grid = torch.as_tensor(np.stack(grids),device=zoom.device,dtype=torch.float32)
    return F.grid_sample(zoom.float(),grid,align_corners=False,padding_mode='border').to(zoom.dtype)


class Transport(nn.Module):
    def __init__(self,channels=256,rank=16):
        super().__init__()
        self.read = nn.Conv2d(channels,rank,1,bias=False)
        self.gate = nn.Conv2d(channels,rank,1)
        self.write = nn.Conv2d(rank,channels,1,bias=False)
        nn.init.zeros_(self.write.weight)

    def forward(self,clean,zoom,axes_per_image):
        # Exact identity at initialization. A constant zero residual always stays zero.
        diff = pullback(zoom,axes_per_image)-clean
        return clean+self.write(torch.sigmoid(self.gate(clean))*self.read(diff))

