"""CPU host mirror must match direct exact AdamW after multiple updates."""
import torch
from fit import CPUStateAdamW
torch.set_num_threads(1)
torch.manual_seed(46)
a=torch.nn.Parameter(torch.randn(4,3))
b=torch.nn.Parameter(a.detach().clone())
ref=torch.optim.AdamW([a],lr=1e-4,weight_decay=1e-4,foreach=False,betas=(.9,.999))
mirror=CPUStateAdamW([([b],1e-4)],torch,1.)
for i in range(3):
    g=torch.randn_like(a)
    a.grad=g;b.grad=g
    ref.step();mirror.step()
    torch.testing.assert_close(a,b,atol=0,rtol=0)
assert mirror.state_bytes==100
assert not torch.cuda.is_initialized()
print('CPU mirror exact reference AdamW, 3 steps, FP32 full weights; no CUDA')
