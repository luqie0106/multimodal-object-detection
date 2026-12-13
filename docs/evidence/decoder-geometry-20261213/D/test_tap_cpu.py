"""Synthetic features only. Pinned native decoder and real EMA decoder parameters, no backbone."""
from pathlib import Path
import sys, json, types, importlib.util
import torch
from tap_c4 import observe
from research.rpsb.preflight import install_unused_evaluator_alias

torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.manual_seed(145)
out=Path(sys.argv[1]); install_unused_evaluator_alias(out)
base=Path('runs/incoming/r43-c4/train')
sys.path.insert(0,str(Path('runs/ops/r43-production/source/DEIM').resolve()))
for name in ('calflops','defusedxml'):
    if importlib.util.find_spec(name) is None:
        m=types.ModuleType(name)
        def unused(*a,**kw):raise RuntimeError('unused dependency invoked')
        if name=='calflops':m.calculate_flops=unused
        else:
            m.__path__=[];et=types.ModuleType(name+'.ElementTree');et.parse=unused;sys.modules[et.__name__]=et
        sys.modules[name]=m
import r12_deim_transforms
r12_deim_transforms.install()
from engine.deim.dfine_decoder import DFINETransformer
cfg=json.loads((base/'effective_config.yml').read_text())
head=DFINETransformer(**cfg['DFINETransformer'],num_classes=12,eval_spatial_size=[256,256]).eval()
ema=torch.load(base/'epoch100.pth',map_location='cpu',mmap=True,weights_only=False)['ema']['module']
# Only smoke-test spatial size differs; regenerate those two non-learned buffers for the small feature maps.
state={k: v if k in ('anchors','valid_mask') else ema['decoder.'+k] for k,v in head.state_dict().items()}
head.load_state_dict(state,strict=True)
del ema,state
with torch.inference_mode():
    f=[torch.randn(1,384,w,w) for w in (32,16,8)]
    raw=head(f); bank={}
    tapped=observe(head, lambda:head(f),'cpu',bank)
    assert all(torch.equal(raw[k],tapped[k]) for k in ('pred_logits','pred_boxes'))
    assert not torch.cuda.is_initialized()
    print('CPU synthetic feature parity PASS; no CUDA', {k:v.shape for k,v in bank.items()})
