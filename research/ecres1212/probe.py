"""H600 only. Reuse the Final50 loader, native exporter and scorer."""
import os,sys,json,time
from pathlib import Path
start=time.monotonic()
os.fstat(int(os.environ['MMD_GPU_LOCK_FD']))
root=Path.cwd()
run=Path(__file__).resolve().parent
arm=sys.argv[1]
h,w={'ec1152':(1152,1152),'ec1280':(1280,1280),'ecRect':(768,1344)}[arm]
out=run/arm
out.mkdir(exist_ok=True)
p=root/'runs/research/ecdet_x_migration_20261209'
sys.path[:0]=[str(p/'source-guarded-04/ecdetseg'),str(p/'formal-scripts-07'),str(root)]
import torch
from engine.core import YAMLConfig
from export_final_h600 import run_export
torch.set_num_threads(2)
cfg=YAMLConfig(str(p/'config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml'),device='cuda',output_dir=str(out),resume=None,tuning=None)
ds=cfg.yaml_cfg['val_dataloader']['dataset']
resize=next(op for op in ds['transforms']['ops'] if op['type']=='Resize')
resize['size']=cfg.yaml_cfg['eval_spatial_size']=[h,w]
model=cfg.model
if h!=w:
    from research.spatial_rect import cpu_admission as rect
    rect.torch=torch
    rect.install_rect_position_extension(model.encoder)
    model.encoder._reset_parameters()
ck=torch.load(p/'formal-final-20261209a/final.pth',weights_only=False,map_location='cpu')
assert ck['last_epoch']==49 and ck['ema']['updates']==35000
state=ck['ema']['module']
del ck
for k in ('anchors','valid_mask'):state['decoder.'+k]=getattr(model.decoder,k)
model.load_state_dict(state,strict=True)
del state
n=sum(h//s*(w//s) for s in [8,16,32])
assert model.decoder.anchors.shape[1]==n
def checked(loader):
    for x,y in loader:
        if list(x.shape)!=[1,3,h,w]:raise ValueError(x.shape)
        yield x,y
r=run_export(model.cuda().eval(),cfg.postprocessor.cuda(),checked(cfg.val_dataloader),Path(ds['ann_file']),out,torch=torch,repo_root=root)
summary=dict(arm=arm,hw=[h,w],anchors=n,images=r['images'],seconds=time.monotonic()-start,forward_seconds=r['inference_seconds'],
             peak_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20,
             raw_sha256=r['raw_sha256'],nms_sha256=r['nms_sha256'],ap=r['primary_metrics_nms70_top100']['mAP50-95']*100)
(out/'export.json').write_text(json.dumps(summary,indent=1))
print(summary)
