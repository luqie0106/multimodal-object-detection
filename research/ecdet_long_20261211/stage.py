#!/usr/bin/env python3
"""Idempotent execution of prepared ECDet stages; no model/config selection."""
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path('/home/luqie/projects/mmd')
HIST=ROOT/'runs/research/ecdet_x_migration_20261209'
SOURCE=HIST/'source-guarded-04/ecdetseg'
HERE=Path(__file__).resolve().parent
PYTHON=ROOT/'.r45-envs/ltdetr/bin/python'
CPU=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','export','pool','record']);p.add_argument('--run',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--resume',action='store_true');p.add_argument('--admission-batches',type=int);a=p.parse_args();r=a.run
    if a.stage=='train':
        if (r/'final.pth').exists():
            if json.loads((r/'run_receipt.json').read_text()).get('status') == 'passed': return 0
            raise RuntimeError('final exists without successful training receipt; inspect before retry')
        argv=[str(PYTHON),'-B',str(HERE/'train_formal.py'),'--source-root',str(SOURCE),'--source-patch-receipt',str(SOURCE.parent/'prepare_source_receipt.json'),'--config',str(a.config),'--pretrained-checkpoint',str(HIST/'ecdet_x_o3652coco.pth'),'--output-dir',str(r),'--repo-root',str(ROOT),'--amp-dtype','bfloat16','--skip-final-export']
        if a.resume:
            if (r/'last.pth').exists(): argv+=['--resume',str(r/'last.pth')]
            elif r.exists(): raise RuntimeError('no epoch-boundary checkpoint: manual recovery required')
        if a.admission_batches: argv+=['--admission-stop-after-batches',str(a.admission_batches)]
        return subprocess.call(argv,env=os.environ,pass_fds=(int(os.environ['MMD_GPU_LOCK_FD']),) if 'MMD_GPU_LOCK_FD' in os.environ else ())
    if a.stage=='export':
        score=r/'final_export/final_ema_h600_score.json'
        if score.exists() and json.loads(score.read_text()).get('status')=='scored': return 0
        sys.path.insert(0,str(SOURCE));sys.path.insert(0,str(ROOT))
        import torch
        from engine.core import YAMLConfig
        from engine.solver import TASKS
        from train_admission import acquire_gpu_lock,seed_all
        from export_final_h600 import run_export
        fd,_=acquire_gpu_lock()
        try:
            seed_all(46,torch);torch.set_autocast_dtype('cuda',torch.bfloat16)
            cfg=YAMLConfig(str(a.config),device='cuda',resume=str(r/'final.pth'),output_dir=str(r),tuning=None)
            cfg.yaml_cfg['scaler']['enabled']=False
            solver=TASKS[cfg.yaml_cfg['task']](cfg);solver.eval()
            run_export(solver.ema.module,solver.postprocessor,solver.val_dataloader,Path(cfg.yaml_cfg['val_dataloader']['dataset']['ann_file']),r/'final_export',torch=torch,repo_root=ROOT)
        finally: os.close(fd)
        return 0
    if a.stage=='pool':
        if (r/'fixed_pool/complete.json').exists(): return 0
        return subprocess.call([str(CPU),'-B',str(HERE/'fixed_pool.py'),'--root',str(ROOT),'--out',str(r/'fixed_pool'),'--input-run',str(r),'--workers','2'])
    if a.stage=='record':
        score=json.loads((r/'final_export/final_ema_h600_score.json').read_text())
        pool=json.loads((r/'fixed_pool/complete.json').read_text())
        receipt={'status':'complete','training':str(r/'run_receipt.json'),'final':str(r/'final.pth'),'best':str(r/'best.pth'),'single_model':score['primary_metrics_nms70_top100'],'fixed_pool':pool,'test1000_read':False,'scientific_negative_is_success':True}
        tmp=r/'complete.tmp';tmp.write_text(json.dumps(receipt,indent=2)+'\n');tmp.replace(r/'complete.json')
        return 0

if __name__=='__main__': raise SystemExit(main())
