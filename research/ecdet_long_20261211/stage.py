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
        dirs = {"real":"final_export", "zero":"zero_export", "shuffle":"shuffle_export"}
        pending = {mode: r/d for mode,d in dirs.items() if not (r/d/"final_ema_h600_score.json").is_file()}
        if not pending: return 0
        sys.path.insert(0,str(SOURCE));sys.path.insert(0,str(ROOT))
        import torch
        from engine.core import YAMLConfig
        from engine.solver import TASKS
        from train_admission import acquire_gpu_lock,seed_all
        from export_final_h600 import run_export
        from irx_data import configure, ir_stem
        fd,_=acquire_gpu_lock()
        try:
            seed_all(46,torch);torch.set_autocast_dtype('cuda',torch.bfloat16)
            cfg=YAMLConfig(str(a.config),device='cuda',resume=str(r/'final.pth'),output_dir=str(r),tuning=None)
            configure(cfg)
            ir_stem.install(cfg.model)
            solver=TASKS[cfg.yaml_cfg['task']](cfg);solver.eval()
            if solver.last_epoch!=49 or solver.ema.updates!=35000:
                raise RuntimeError("not a continuous Final50 EMA")
            ann=Path(cfg.yaml_cfg["val_dataloader"]["dataset"]["ann_file"])
            for mode, folder in pending.items():
                run_export(solver.ema.module,solver.postprocessor,solver.val_dataloader,ann,folder,
                           torch=torch,repo_root=ROOT,ir_mode=mode)
        finally: os.close(fd)
        return 0
    if a.stage=='pool':
        if (r/'fixed_pool/complete.json').exists(): return 0
        return subprocess.call([str(CPU),'-B',str(HERE/'fixed_pool.py'),'--root',str(ROOT),'--out',str(r/'fixed_pool'),'--input-run',str(r),'--workers','2'])
    if a.stage=='record':
        read = lambda p: json.loads(p.read_text())
        single={}
        for name, folder in (("real","final_export"),("zero","zero_export"),("shuffle","shuffle_export")):
            meta=read(r/folder/"final_ema_h600_score.json")
            assert meta["ir_mode"]==name and meta["images"]==600 and meta["ema_used"]
            metric=meta["primary_metrics_nms70_top100"]
            single[name]=dict(mAP=100*metric["mAP50-95"],AP50=100*metric["mAP50"],
                              AP75=100*metric["AP75"],AP90=100*metric["by_iou"]["0.90"],
                              AP95=100*metric["by_iou"]["0.95"],seconds=meta["inference_seconds"],
                              class_AP={c:100*v["AP50-95"] for c,v in metric["per_class"].items()})
        g0=read(r/"g0.json")
        assert g0["status"]=="pass"
        pool=read(r/"fixed_pool/complete.json")["pools"]
        delta={v:single["real"]["mAP"]-single[v]["mAP"] for v in ("zero","shuffle")}
        gates={"G1": min(delta.values())>=.5, "G2": single["real"]["mAP"]>=56.3518,
               "G3": all(v["mAP50-95"]>0 and v["AP50"]>=-.1 and v["light"]>0
                         for v in (pool[p]["delta_pp"] for p in ("P2E2","P13E2")))}
        train=read(r/"run_receipt.json")
        rows=[json.loads(row) for row in (r/"epoch_log.jsonl").read_text().splitlines()]
        receipt={"status":"complete","exit_code":0,"training":str(r/"run_receipt.json"),
                 "final":str(r/"final.pth"),"final_sha256":train["attempts"][-1]["final_checkpoint_sha256"],
                 "training_wall_s":sum(a["duration_seconds"] for a in train["attempts"]),
                 "peak_reserved_MiB":max(x["cuda_peak_reserved_bytes"] for x in rows)/2**20,
                 "ema_updates":rows[-1]["ema_updates_total"],"G0":g0,"gates":gates,
                 "verdict":"owner-review" if all(gates.values()) else "close",
                 "single_pct":single,"real_minus_control_pp":delta,"S0_fixed_pools":pool,
                 "test1000_read":False,"production_authorized":False,"Full50_started":False}
        tmp=r/"complete.tmp"
        tmp.write_text(json.dumps(receipt,indent=2)+"\n")
        tmp.replace(r/"complete.json")
        print(gates,receipt["verdict"])
        return 0

if __name__=='__main__': raise SystemExit(main())
