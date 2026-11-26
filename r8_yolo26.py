"""YOLO26s RGB controlled fine-tune lifecycle for the frozen MMD 1400/600 split."""
import argparse, csv, json, sys
from copy import deepcopy
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import perf_counter
from math import isclose

from e05_competition_eval import CLASSES
from make_results_zip import check_archive, write_archive
from multimodal_config import ROOT, TRAIN_PROJECT
from r4b_collect_candidates import digest, inputs, save_candidates
from train_bt import atomic_write, check_loss, disable_oom_retry, prepare_data, save_resumable_checkpoint, verify_split

SPLIT = ROOT / ".e02-split"
CONFIG = ROOT / "mmd_r8_yolo26.json"
WEIGHTS_DEFAULT = ROOT / "weights/pretrained/yolo26s.pt"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt"
FIT = {"epochs": 150, "imgsz": 1024, "batch": 4, "nbs": 16, "workers": 2, "optimizer": "AdamW",
       "lr0": 0.000625, "lrf": 0.01, "cos_lr": False, "warmup_epochs": 3.0, "warmup_momentum": 0.8,
       "warmup_bias_lr": 0.0, "momentum": 0.9, "amp": True, "deterministic": False, "mosaic": 1.0,
       "close_mosaic": 10, "rect": False, "val": False, "patience": 0, "seed": 0, "time": None,
       "plots": False, "save": True, "fraction": 1.0}
PREDICT = {"imgsz": 1024, "conf": 0.001, "iou": 0.70, "max_det": 1000, "batch": 1,
           "half": False, "rect": True, "end2end": False}


def validate_config():
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    expected = {"schema": "r8-yolo26s-controlled-finetune-v1",
                "initial_weights": "weights/pretrained/yolo26s.pt", "weights_source": WEIGHTS_URL,
                "fit": FIT, "selection": "last.pt at registered epoch 150; H600 validation diagnostic only"}
    if raw != expected:
        raise ValueError("mmd_r8_yolo26.json differs from the complete registered training contract")
    return sha_file(CONFIG)


def write_record(path, value):
    atomic_write(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def sha_file(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def verify_weights(args):
    p = args.weights.resolve(strict=True)
    actual = sha_file(p)
    if actual != args.weights_sha256:
        raise ValueError(f"Initial weights SHA-256 differs from pre-registered value: {actual}")
    return actual


def initialize(args):
    validate_config()
    verify_weights(args)
    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    layers = list(model.model.modules())
    heads = [m for m in layers if m.__class__.__name__ == "Detect"]
    if len(heads) != 1 or not heads[0].end2end or not hasattr(heads[0], "one2many"):
        raise ValueError("Expected YOLO26 end-to-end Detect head with one-to-many and one-to-one branches")
    if (len(model.names) != 80 or model.model.yaml.get("scale") != "s" or model.model.yaml.get("ch", 3) != 3
            or heads[0].reg_max != 1):
        raise ValueError("Expected RGB YOLO26s (scale=s, reg_max=1), 80-class pretrained weights")
    return model


def identity(args, run):
    config_sha = validate_config()
    verify_split(SPLIT)
    data = run / "data"
    counts = {n: len((data / f"{n}.txt").read_text().splitlines()) for n in ("train", "val")}
    if counts != {"train": 1400, "val": 600}: raise ValueError(f"Expected fixed 1400/600 split, got {counts}")
    return {"run": args.name, "planned_epochs": FIT["epochs"], "train_images": 1400, "validation_images": 600,
            "dataset": str(args.dataset.resolve(strict=True)), "initial_weights_sha256": verify_weights(args),
            "config_sha256": config_sha, "source_sha256": sha_file(__file__),
            "data_sha256": {n: sha_file(data / n) for n in ("data.yaml", "train.txt", "val.txt")}}


def inspect_checkpoint(args, run, *, complete=False, repair_log=False):
    import torch
    path = (run / "weights/last.pt").resolve(strict=True)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ident = identity(args, run); done = ckpt["r8_yolo26"]; epoch_count = ckpt["epoch"] + 1
    cfg = ckpt["train_args"]
    if done != ident or any(cfg.get(k) != v for k, v in FIT.items()) or Path(cfg["save_dir"]).resolve() != run or Path(cfg["data"]).resolve() != run / "data/data.yaml":
        raise ValueError("Checkpoint identity, data manifest, or registered training recipe differs")
    if epoch_count != FIT["epochs"] if complete else not 1 <= epoch_count < FIT["epochs"]:
        raise ValueError("Checkpoint epoch is outside expected complete/unfinished range")
    prog = ckpt.get("e2e_progress")
    validate_resume_state(ckpt, epoch_count, torch)
    lines = (run / "results.csv").read_bytes().splitlines(keepends=True)
    rows = list(csv.DictReader(line.decode("utf-8") for line in lines[:epoch_count+1]))
    if [int(r["epoch"]) for r in rows] != list(range(1, epoch_count+1)) or int(rows[-1]["r8/optimizer_updates"]) != ckpt["optimizer_updates"] or int(rows[-1]["r8/e2e_updates"]) != prog["updates"]:
        raise ValueError("CSV committed prefix does not match checkpoint state")
    elapsed = float(rows[-1]["time"])
    if not isfinite(elapsed) or elapsed < 0: raise ValueError("Invalid checkpoint elapsed time")
    if repair_log and len(lines) > epoch_count+1: atomic_write(run / "results.csv", b"".join(lines[:epoch_count+1]))
    return {**ident, "completed_epochs": epoch_count, "path": str(path), "checkpoint_sha256": sha_file(path),
            "updates": ckpt["updates"], "optimizer_updates": ckpt["optimizer_updates"], "elapsed_seconds": elapsed,
            "lrs": [g["lr"] for g in ckpt["optimizer"]["param_groups"]], "e2e_progress": prog}


def e2e_progress_at(updates, epochs=FIT["epochs"]):
    o2m = max(1 - updates / max(epochs - 1, 1), 0) * (0.8 - 0.1) + 0.1
    return {"updates": updates, "o2m": o2m, "o2o": 1.0 - o2m}


def restore_e2e_progress(criterion, progress, next_epoch):
    expected = e2e_progress_at(next_epoch)
    if (progress.get("updates") != next_epoch
            or not isclose(float(progress.get("o2m", -1)), expected["o2m"], abs_tol=1e-10)
            or not isclose(float(progress.get("o2o", -1)), expected["o2o"], abs_tol=1e-10)):
        raise ValueError("E2ELoss progressive state does not match the next epoch")
    criterion.updates, criterion.o2m, criterion.o2o = progress["updates"], progress["o2m"], progress["o2o"]


def attach_e2e_criterion(model, saved_progress, next_epoch):
    """Create the E2ELoss once, at the end of Trainer._setup_train.

    Ultralytics only creates ``model.criterion`` lazily inside the first ``model.loss()`` call, which is after
    ``_setup_train``; before that the attribute does not exist. The EMA copy is made inside ``_setup_train`` and
    must not carry a criterion, so a pre-existing one is a lifecycle violation rather than something to reuse.
    """
    if hasattr(model, "criterion"):
        raise RuntimeError("Model already has a criterion before R8 initialization")
    criterion = model.init_criterion()
    if saved_progress is not None:
        restore_e2e_progress(criterion, saved_progress, next_epoch)
    if criterion.updates != next_epoch:
        raise RuntimeError("E2ELoss progressive state does not match the next training epoch")
    model.criterion = criterion
    return criterion


def validate_resume_state(ckpt, completed, torch):
    ema_tensors = [t for t in ckpt["ema"].state_dict().values() if isinstance(t, torch.Tensor)]
    optimizer_state = ckpt["optimizer"].get("state", {})
    moment_tensors = [t for state in optimizer_state.values() for t in state.values() if isinstance(t, torch.Tensor)]
    tensors = ema_tensors + moment_tensors
    if (not optimizer_state or not ckpt["optimizer"].get("param_groups") or not ckpt["scaler"]
            or not 0 < ckpt["optimizer_updates"] <= ckpt["updates"]
            or not moment_tensors
            or any(t.is_floating_point() and t.dtype != torch.float32 for t in tensors)
            or any(not torch.isfinite(t).all().item() for t in tensors if t.is_floating_point())):
        raise ValueError("Checkpoint optimizer/scaler/EMA state is incomplete, low precision, or non-finite")
    prog = ckpt.get("e2e_progress")
    expected = e2e_progress_at(completed)
    if (not prog or prog.get("updates") != completed
            or not isclose(float(prog.get("o2m", -1)), expected["o2m"], abs_tol=1e-10)
            or not isclose(float(prog.get("o2o", -1)), expected["o2o"], abs_tol=1e-10)):
        raise ValueError("YOLO26 E2ELoss progressive state is absent or inconsistent")


def fit(args, run):
    import torch
    from ultralytics import YOLO
    from ultralytics.engine import trainer as engine_trainer
    from ultralytics.models.yolo.detect import DetectionTrainer
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is unavailable")
    saved = inspect_checkpoint(args, run, repair_log=True) if args.resume else None
    if saved:
        model = YOLO(saved["path"]); ident = identity(args, run)
        if args.interrupt_after_epoch and args.interrupt_after_epoch <= saved["completed_epochs"]: raise ValueError("Recovery smoke must advance beyond saved epoch")
    else:
        model = initialize(args); run.mkdir(parents=True)
        prepare_data(run, args.dataset.resolve(strict=True), SPLIT, "rgb")
        ident = identity(args, run)
        write_record(run / "r8_yolo26_provenance.json", {**ident, "weights_url": WEIGHTS_URL,
            "pretraining": "Official YOLO26s COCO weights; official recipe states same-scale O365v1 initialization",
            "initial_checkpoint": {"version": model.ckpt.get("version"), "license": model.ckpt.get("license"),
                "training_data": str((model.ckpt.get("train_args") or {}).get("data")),
                "parent_model": str((model.ckpt.get("train_args") or {}).get("model"))},
            "fit": FIT, "recipe_status": "controlled fine-tune; not represented as official COCO recipe",
            "selection": "last.pt at registered epoch 150; H600 validation is diagnostic only"})

    class Trainer(DetectionTrainer):
        optimizer_updates = 0
        def _setup_train(self):
            super()._setup_train()
            lrs = [g["lr"] for g in self.optimizer.param_groups]
            if not self.scaler.is_enabled() or self.batch_size != 4 or self.epochs != 150 or self.args.time is not None:
                raise RuntimeError("AMP, batch, schedule mismatch")
            if saved:
                if (self.start_epoch != saved["completed_epochs"] or self.scheduler.last_epoch != self.start_epoch-1
                    or self.ema.updates != saved["updates"] or lrs != saved["lrs"] or not self.optimizer.state):
                    raise RuntimeError("Resume did not restore optimizer, scheduler, EMA, or start epoch")
                self.optimizer_updates = saved["optimizer_updates"]
                self.add_callback("on_train_start", lambda t: setattr(t, "train_time_start", t.train_time_start-saved["elapsed_seconds"]))
            attach_e2e_criterion(self.model, saved["e2e_progress"] if saved else None, self.start_epoch)
            self.optimizer.register_step_post_hook(lambda *_: setattr(self, "optimizer_updates", self.optimizer_updates+1))
        def save_metrics(self, metrics):
            super().save_metrics({**metrics, "r8/optimizer_updates": self.optimizer_updates,
                                  "r8/e2e_updates": self.model.criterion.updates})
        def save_model(self):
            c = self.model.criterion
            save_resumable_checkpoint(self, {"r8_yolo26": ident, "optimizer_updates": self.optimizer_updates,
                "e2e_progress": {"updates": c.updates, "o2m": c.o2m, "o2o": c.o2o}})
        def final_eval(self): pass

    model.add_callback("on_train_epoch_start", disable_oom_retry); model.add_callback("on_train_batch_end", check_loss)
    def epoch_end(t):
        print(f"R8 YOLO26 epoch={t.epoch+1}/150 wall={t.epoch_time:.1f}s "
              f"peak_reserved={torch.cuda.max_memory_reserved(t.device)/2**20:.0f} MiB", flush=True)
        if args.interrupt_after_epoch == t.epoch+1: raise SystemExit(75)
    model.add_callback("on_fit_epoch_end", epoch_end)
    for event in ("on_train_start", "on_train_batch_start", "on_val_batch_start"):
        model.add_callback(event, lambda _: _stop(args.stop_file))
    old = engine_trainer.check_amp; engine_trainer.check_amp = lambda _m: True
    try:
        if saved: model.train(trainer=Trainer, resume=True)
        else: model.train(trainer=Trainer, data=str(run/"data/data.yaml"), project=str(TRAIN_PROJECT), name=args.name,
                          exist_ok=True, device="0", **FIT)
    except torch.cuda.OutOfMemoryError:
        import traceback; traceback.print_exc(); raise SystemExit(76)
    finally: engine_trainer.check_amp = old
    result = inspect_checkpoint(args, run, complete=True)
    write_record(run / "r8_yolo26_complete.json", result)


def _stop(path):
    if path and path.is_file(): raise SystemExit(75)


def candidate_box(category, xyxy, conf):
    from e05_competition_eval import Box
    if not all(map(isfinite, (*xyxy, conf))) or not 0 <= conf <= 1 or not 0 <= category < len(CLASSES): raise ValueError("Invalid candidate")
    x1,y1,x2,y2=(min(1.,max(0.,float(x))) for x in xyxy)
    return Box(category,((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1),conf) if x2>x1 and y2>y1 else None


def collect(args, run):
    from ultralytics import YOLO
    ck = inspect_checkpoint(args, run, complete=not args.smoke_preview)
    if not args.smoke_preview and json.loads((run/"r8_yolo26_complete.json").read_bytes()) != ck: raise ValueError("Completion marker mismatch")
    if args.smoke_preview and ck["completed_epochs"] != 2: raise ValueError("Preview requires resumed epoch-2 smoke checkpoint")
    dataset = args.dataset if args.scope == "holdout" else args.test_dataset
    images, image_hash = inputs(args.scope, dataset)
    if args.smoke_preview:
        images = images[:24]; image_hash = sha256("".join(f"{p.relative_to(dataset).as_posix()}\n" for p in images).encode()).hexdigest()
    cache, archive, report_path = args.output/"candidates.json.gz", args.output/"results.zip", args.output/"report.json"
    opts = {k:v for k,v in PREDICT.items() if k != "end2end"}; opts["nms"] = True
    info = {"protocol":"r8-yolo26-o2m-candidates-v1", "candidate_name":args.name,"scope":args.scope,"preview":args.smoke_preview,
            "images":len(images),"image_stems":[p.stem for p in images],"image_list_sha256":image_hash,
            "checkpoint_sha256":ck["checkpoint_sha256"],"collector_sha256":sha_file(__file__),"classes":list(CLASSES),
            "prediction_options":opts,"head":"one2many","nms":True}
    if args.output.exists():
        old=json.loads(report_path.read_bytes())
        if any(old.get(k)!=v for k,v in info.items()) or digest(cache)!=old["candidate_sha256"] or digest(archive)!=old["archive_sha256"]: raise ValueError("Existing export differs")
        return
    model=YOLO(ck["path"]); head=model.model.model[-1]
    if not head.end2end or model.names != dict(enumerate(CLASSES)): raise ValueError("YOLO26 class/head mismatch")
    preds={}; start=perf_counter(); mapped_boxes=0; mapping_ok=True
    for i,p in enumerate(images,1):
        _stop(args.stop_file)
        r=model.predict(str(p),device="0",save=False,verbose=False,**PREDICT)[0]
        if Path(r.path).stem != p.stem: raise ValueError(f"Mismatched result path: {p}")
        h,w = r.orig_shape
        xyxy = r.boxes.xyxy.tolist(); xyxyn = r.boxes.xyxyn.tolist()
        cls_values, conf_values = r.boxes.cls.tolist(), r.boxes.conf.tolist()
        if not (len(xyxy) == len(xyxyn) == len(cls_values) == len(conf_values)):
            raise ValueError("YOLO26 result arrays have inconsistent lengths")
        boxes=[]
        for c, px, pn, cf in zip(cls_values, xyxy, xyxyn, conf_values):
            mapped_boxes += 1
            expected = [px[0]/w, px[1]/h, px[2]/w, px[3]/h]
            if (not all(isfinite(float(v)) for v in (*px, *pn, cf)) or int(c) < 0 or int(c) >= len(CLASSES)
                    or any(abs(float(a)-float(b)) > 1e-5 for a,b in zip(expected,pn))):
                mapping_ok=False
                raise ValueError(f"YOLO26 pixel-to-normalized box mapping failed for {p}")
            b=candidate_box(int(c),pn,cf)
            if b is not None: boxes.append(b)
        preds[p.stem]=boxes
        if i%100==0: print(f"R8 YOLO26 export {i}/{len(images)}",flush=True)
    if not any(preds.values()): raise ValueError("No valid candidates")
    args.output.mkdir(parents=True,exist_ok=False); save_candidates(cache,preds); write_archive({k:__import__('e05_competition_eval').top_predictions(v) for k,v in preds.items()},archive)
    check_archive(archive,preds)
    write_record(report_path,{**info,"candidate_sha256":digest(cache),"archive_sha256":digest(archive),"seconds":perf_counter()-start,
        "mapping_audit":{"passed":mapping_ok,"box_count":mapped_boxes,"image_count":len(images)}})


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("mode",choices=("preflight","fit","inspect","collect")); p.add_argument("--name",required=True)
    p.add_argument("--dataset",type=Path,default=Path("datasets/Train2000")); p.add_argument("--test-dataset",type=Path,default=Path("datasets/Test1000"))
    p.add_argument("--weights",type=Path,default=WEIGHTS_DEFAULT); p.add_argument("--weights-sha256",required=True)
    p.add_argument("--resume",action="store_true"); p.add_argument("--interrupt-after-epoch",type=int,choices=(1,2)); p.add_argument("--stop-file",type=Path)
    p.add_argument("--scope",choices=("holdout","test"),default="holdout"); p.add_argument("--output",type=Path); p.add_argument("--smoke-preview",action="store_true")
    p.add_argument("--complete", action="store_true", help="Require the registered epoch-150 checkpoint (inspect only)")
    a=p.parse_args()
    if a.name!=Path(a.name).name or a.name in (".",".."): p.error("--name must be one directory name")
    if a.complete and a.mode != "inspect": p.error("--complete is only valid with inspect")
    run=(TRAIN_PROJECT/a.name).resolve()
    if a.mode=="preflight":
        import torch,ultralytics
        config_sha=validate_config(); m=initialize(a); print(json.dumps({"weights_url":WEIGHTS_URL,"weights_sha256":sha_file(a.weights),"config_sha256":config_sha,"fit":FIT,"classes":len(m.names),"scale":m.model.yaml.get("scale"),"reg_max":m.model.model[-1].reg_max,"ultralytics":ultralytics.__file__,"cuda":torch.cuda.is_available()}))
    elif a.mode=="inspect": print("R8_YOLO26_CHECKPOINT "+json.dumps(inspect_checkpoint(a,run,complete=a.complete)))
    elif a.mode=="fit": fit(a,run)
    else:
        if a.output is None or (a.smoke_preview and a.scope!="holdout"): p.error("collect requires --output; preview is H600 only")
        collect(a,run)
if __name__=="__main__": main()
