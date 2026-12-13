"""RF-DETR Medium Full50 EMA; native R14 validation loader + mask and AMP path."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from rfdetr import RFDETR
from rfdetr.config import TrainConfig
from rfdetr.training import RFDETRDataModule

from e05_competition_eval import CLASSES
from r12_rf_export_recovery import convert_detections
from r14_v09_rf_native import prepare_layout
from output import BASE, TEST, Export


def main():
    run = BASE / "rf-medium-full50-20261212a"
    ckpt, config = run / "last.ckpt", run / "effective_config.json"
    result = Export("RFFull", ckpt, "f1d0f8c670a4825e13f2067d25211e366d5c93a37361db57e5353635a7f5bb56", config)
    effective = json.loads(config.read_text())
    saved = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    assert saved["epoch"] == 49 and saved["rf_recipe"]["id"] == effective["recipe"]["id"]
    assert saved["rf_counts"]["ema_updates"] == saved["rf_counts"]["successful_optimizer_updates"] == 6241
    ema = saved["callbacks"]["SuccessfulEMA"]["average_model_state_dict"]
    state = {k.removeprefix("module.model."): v for k, v in ema.items() if k.startswith("module.model.")}
    model = RFDETR.from_checkpoint(ckpt, trust_checkpoint=True, device="cuda")
    native = model.model.model
    native.load_state_dict(state, strict=True)
    fingerprint = hashlib.sha256()
    for k, v in native.state_dict().items():
        assert torch.equal(v.cpu(), state[k].to(dtype=v.dtype))
        fingerprint.update(k.encode())
        fingerprint.update(v.cpu().contiguous().numpy().tobytes())
    del saved, state, ema
    assert list(model.class_names) == list(CLASSES) == effective["train"]["class_names"]
    mc = model.model_config.model_dump(mode="json")
    for key in ("encoder", "num_classes", "resolution", "positional_encoding_size", "num_select"):
        assert mc[key] == effective["model"][key]
    native.to("cuda").eval()

    layout = result.path / "loader-data"
    images = [TEST / n for n in result.stems.values()]
    doc, hashes = prepare_layout(layout, images, BASE / "rf-data/train/_annotations.coco.json")
    assert hashes == {s: result.files[n]["sha256"] for s, n in result.stems.items()}
    params = dict(effective["train"], dataset_dir=str(layout), num_workers=0, eval_batch_size=1)
    data = RFDETRDataModule(model.model_config, TrainConfig(**params))
    data.setup("validate")
    lookup = {r["id"]: r for r in doc["images"]}
    for samples, targets in data.val_dataloader():
        row = lookup[int(targets[0]["image_id"].item())]
        w, h = row["width"], row["height"]
        assert not len(targets[0]["labels"]) and targets[0]["orig_size"].tolist() == [h, w]
        sizes = torch.stack([t["orig_size"] for t in targets]).to("cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            raw = native(samples.to("cuda"))
            pred = model.model.postprocess(raw, sizes)[0]
        det = SimpleNamespace(xyxy=pred["boxes"].float().cpu().numpy(),
                              confidence=pred["scores"].float().cpu().numpy(),
                              class_id=pred["labels"].cpu().numpy())
        boxes = convert_detections(det, w, h)
        result.add(Path(row["file_name"]).stem, w, h,
                   [[b.category, *b.xywh, b.confidence] for b in boxes])
    result.finish(__file__, 49, 6241, fingerprint.hexdigest(), "native FP16 autocast",
                  "RF-DETR val resolution=1024 keep aspect + padding mask")


if __name__ == "__main__":
    main()
