"""Future candidate collection for two fresh, isolated RGBDT and RGB detector runs."""

import argparse
import csv
import gzip
import json
from pathlib import Path, PureWindowsPath

from make_results_zip import collect, horizontal_flip_predictor
from r3_long_eval import digest
from r4a_quality_geometry import FOLD_INFERENCE_OPTIONS, FOLD_VIEWS, INITIALIZATION_SHA256, validate_bundle
from r4a_scene_split import load_split, stem_list


def detector_record(run, modality, roles):
    provenance = json.loads((run / "provenance.json").read_text(encoding="utf-8-sig"))
    arguments = provenance["arguments"]
    if (arguments["modality"] != modality or provenance["weights_sha256"] != INITIALIZATION_SHA256
            or arguments.get("val_list") in (None, "None") or arguments["full"] != "False"
            or arguments["resume"] != "False"):
        raise ValueError(f"{run} is not a fresh isolated {modality} detector run")
    stems = {role: stem_list(run / "data" / filename)
             for role, filename in (("fit", "train.txt"), ("select", "val.txt"))}
    for role in stems:
        if sorted(stems[role]) != sorted(roles[role]):
            raise ValueError(f"{run} used different {role} images")
    with (run / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
        epochs = [int(row["epoch"]) for row in csv.DictReader(stream, skipinitialspace=True)]
    if epochs != list(range(1, int(arguments["epochs"]) + 1)):
        raise ValueError(f"Detector training is incomplete: {run}")
    return {"modality": modality, "initialization_sha256": provenance["weights_sha256"], **stems,
            "checkpoint_sha256": digest(run / "weights" / "best.pt"),
            "training_provenance_sha256": digest(run / "provenance.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--rgbdt-run", type=Path, required=True)
    parser.add_argument("--rgb-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New .json.gz cache path")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    split, train = load_split(args.split)
    split_hash = digest(args.split)
    roles = split["roles"]
    runs = {"a": args.rgbdt_run, "b": args.rgb_run}
    families = {family: detector_record(runs[family], modality, roles)
                for family, modality in (("a", "rgbdt"), ("b", "rgb"))}
    images = [args.dataset / "visible" / PureWindowsPath(train[stem]).name
              for stem in sorted(roles["quality"] + roles["evaluate"])]
    predictor = horizontal_flip_predictor()
    members = []
    for name, family, size, flip in FOLD_VIEWS:
        print(f"Collecting {name} on {len(images)} images", flush=True)
        found = collect(runs[family] / "weights" / "best.pt", images, size, args.device,
                        predictor=predictor if flip else None)
        members.append({"name": name, "family": family, "imgsz": size, "horizontal_flip": flip, "predictions": {
            stem: [[box.category, *box.xywh, box.confidence] for box in rows] for stem, rows in found.items()
        }})
    bundle = {"split_sha256": split_hash, "inference_options": FOLD_INFERENCE_OPTIONS,
              "families": families, "members": members}
    validate_bundle(bundle, split, split_hash)
    with gzip.open(args.output, "xt", encoding="utf-8") as stream:
        json.dump(bundle, stream, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
