"""Average one registered pair of frozen R3 EMA/best checkpoints on CPU."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from e05_competition_eval import CLASSES, write_json
from r3_long_eval import digest
from r4b_collect_candidates import OUTPUTS, SOUP_INITIALIZATION_SHA256, SOUP_PARENTS, WEIGHTS


OUTPUT = OUTPUTS["holdout"] / "soups"


def load_parent(name):
    import torch
    from ultralytics.nn.tasks import DetectionModel

    checkpoint, expected = WEIGHTS[name]
    if digest(checkpoint) != expected:
        raise ValueError(f"Checkpoint SHA-256 differs from the frozen record: {checkpoint}")
    provenance = checkpoint.parents[1] / "provenance.json"
    record = json.loads(provenance.read_text(encoding="utf-8-sig"))
    if record["weights_sha256"] != SOUP_INITIALIZATION_SHA256 or record["arguments"]["modality"] != "rgb":
        raise ValueError(f"Expected the frozen RGB YOLO11s initialization: {provenance}")
    # The project-local pickle is trusted only after the exact frozen digest check above.
    # Direct load avoids Ultralytics' downloader and optional auto-install machinery.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = saved.get("ema") or saved["model"]
    if (not isinstance(model, DetectionModel) or model.names != dict(enumerate(CLASSES))
            or model.model[0].conv.in_channels != 3):
        raise ValueError(f"Expected the 12-class RGB detector: {checkpoint}")
    return model, digest(provenance)


def graph(model):
    yaml = {key: value for key, value in model.yaml.items() if key != "yaml_file"}
    modules = [(name, type(layer), getattr(layer, "f", None)) for name, layer in model.named_modules()]
    return yaml, model.save, modules


def average(left, right):
    import torch

    if (graph(left) != graph(right) or left.names != right.names
            or not torch.equal(left.stride, right.stride)
            or not torch.equal(left.model[-1].stride, right.model[-1].stride)):
        raise ValueError("Parent detector graphs, class order or strides differ")
    left_state, right_state = left.state_dict(), right.state_dict()
    if left_state.keys() != right_state.keys():
        raise ValueError("Parent state dictionaries differ")
    mixed = {}
    for key, first in left_state.items():
        second = right_state[key]
        if first.shape != second.shape or first.is_floating_point() != second.is_floating_point():
            raise ValueError(f"Incompatible parent tensor: {key}")
        if first.is_floating_point():
            value = first.float().mul(0.5).add_(second.float(), alpha=0.5)
            if not torch.isfinite(value).all():
                raise ValueError(f"Non-finite average tensor: {key}")
        else:
            if first.dtype != second.dtype or (not key.endswith(".num_batches_tracked") and not torch.equal(first, second)):
                raise ValueError(f"Incompatible non-floating parent tensor: {key}")
            # BN training counters are unused in eval; preserve the first parent's counter.
            value = first
        mixed[key] = value
    left.float().load_state_dict(mixed, strict=True)
    return left.eval().requires_grad_(False)


def build(soup, output):
    import torch

    parents = SOUP_PARENTS[soup]
    expected = {"soup": soup, "parents": {name: WEIGHTS[name][1] for name in parents},
                "initialization_sha256": SOUP_INITIALIZATION_SHA256, "weights": [0.5, 0.5]}
    checkpoint, manifest = output / f"{soup}.pt", output / f"{soup}.json"
    if manifest.is_file():
        record = json.loads(manifest.read_text(encoding="utf-8"))
        if any(record[key] != value for key, value in expected.items()) or digest(checkpoint) != record["checkpoint_sha256"]:
            raise ValueError(f"Existing Soup differs from the frozen record: {manifest}")
        return record

    left, left_provenance = load_parent(parents[0])
    right, right_provenance = load_parent(parents[1])
    model = average(left, right)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{soup}-", dir=output) as work:
        work = Path(work)
        temporary_checkpoint = work / checkpoint.name
        temporary_manifest = work / manifest.name
        torch.save({"model": model, "epoch": -1, "train_args": {"task": "detect"}}, temporary_checkpoint)
        record = {**expected, "checkpoint_sha256": digest(temporary_checkpoint),
                  "parent_provenance_sha256": dict(zip(parents, (left_provenance, right_provenance))),
                  "float_policy": "parameters_and_BN_floating_buffers_fp32_mean",
                  "integer_policy": "first_parent_BN_counters_other_buffers_equal"}
        write_json(temporary_manifest, record)
        temporary_checkpoint.replace(checkpoint)
        temporary_manifest.replace(manifest)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soup", choices=SOUP_PARENTS, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.soup, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
