"""Pre-register F2 recipes around the frozen F1 submission configuration."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

FROZEN_CONFIG = Path(__file__).resolve().with_name("mmd_r4b_frozen.json")


OUTPUT = Path("r7_f2_v1.json")
R1_FULL_RUN = "runs/rgbdt/mmd-r7-r1-full-{job_id}-train/weights/last.pt"
R1_CHANNELS = ("r1_1280", "r1_1280_flip", "r1_1536", "r1_tiles_2x2")


def registration(config_path=FROZEN_CONFIG):
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    f1 = config["versions"]["best"]
    f1_members = [{**member, "source": member["model"], "weight": member["wbf_weight"]} for member in f1["members"]]
    r1_channels = tuple(member["channel"] for member in f1_members if member["model"] == "r1")
    if r1_channels != R1_CHANNELS:
        raise ValueError("F1's four R1 routes differ from the pre-registered replacement")
    replacements = {
        member["channel"]: {**member, "source": "r1_full", "cache_id": "r1full_" + member["channel"][3:]}
        for member in f1_members if member["model"] == "r1"
    }
    add_members = [dict(member, channel=member["cache_id"]) for member in replacements.values()]
    return {
        "schema": "mmd-r7-f2-preregistration-v1",
        "frozen_f1_version": f1["version"],
        "frozen_config_sha256": sha256(config_bytes).hexdigest(),
        "checkpoint": R1_FULL_RUN,
        "checkpoint_sha256": None,
        "settings": config["settings"],
        "r1_full_cache_ids": [member["cache_id"] for member in add_members],
        "variants": {
            "F2-replace": {"members": [replacements.get(member["channel"], member) for member in f1_members]},
            "F2-add": {"members": f1_members + add_members},
        },
        "add_weighting": "F1 weights unchanged; append the four R1-full views at weights 2, 1, 1, 0.5.",
        "submission": "Manual only; no Test1000 inference or upload is launched by this tool.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(registration(), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote F2 pre-registration: {args.output}")


if __name__ == "__main__":
    main()
