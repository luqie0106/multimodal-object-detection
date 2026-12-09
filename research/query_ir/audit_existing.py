"""Hash-only acceptance of completed night assets; never launch experiments."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.query_ir.runtime import tx_only
from research.query_ir.night import Night, read_json, sha, atomic_json


def audit(root, out):
    tx_only()
    night = root / "runs/research/query_ir_20261208/night-01"
    files = {}
    scores = {}
    for arm, tag in (("ir", "query-ir-screen"), ("rgb", "query-rgb-capacity")):
        base = night / arm
        complete = read_json(base / "train/complete.json")
        assert complete["status"] == "completed" and complete["exit_code"] == 0 and complete["updates"] == 3000
        assert complete["mother_unchanged"]
        assert sha(base / "train/final.pt") == complete["final_sha256"]
        for mode in ("real", "off", "zero_keepmask", "shuffle_keepmask"):
            receipt = read_json(base / "export" / mode / "report.json")
            candidate = base / "export" / mode / "candidates.json.gz"
            assert receipt["checkpoint_sha256"] == complete["final_sha256"]
            assert sha(candidate) == receipt["candidate_sha256"] and receipt["images"] == 280
            files[str(candidate.relative_to(root))] = receipt["candidate_sha256"]
        score = read_json(base / "score" / f"{tag}.json")
        for mode in ("real", "off", "zero_keepmask", "shuffle_keepmask"):
            assert score["candidate_sha256"][f"{tag}_{mode}"] == files[str((base / "export" / mode / "candidates.json.gz").relative_to(root))]
        scores[arm] = score
        for path in (base / "train/complete.json", base / "train/final.pt", base / "score" / f"{tag}.json"):
            files[str(path.relative_to(root))] = sha(path)
    assert scores["rgb"]["candidate_sha256"]["ir_real"] == scores["ir"]["candidate_sha256"]["query-ir-screen_real"]
    result = {"status": "passed", "files": files, "decision": Night.decision(scores["rgb"], scores["ir"]),
              "retrained": False, "reexported": False, "rescored": False}
    atomic_json(out, result)
    print(json.dumps({"status": "passed", "out": str(out)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    audit(a.root, a.out)
