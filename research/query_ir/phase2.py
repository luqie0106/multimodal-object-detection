"""Phase 2 of the Astra query-IR night run: gated continuation, same facilities.

Waits for night-01 (IR/RGB 3000-update screen) to finish, reads its archived
Train1400 fold-0 scores, then runs fresh same-seed paired arms with the existing
launch.sh / run.py / score_valid.py via night.Night. No Test1000, no H600.
Sign convention: IR-real minus its own off bank; RGB score pair is RGB - IR.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import signal
import time

import night
from night import Night, atomic_json, read_json


def metric(score: dict, key: str) -> float:
    return score["pairs"][key]["mAP50-95"]["delta_pp"]


class Phase2(Night):
    def wait_screen(self, screen: Path):
        # Controller failure did not invalidate completed train/export/score assets.
        for arm, score_name in (("ir", "query-ir-screen"), ("rgb", "query-rgb-capacity")):
            receipt = read_json(screen / arm / "train/complete.json")
            if receipt.get("updates") != 3000 or receipt.get("exit_code") != 0:
                raise RuntimeError(f"Incomplete historical {arm} train")
            read_json(screen / arm / "score" / f"{score_name}.json")

    def pair(self, tag, arm, steps, wall, *extra):
        """Train IR then matched RGB control; export + score + archive each immediately."""
        results = {}
        for source in ("ir", "rgb"):
            name = f"{arm}-{source}"
            self.status(f"{name}-train")
            self.launch_model(f"{name}-train", name, "train", "--source", source, "--split", "fit",
                              "--updates", str(steps), "--wall-seconds", str(wall), "--batch", "2", "--accumulate", "1", *extra)
            if read_json(self.out / name / "train/complete.json").get("updates") != steps:
                raise RuntimeError(f"{name} did not complete {steps} updates")
            self.launch_model(f"{name}-export", name, "export", "--checkpoint",
                              str(self.out / name / "train/final.pt"), "--weights", "raw",
                              "--export-split", "train-valid")
            exports = self.out / name / "export"
            if source == "ir":
                ir_exports = exports
            for family in ("full", "score_only", "box_only"):
                export_family = exports if family == "full" else exports / family
                label = f"{tag}-{source}" if family == "full" else f"{tag}-{source}-{family}"
                refs = []
                if source == "rgb":
                    ref_dir = ir_exports if family == "full" else ir_exports / family
                    refs = [f"ir_real={ref_dir / 'real/candidates.json.gz'}"]
                result = self.score(label, name, export_family, *refs)
                if family == "full":
                    results[source] = result
        ir, rgb = read_json(results["ir"]), read_json(results["rgb"])
        return {"ir_real_minus_off_pp": metric(ir, f"{tag}-ir_real-{tag}-ir_off/nms70"),
                "ir_real_minus_zero_pp": metric(ir, f"{tag}-ir_real-{tag}-ir_zero_keepmask/nms70"),
                "ir_real_minus_shuffle_pp": metric(ir, f"{tag}-ir_real-{tag}-ir_shuffle_keepmask/nms70"),
                "ir_minus_rgb_pp": -metric(rgb, f"{tag}-rgb_real-ir_real/nms70")}

    def run(self):
        screen = self.root / "runs/research/query_ir_20261208/night-01"
        self.wait_screen(screen)
        self.admitted()
        ir1 = read_json(screen / "ir/score/query-ir-screen.json")
        rgb1 = read_json(screen / "rgb/score/query-rgb-capacity.json")
        screen_result = {"ir_real_minus_off_pp": metric(ir1, "query-ir-screen_real-query-ir-screen_off/nms70"),
                         "ir_minus_rgb_pp": -metric(rgb1, "query-rgb-capacity_real-ir_real/nms70")}
        decision = self.decision(rgb1, ir1)
        atomic_json(self.out / "phase2_decision.json", decision)
        outcomes = {}
        # Native four-edge distribution residual: GPU admit once, then matched pair.
        self.launch_model("corners-admit", "corners-admit", "admit", "--device", "cuda", "--corners", "--batch", "2", "--accumulate", "1")
        admit = read_json(self.out / "corners-admit/admit/receipt.json")
        if (admit.get("status") != "passed" or not admit.get("mother_unchanged") or
                not admit.get("corner_gradient_nonzero") or not admit.get("final_box_coordinate_contract") or admit.get("batch") != 2):
            raise RuntimeError(f"corners GPU admission failed: {admit.get('status')}")
        outcomes["corners_3000"] = self.pair("qcorner", "corners3000", 3000, 3600, "--corners")
        atomic_json(self.out / "phase2_outcomes.json", outcomes)
        self.status("complete", status="completed", exit_code=0, decision=decision, outcomes=outcomes)
        return 0


def main():
    root = Path("/home/luqie/projects/mmd")
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=root)
    p.add_argument("--code", type=Path, default=root / "runs/research/query_ir_code_20261208")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--release", type=Path, default=root / "runs/research/query_ir_takeover_20261208/owner_release.json")
    p.add_argument("--gpu-admit", type=Path, default=root / "runs/research/query_ir_20261208/gpu-admission-01/gpu-admit/receipt.json")
    p.add_argument("--scorer", type=Path, default=root / "runs/research/query_ir_code_20261208/research/query_ir/score_valid.py")
    a = p.parse_args()
    n = Phase2(a)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, night.on_signal)
    try:
        code = n.run()
    except Exception as e:
        state = "paused" if isinstance(e, (InterruptedError, MemoryError)) else "failed"
        n.status("stopped", status=state, exit_code=75 if state == "paused" else 1,
                 reason=f"{type(e).__name__}: {e}", resumable=True)
        atomic_json(n.out / "controller.failure.json", {"error": repr(e), "status": state})
        raise

    return code


if __name__ == "__main__":
    raise SystemExit(main())
