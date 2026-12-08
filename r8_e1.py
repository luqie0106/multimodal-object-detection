"""R8 E1 identity-safe entry point for the R0-full and B2Long-full queue."""
import argparse
import runpy
import sys


EXPERIMENTS = {"R0-full": 0, "B2Long-full": 1}


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--stop-file", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--inspect-checkpoint", action="store_true")
    parser.add_argument("--interrupt-after-epoch", type=int, choices=(1, 2))
    known = parser.parse_args(argv)
    if known.resume and known.inspect_checkpoint:
        parser.error("--resume cannot be combined with checkpoint inspection")
    if known.inspect_checkpoint and known.interrupt_after_epoch is not None:
        parser.error("checkpoint inspection cannot be combined with smoke interruption")
    # The wrapper supplies a fixed, auditable recipe. Only seed and identity
    # differ between the two candidates; train_bt owns data/checkpoint checks.
    train_argv = [
        "train_bt.py", "--weights", "weights/pretrained/yolo11s.pt",
        "--weights-url", "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt",
        "--modality", "rgb", "--name", known.run_name,
        "--dataset", "datasets/Train2000", "--split-dir", ".e02-split",
        "--epochs", "150", "--imgsz", "1024", "--batch", "4",
        "--seed", str(EXPERIMENTS[known.experiment]), "--fixed-adamw", "--full",
        "--stop-file", known.stop_file,
    ]
    if known.resume:
        train_argv.append("--resume")
    if known.inspect_checkpoint:
        train_argv.append("--inspect-checkpoint")
    if known.interrupt_after_epoch is not None:
        train_argv.extend(("--interrupt-after-epoch", str(known.interrupt_after_epoch)))
    previous_argv = sys.argv
    try:
        sys.argv = train_argv
        runpy.run_path("train_bt.py", run_name="__main__")
    finally:
        sys.argv = previous_argv


if __name__ == "__main__":
    main()
