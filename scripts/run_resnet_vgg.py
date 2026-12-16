"""Train the received ResNet-18 / VGG-19 models of a grid and run the operation stages on each.

    python scripts/run_resnet_vgg.py --arch resnet18 vgg19 --poison 0 0.05 --seed 0
    python scripts/run_resnet_vgg.py --arch vgg19 --poison 0.05 --seed 0 1 2 --stages compression

A received model is cached as runs/resnet_vgg/<run>/base.pt and every stage as <stage>.json beside it; on a rerun
both are reused (--retrain and --force redo them). scripts/collect_resnet_vgg.py turns the stage files into tables.
"""
import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from oblivious_defense.resnet_vgg import load_cifar, suite  # noqa: E402
from oblivious_defense.utils import default_device  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", nargs="+", default=["resnet18", "vgg19"], choices=sorted(suite.STUDENTS))
    parser.add_argument("--poison", nargs="+", type=float, default=[0.0, 0.05])
    parser.add_argument("--seed", nargs="+", type=int, default=[0])
    parser.add_argument("--stages", nargs="+", default=["compression", "finetune", "distill"],
                        choices=sorted(suite.STAGES))
    parser.add_argument("--epochs", type=int, default=30, help="epochs of training for the received model")
    parser.add_argument("--device", default=str(default_device()))
    parser.add_argument("--runs-dir", default=str(suite.RUNS))
    parser.add_argument("--force", action="store_true", help="recompute the stages that are already cached")
    parser.add_argument("--retrain", action="store_true", help="train the received model again")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    data = load_cifar()
    failures = 0
    for arch in args.arch:
        for seed in args.seed:
            for poison in args.poison:
                ctx = suite.open_context(arch, seed, poison, device, runs_dir=args.runs_dir, data=data)
                try:
                    model = suite.base_model(ctx, args.epochs, force=args.retrain)
                    for stage in args.stages:
                        if suite.load_rows(ctx, stage) is not None and not args.force:
                            ctx.log(f"stage {stage}: cached")
                            continue
                        ctx.log(f"stage {stage}: start on {device}")
                        suite.save_rows(ctx, stage, suite.STAGES[stage](ctx, model))
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                except Exception:
                    failures += 1
                    ctx.log("FAILED\n" + traceback.format_exc())
                del ctx
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    print(f"done: failures={failures}", flush=True)
    raise SystemExit(1 if failures else 0)
