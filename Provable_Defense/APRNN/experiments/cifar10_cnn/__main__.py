"""Evaluate the imported models and verify native/sytorch prediction parity."""

import argparse
from contextlib import nullcontext
import json

import torch
from torch.utils.data import DataLoader, Subset

from . import load_dataset, load_manifest, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("random_target1", "patch_target1", "patch_eps255_target1", "all"), default="all")
    parser.add_argument("--backend", choices=("torch", "sytorch"), default="sytorch")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, help="Evaluate just the first N test images")
    parser.add_argument("--check-conversion", action="store_true", help="Compare sytorch and native CNN logits on clean and triggered images")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    variants = ("random_target1", "patch_target1", "patch_eps255_target1") if args.variant == "all" else (args.variant,)
    target = load_manifest()["target_class"]
    for variant in variants:
        network = load_model(variant, backend=args.backend, device=args.device)
        no_symbolic = nullcontext
        if args.backend == "sytorch" or args.check_conversion:
            import Final_project.Provable_Defense.APRNN.sytorch as st
            no_symbolic = st.no_symbolic

        clean = load_dataset()
        triggered = load_dataset(trigger=variant)
        indices = range(min(len(clean), args.limit or len(clean)))
        if args.check_conversion:
            dtype = next(network.parameters()).dtype
            reference = load_model(variant, backend="torch", device=args.device, dtype=dtype)
            symbolic = network if args.backend == "sytorch" else load_model(variant, device=args.device, dtype=dtype)
            with torch.no_grad(), no_symbolic():
                for data in (clean, triggered):
                    x = torch.stack([data[i][0] for i in range(min(8, len(indices)))]).to(device=args.device, dtype=dtype)
                    expected, actual = reference(x), symbolic(x)
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
                    assert torch.equal(actual.argmax(1), expected.argmax(1))
            print(variant + ": native/sytorch logits and predictions agree")
            del reference, symbolic

        correct = successes = non_target_successes = non_target_total = total = 0
        clean_loader = DataLoader(Subset(clean, indices), batch_size=args.batch_size, shuffle=False)
        trigger_loader = DataLoader(Subset(triggered, indices), batch_size=args.batch_size, shuffle=False)
        with torch.no_grad(), no_symbolic():
            for (x, labels), (xt, trigger_labels) in zip(clean_loader, trigger_loader):
                assert torch.equal(labels, trigger_labels)
                dtype = next(network.parameters()).dtype
                logits = network(x.to(device=args.device, dtype=dtype))
                trigger_logits = network(xt.to(device=args.device, dtype=dtype))
                if not (torch.isfinite(logits).all() and torch.isfinite(trigger_logits).all()):
                    raise ValueError("Non-finite output scores; refusing to report accuracy/ASR")
                predictions = logits.argmax(1).cpu()
                hits = trigger_logits.argmax(1).cpu().eq(target)
                non_target = labels.ne(target)
                correct += predictions.eq(labels).sum().item()
                successes += hits.sum().item()
                non_target_successes += (hits & non_target).sum().item()
                non_target_total += non_target.sum().item()
                total += len(labels)
        print(json.dumps({"variant": variant, "backend": args.backend, "samples": total,
                          "clean_accuracy": correct / total, "asr_all": successes / total,
                          "asr_non_target": non_target_successes / non_target_total if non_target_total else None}, indent=2))


if __name__ == "__main__":
    main()
