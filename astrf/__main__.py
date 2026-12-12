"""Inspect configurations or exercise an untrained graph with synthetic data."""
from __future__ import annotations

import argparse
import json

from .presets import VARIANTS, read_preset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    show = sub.add_parser("config", help="Print an explicit manuscript preset")
    show.add_argument("--variant", choices=VARIANTS, default="ASTRF-D")
    smoke = sub.add_parser("smoke", help="Synthetic forward check, no dataset or training")
    smoke.add_argument("--variant", choices=VARIANTS, default="ASTRF-L")
    smoke.add_argument("--device", default="cpu")
    smoke.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.action == "config":
        print(json.dumps(read_preset(args.variant), indent=2))
        return
    import torch
    from prist_ris.models import canonical_batch
    from .model import ASTRF
    torch.set_num_threads(args.threads)
    torch.manual_seed(123)
    device = torch.device(args.device)
    model = ASTRF(args.variant).to(device).eval()
    batch = canonical_batch("mobility", device=device)
    batch["obs_h"] = torch.randn_like(batch["obs_h"])
    # Synthetic anchors only verify the graph; they are not Ridge fit results.
    prior = torch.randn(1, 2, 256, 64, 2, device=device) if model.uses_prior else None
    with torch.inference_mode():
        output = model(batch, prior)
    assert tuple(output.shape) == (1, 6, 256, 64, 2)
    assert bool(torch.isfinite(output).all())
    print(json.dumps({"variant": args.variant, "input_shape": list(batch["obs_h"].shape),
                      "output_shape": list(output.shape), "neural_parameters": sum(p.numel() for p in model.parameters()),
                      "synthetic_only": True, "trained_weights_loaded": False}, indent=2))


if __name__ == "__main__":
    main()
