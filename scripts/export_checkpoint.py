#!/usr/bin/env python3
"""Export a Lightning last.ckpt to an inference-ready .pth for RFDETR.from_checkpoint()."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def export_checkpoint(
    last_ckpt: Path,
    template_pth: Path,
    output_pth: Path,
) -> int:
    template = torch.load(template_pth, map_location="cpu", weights_only=False)
    last = torch.load(last_ckpt, map_location="cpu", weights_only=False)

    if "state_dict" not in last:
        raise ValueError(f"Not a Lightning checkpoint: {last_ckpt}")

    model_sd = {
        key[len("model.") :]: value
        for key, value in last["state_dict"].items()
        if key.startswith("model.")
    }
    if not model_sd:
        raise ValueError(f"No model.* keys found in {last_ckpt}")

    payload = dict(template)
    payload["model"] = model_sd
    payload["epoch"] = int(last.get("epoch", -1))

    output_pth.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_pth)
    return payload["epoch"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--last-ckpt",
        type=Path,
        default=Path("outputs/rfdetr_large/last.ckpt"),
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=Path("outputs/rfdetr_large/checkpoint_best_regular.pth"),
        help="Any .pth with args/model_name from the same training run",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/rfdetr_large/checkpoint_epoch44.pth"),
    )
    args = parser.parse_args()

    epoch = export_checkpoint(args.last_ckpt, args.template, args.output)
    print(f"exported epoch {epoch} -> {args.output.resolve()}")


if __name__ == "__main__":
    main()
