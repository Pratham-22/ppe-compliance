#!/usr/bin/env python3
"""Short RF-DETR training run to validate dataset layout and GPU setup."""

from __future__ import annotations

import argparse
from pathlib import Path

from rfdetr import RFDETRMedium


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/sh17_rfdetr"),
        help="RF-DETR YOLO dataset directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/smoke_test"),
        help="Training artifacts directory",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-classes", type=int, default=17)
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not (dataset_dir / "data.yaml").exists():
        raise FileNotFoundError(
            f"Missing data.yaml in {dataset_dir}. "
            "Run scripts/convert_sh17_to_rfdetr.py first."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    model = RFDETRMedium(num_classes=args.num_classes)
    model.train(
        dataset_dir=str(dataset_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        output_dir=str(output_dir),
        gradient_checkpointing=True,
    )

    print(f"smoke test complete: {output_dir}")


if __name__ == "__main__":
    main()
