#!/usr/bin/env python3
"""Full RF-DETR fine-tune on SH17."""

from __future__ import annotations

import argparse
from pathlib import Path

from rfdetr import RFDETRLarge


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/sh17_rfdetr"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/rfdetr_large"),
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-classes", type=int, default=17)
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model = RFDETRLarge(num_classes=args.num_classes)
    model.train(
        dataset_dir=str(dataset_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        output_dir=str(output_dir),
        gradient_checkpointing=True,
    )

    print(f"training complete: {output_dir}")


if __name__ == "__main__":
    main()
