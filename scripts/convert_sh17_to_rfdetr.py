#!/usr/bin/env python3
"""Convert SH17 (flat images/labels + split file lists) to RF-DETR YOLO layout."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

SH17_CLASSES = [
    "person",
    "ear",
    "ear-mufs",
    "face",
    "face-guard",
    "face-mask",
    "foot",
    "tool",
    "glasses",
    "gloves",
    "helmet",
    "hands",
    "head",
    "medical-suit",
    "shoes",
    "safety-suit",
    "safety-vest",
]


def read_split_list(path: Path) -> list[str]:
    names: list[str] = []
    for line in path.read_text().splitlines():
        name = line.strip()
        if name:
            names.append(name)
    return names


def link_or_copy(src: Path, dst: Path, use_symlinks: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if use_symlinks:
        os.symlink(src.resolve(), dst)
    else:
        import shutil

        shutil.copy2(src, dst)


def resolve_label(labels_dir: Path, image_name: str) -> Path:
    stem = Path(image_name).stem
    label_path = labels_dir / f"{stem}.txt"
    if label_path.exists():
        return label_path
    raise FileNotFoundError(f"Missing label for image {image_name}: {label_path}")


def convert_split(
    split_name: str,
    image_names: list[str],
    images_dir: Path,
    labels_dir: Path,
    output_root: Path,
    use_symlinks: bool,
) -> tuple[int, int]:
    out_images = output_root / split_name / "images"
    out_labels = output_root / split_name / "labels"
    linked = 0
    skipped = 0

    for image_name in image_names:
        image_path = images_dir / image_name
        if not image_path.exists():
            skipped += 1
            print(f"warning: missing image, skipping: {image_name}")
            continue

        label_path = resolve_label(labels_dir, image_name)
        link_or_copy(image_path, out_images / image_name, use_symlinks)
        link_or_copy(label_path, out_labels / label_path.name, use_symlinks)
        linked += 1

    return linked, skipped


def write_data_yaml(output_root: Path) -> None:
    lines = [
        f"nc: {len(SH17_CLASSES)}",
        "names:",
        *[f"  - {name}" for name in SH17_CLASSES],
        "train: train/images",
        "val: valid/images",
    ]
    (output_root / "data.yaml").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/sh17"),
        help="SH17 root with images/, labels/, train_files.txt, val_files.txt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/sh17_rfdetr"),
        help="Output RF-DETR YOLO dataset directory",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy files instead of creating symlinks",
    )
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    images_dir = source / "images"
    labels_dir = source / "labels"
    train_list = source / "train_files.txt"
    val_list = source / "val_files.txt"

    for path in (images_dir, labels_dir, train_list, val_list):
        if not path.exists():
            raise FileNotFoundError(f"Required path not found: {path}")

    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}\n"
            "Remove it first or choose a different --output path."
        )

    output.mkdir(parents=True)
    use_symlinks = not args.copy

    train_names = read_split_list(train_list)
    val_names = read_split_list(val_list)

    train_linked, train_skipped = convert_split(
        "train", train_names, images_dir, labels_dir, output, use_symlinks
    )
    val_linked, val_skipped = convert_split(
        "valid", val_names, images_dir, labels_dir, output, use_symlinks
    )
    write_data_yaml(output)

    print(f"source:   {source}")
    print(f"output:   {output}")
    print(f"mode:     {'symlink' if use_symlinks else 'copy'}")
    print(f"train:    {train_linked} linked, {train_skipped} skipped")
    print(f"valid:    {val_linked} linked, {val_skipped} skipped")
    print(f"classes:  {len(SH17_CLASSES)}")
    print(f"wrote:    {output / 'data.yaml'}")


if __name__ == "__main__":
    main()
