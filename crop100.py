#!/usr/bin/env python3
"""Sample random PNG tiles and generate 4 corner crops per image."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select random PNG images from a source directory and save "
            "four fixed corner crops per image."
        )
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("tiles_paper_split/train/png"),
        help="Source directory containing PNG files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("tiles_paper_split/cut100x100"),
        help="Output directory where cropped PNG files will be saved.",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=75,
        help="Number of random images to process.",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=100,
        help="Output square crop size in pixels (crop-size x crop-size).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling.",
    )
    return parser.parse_args()


def build_corner_boxes(
    width: int,
    height: int,
    crop_size: int,
) -> list[tuple[int, int, int, int]]:
    """Return crop boxes for the 4 image corners."""
    right = width - crop_size
    bottom = height - crop_size
    return [
        (0, 0, crop_size, crop_size),
        (right, 0, right + crop_size, crop_size),
        (0, bottom, crop_size, bottom + crop_size),
        (right, bottom, right + crop_size, bottom + crop_size),
    ]


def main() -> None:
    args = parse_args()

    if args.num_images <= 0:
        raise ValueError("--num-images must be greater than 0.")
    if args.crop_size <= 0:
        raise ValueError("--crop-size must be greater than 0.")
    if not args.src.exists() or not args.src.is_dir():
        raise FileNotFoundError(f"Source directory not found: {args.src}")

    png_files = sorted(
        p for p in args.src.iterdir() if p.suffix.lower() == ".png"
    )
    if len(png_files) < args.num_images:
        raise ValueError(
            f"Requested {args.num_images} images, but only "
            f"{len(png_files)} PNG files are available."
        )

    rng = random.Random(args.seed)
    selected = rng.sample(png_files, args.num_images)

    args.out.mkdir(parents=True, exist_ok=True)

    total_crops = 0
    for src_path in selected:
        with Image.open(src_path) as img:
            width, height = img.size
            if width < args.crop_size or height < args.crop_size:
                raise ValueError(
                    "Image is smaller than crop size "
                    f"({args.crop_size}): {src_path.name} -> "
                    f"{width}x{height}"
                )

            boxes = build_corner_boxes(width, height, args.crop_size)
            for idx, box in enumerate(boxes):
                cropped = img.crop(box)
                out_name = f"{src_path.stem}_q{idx}.png"
                out_path = args.out / out_name
                cropped.save(out_path, format="PNG")
                total_crops += 1

    print(f"Processed images: {len(selected)}")
    print(f"Generated crops: {total_crops}")
    print(f"Output directory: {args.out}")
    print(f"Crop size: {args.crop_size}x{args.crop_size}")


if __name__ == "__main__":
    main()
