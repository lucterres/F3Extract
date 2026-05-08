#!/usr/bin/env python3
"""Randomly sample PNG tiles and upscale them to a fixed size."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select random PNG images from a source directory and save "
            "upscaled copies to an output directory."
        )
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=Path(r"D:\dataset\NetherlandsF3\tiles_inlines"),
        help="Source directory containing PNG files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(r"D:\dataset\NetherlandsF3\tiles_inlines_upscaled"),
        help="Output directory where upscaled PNG files will be saved.",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=50,
        help="Number of random images to process.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=101,
        help="Output square size in pixels (size x size).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible sampling.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.num_images <= 0:
        raise ValueError("--num-images must be greater than 0.")
    if args.size <= 0:
        raise ValueError("--size must be greater than 0.")
    if not args.src.exists() or not args.src.is_dir():
        raise FileNotFoundError(f"Source directory not found: {args.src}")

    png_files = sorted(p for p in args.src.iterdir() if p.suffix.lower() == ".png")
    if len(png_files) < args.num_images:
        raise ValueError(
            f"Requested {args.num_images} images, but only {len(png_files)} PNG files are available."
        )

    rng = random.Random(args.seed)
    selected = rng.sample(png_files, args.num_images)

    args.out.mkdir(parents=True, exist_ok=True)

    target_size = (args.size, args.size)
    for src_path in selected:
        with Image.open(src_path) as img:
            resized = img.resize(target_size, Image.BILINEAR)
            out_path = args.out / src_path.name
            resized.save(out_path, format="PNG")

    print(f"Processed {len(selected)} images.")
    print(f"Output directory: {args.out}")
    print(f"Output size: {args.size}x{args.size}")


if __name__ == "__main__":
    main()
