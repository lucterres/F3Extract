#!/usr/bin/env python3
"""
F3 Demo 2023 — Seismic Tile Extractor
======================================
Extracts 240×240 tiles from inline slices (training and test sets)
of the F3 Demo 2023 seismic dataset and resizes them to 256×256.

Dataset: https://terranubis.com/datainfo/F3-Demo-2023

F3 Survey parameters
--------------------
  Inline range    : 100 – 750   (step 1)  → 651 inlines
  Crossline range : 300 – 1250  (step 1)  → 951 crosslines
  Time range      : 0   – 1848 ms (step 4 ms) → 463 time samples

Default train / test split (by inline)
---------------------------------------
  Train : inlines 100 – 400
  Test  : inlines 401 – 750

Usage
-----
  # With a SEG-Y file exported from OpendTect:
  python extract_tiles.py --segy seismic.segy --out tiles/

  # With a pre-saved NumPy volume:
  python extract_tiles.py --npy volume.npy --out tiles/

  # Override split:
  python extract_tiles.py --segy seismic.segy --out tiles/ \
      --train-start 100 --train-end 400 \
      --test-start  401 --test-end  750

Dependencies
------------
    pip install segyio numpy Pillow tqdm
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Optional: segyio (only needed when reading .segy / .sgy files)
# ---------------------------------------------------------------------------
try:
    import segyio
    SEGYIO_AVAILABLE = True
except ImportError:
    SEGYIO_AVAILABLE = False


# ===========================================================================
# I/O helpers
# ===========================================================================

def load_segy(segy_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a SEG-Y file into a regular 3-D NumPy array.

    This reader is robust to SEG-Y files where geometry inference fails
    (e.g. missing or duplicated inline/xline bins). It reads trace headers
    directly and places each trace at [iline, xline, :]. Missing bins remain
    as NaN and are handled later during normalisation.

    Returns
    -------
    volume : ndarray, shape (n_inlines, n_xlines, n_samples), dtype float32
    ilines : ndarray, shape (n_inlines,), sorted inline labels
    """
    if not SEGYIO_AVAILABLE:
        raise ImportError(
            "segyio is required to read SEG-Y files.\n"
            "Install it with:  pip install segyio"
        )

    with segyio.open(segy_path, "r", ignore_geometry=True) as f:
        n_traces = f.tracecount
        n_samples = f.samples.size

        il_vals = np.asarray(
            f.attributes(segyio.TraceField.INLINE_3D)[:], dtype=np.int32
        )
        xl_vals = np.asarray(
            f.attributes(segyio.TraceField.CROSSLINE_3D)[:], dtype=np.int32
        )

        ilines = np.unique(il_vals)
        xlines = np.unique(xl_vals)

        n_inlines = ilines.size
        n_xlines = xlines.size

        print(
            f"  SEG-Y traces: {n_traces} | geometry grid: "
            f"{n_inlines} inlines × {n_xlines} xlines × {n_samples} samples"
        )

        il_idx = np.searchsorted(ilines, il_vals)
        xl_idx = np.searchsorted(xlines, xl_vals)

        volume = np.full((n_inlines, n_xlines, n_samples), np.nan, dtype=np.float32)
        traces = np.asarray(f.trace.raw[:], dtype=np.float32)
        volume[il_idx, xl_idx, :] = traces

        expected = n_inlines * n_xlines
        if expected != n_traces:
            print(
                "  Warning: irregular SEG-Y geometry detected "
                f"(grid bins={expected}, traces={n_traces})."
            )

    return volume, ilines


def load_npy(npy_path: str) -> np.ndarray:
    """Load a pre-saved NumPy volume (IL × XL × T)."""
    volume = np.load(npy_path).astype(np.float32)
    print(f"  NumPy volume shape: {volume.shape}")
    return volume


# ===========================================================================
# Normalisation
# ===========================================================================

def normalise_slice(sl: np.ndarray) -> np.ndarray:
    """Normalise a 2-D seismic slice to [0, 255] uint8."""
    valid = np.isfinite(sl)
    if not np.any(valid):
        return np.zeros_like(sl, dtype=np.uint8)

    vmin = np.nanmin(sl)
    vmax = np.nanmax(sl)
    if vmax == vmin:
        return np.zeros_like(sl, dtype=np.uint8)

    sl_safe = np.where(valid, sl, vmin)
    sl_norm = (sl_safe - vmin) / (vmax - vmin) * 255.0
    return sl_norm.astype(np.uint8)


# ===========================================================================
# Tile extraction
# ===========================================================================

def extract_tiles_from_slice(
    slice_2d: np.ndarray,
    tile_size: int = 240,
    stride: int | None = None,
) -> list[np.ndarray]:
    """Extract square tiles from a 2-D seismic section using a sliding window.

    Parameters
    ----------
    slice_2d : ndarray  shape (n_xlines, n_samples)
    tile_size : int     side length of each tile in pixels  (default 240)
    stride    : int     step between tile origins  (default = tile_size → no overlap)

    Returns
    -------
    tiles : list of ndarray, each of shape (tile_size, tile_size)
    """
    if stride is None:
        stride = tile_size          # non-overlapping tiles by default

    h, w = slice_2d.shape           # height = xlines axis, width = time axis
    tiles = []

    for row in range(0, h - tile_size + 1, stride):
        for col in range(0, w - tile_size + 1, stride):
            tile = slice_2d[row : row + tile_size, col : col + tile_size]
            tiles.append(tile)

    return tiles


def resize_tile(tile: np.ndarray, target_size: int = 256) -> np.ndarray:
    """Resize a square tile to *target_size* × *target_size* using PIL (BILINEAR).

    Parameters
    ----------
    tile        : ndarray  uint8, shape (tile_size, tile_size)
    target_size : int      output side length  (default 256)

    Returns
    -------
    resized : ndarray  uint8, shape (target_size, target_size)
    """
    img     = Image.fromarray(tile, mode="L")
    resized = img.resize((target_size, target_size), Image.BILINEAR)
    return np.array(resized, dtype=np.uint8)


def rotate_tile_90(tile: np.ndarray) -> np.ndarray:
    """Rotate tile by 90 degrees clockwise."""
    return np.rot90(tile, k=-1)


# ===========================================================================
# Split definition
# ===========================================================================

def get_split_indices(
    all_inlines: np.ndarray,
    train_start: int,
    train_end: int,
    test_start: int,
    test_end: int,
) -> tuple[list[int], list[int]]:
    """Return (train_indices, test_indices) into the volume's inline axis."""
    train_idx = [
        i for i, il in enumerate(all_inlines)
        if train_start <= il <= train_end
    ]
    test_idx = [
        i for i, il in enumerate(all_inlines)
        if test_start <= il <= test_end
    ]
    return train_idx, test_idx


# ===========================================================================
# Main pipeline
# ===========================================================================

def process_split(
    volume: np.ndarray,
    indices: list[int],
    split_name: str,
    out_dir: Path,
    tile_size: int,
    target_size: int,
    stride: int | None,
    rotate_90: bool,
    save_npy: bool,
    save_png: bool,
) -> None:
    """Extract, resize and save tiles for one split (train or test)."""
    split_dir = out_dir / split_name
    if save_npy:
        (split_dir / "npy").mkdir(parents=True, exist_ok=True)
    if save_png:
        (split_dir / "png").mkdir(parents=True, exist_ok=True)

    global_tile_idx = 0

    for idx in tqdm(indices, desc=f"Processing {split_name}"):
        raw_slice  = volume[idx]                         # (n_xlines, n_samples)
        norm_slice = normalise_slice(raw_slice)           # uint8

        tiles = extract_tiles_from_slice(norm_slice, tile_size=tile_size, stride=stride)

        for tile in tiles:
            if rotate_90:
                tile = rotate_tile_90(tile)

            resized = resize_tile(tile, target_size=target_size)

            if save_npy:
                np_path = split_dir / "npy" / f"tile_{global_tile_idx:06d}.npy"
                np.save(np_path, resized)

            if save_png:
                png_path = split_dir / "png" / f"tile_{global_tile_idx:06d}.png"
                Image.fromarray(resized, mode="L").save(png_path)

            global_tile_idx += 1

    print(
        f"  [{split_name}] {len(indices)} inlines → "
        f"{global_tile_idx} tiles saved to {split_dir}"
    )


def run(args: argparse.Namespace) -> None:
    # ------------------------------------------------------------------
    # 1. Load volume
    # ------------------------------------------------------------------
    print("Loading seismic volume …")
    if args.segy:
        volume, all_inlines = load_segy(args.segy)
    elif args.npy:
        volume = load_npy(args.npy)
        n_inlines = volume.shape[0]
        all_inlines = np.arange(args.inline_start, args.inline_start + n_inlines)
    else:
        raise ValueError("Provide --segy or --npy.")

    print(
        f"Volume shape : {volume.shape}  "
        f"(inlines {all_inlines[0]}–{all_inlines[-1]})"
    )

    # ------------------------------------------------------------------
    # 3. Build train / test index lists
    # ------------------------------------------------------------------
    train_idx, test_idx = get_split_indices(
        all_inlines,
        train_start=args.train_start,
        train_end=args.train_end,
        test_start=args.test_start,
        test_end=args.test_end,
    )
    print(
        f"Split  →  train: {len(train_idx)} inlines, "
        f"test: {len(test_idx)} inlines"
    )
    print(
        f"Tile config  →  extract {args.tile_size}×{args.tile_size}, "
        f"resize to {args.target_size}×{args.target_size}, "
        f"stride={args.stride or args.tile_size}"
    )

    # ------------------------------------------------------------------
    # 4. Extract, resize and save
    # ------------------------------------------------------------------
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    process_split(
        volume,
        train_idx,
        "train",
        out_dir,
        tile_size=args.tile_size,
        target_size=args.target_size,
        stride=args.stride,
        rotate_90=args.rotate_90,
        save_npy=args.save_npy,
        save_png=args.save_png,
    )
    process_split(
        volume,
        test_idx,
        "test",
        out_dir,
        tile_size=args.tile_size,
        target_size=args.target_size,
        stride=args.stride,
        rotate_90=args.rotate_90,
        save_npy=args.save_npy,
        save_png=args.save_png,
    )

    print("Done.")


# ===========================================================================
# CLI
# ===========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract 240×240 seismic tiles from the F3 Demo 2023 dataset "
            "and resize them to 256×256."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Input source (mutually exclusive) --------------------------------
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--segy", metavar="FILE", help="Path to SEG-Y file.")
    src.add_argument(
        "--npy",
        metavar="FILE",
        help="Path to pre-saved NumPy volume (.npy), shape (IL, XL, T).",
    )

    # --- Output -----------------------------------------------------------
    parser.add_argument(
        "--out",
        default="tiles",
        metavar="DIR",
        help="Output root directory.",
    )
    parser.add_argument(
        "--save-npy",
        action="store_true",
        default=True,
        help="Save each tile as a .npy file.",
    )
    parser.add_argument(
        "--save-png",
        action="store_true",
        default=False,
        help="Also save each tile as a grayscale .png.",
    )

    # --- Tile parameters --------------------------------------------------
    parser.add_argument(
        "--tile-size",
        type=int,
        default=240,
        help="Side length (px) of the extracted tile before resizing.",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=256,
        help="Side length (px) after resizing.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help=(
            "Sliding-window stride in pixels. "
            "Defaults to --tile-size (non-overlapping)."
        ),
    )
    parser.add_argument(
        "--rotate-90",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Rotate each extracted tile by 90 degrees clockwise before resizing. "
            "Use --no-rotate-90 to disable."
        ),
    )

    # --- Train / test split -----------------------------------------------
    parser.add_argument("--train-start", type=int, default=100)
    parser.add_argument("--train-end",   type=int, default=400)
    parser.add_argument("--test-start",  type=int, default=401)
    parser.add_argument("--test-end",    type=int, default=750)

    # --- Inline numbering (NumPy path only) --------------------------------
    parser.add_argument(
        "--inline-start",
        type=int,
        default=100,
        help=(
            "First inline number when the volume was loaded from NumPy "
            "(i.e. the actual inline label of volume[0]). "
            "Ignored when --segy is used."
        ),
    )

    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
