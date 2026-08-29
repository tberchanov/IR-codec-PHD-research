#!/usr/bin/env python3
"""
Batch encode PNG images to JPEG 2000 while reporting encoding times.
"""

from __future__ import annotations

import argparse
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Callable, Iterable, Mapping

try:
    from PIL import Image  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Pillow is required for this script. Install it via 'pip install pillow'."
    ) from exc


_JP2_SAFE_16BIT_MODES = {"I;16", "I;16B", "I;16L"}


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Encode PNG images from a directory into JPEG 2000."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "16bit_png_samples",
        help="Directory containing PNG images (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for resulting JP2 files (default: same as input)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .jp2 files if they already exist.",
    )
    parser.add_argument(
        "--psnr",
        type=float,
        default=90.0,
        help="Target PSNR (in dB) for near-lossless mode (default: %(default)s).",
    )
    parser.add_argument(
        "--lossless",
        action="store_true",
        help="Force mathematically lossless JPEG 2000 encoding.",
    )
    return parser.parse_args(argv)


def determine_bit_depth(img: Image.Image) -> int | None:
    bitdepth = img.info.get("bitdepth")
    if bitdepth:
        return int(bitdepth)

    mode_to_bits: Mapping[str, int] = {
        "1": 1,
        "L": 8,
        "P": 8,
        "RGB": 8,
        "RGBA": 8,
        "CMYK": 8,
        "I;16": 16,
        "I;16B": 16,
        "I;16L": 16,
        "I": 32,
        "F": 32,
    }
    return mode_to_bits.get(img.mode)


def build_jp2_options(args: argparse.Namespace) -> dict:
    if args.lossless:
        return {
            "quality_mode": "rates",
            "quality_layers": [1],
            "irreversible": False,
        }
    return {
        "quality_mode": "dB",
        "quality_layers": [args.psnr],
        "irreversible": False,
    }


def measure_runtime_and_memory(action: Callable[[], None]) -> tuple[float, int]:
    tracemalloc.start()
    start = time.perf_counter()
    try:
        action()
    finally:
        elapsed = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return elapsed, peak


def decode_jp2(jp2_path: Path) -> tuple[float, int]:
    def _action() -> None:
        with Image.open(jp2_path) as img:
            img.load()

    return measure_runtime_and_memory(_action)


def decode_png(png_path: Path) -> tuple[float, int, Image.Image]:
    img = None

    def _decode_action() -> None:
        nonlocal img
        img = Image.open(png_path)
        img.load()

    decode_elapsed, decode_peak = measure_runtime_and_memory(_decode_action)
    return decode_elapsed, decode_peak, img


def encode_png_to_png(img: Image.Image, output_path: Path, overwrite: bool) -> tuple[float, int]:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output file {output_path} exists. Use --overwrite to replace it."
        )

    def _encode_action() -> None:
        img.save(output_path, format="PNG")

    return measure_runtime_and_memory(_encode_action)


def encode_png(
    png_path: Path, output_dir: Path, overwrite: bool, jp2_options: Mapping
) -> tuple[float, int, float, int]:
    output_path = output_dir / f"{png_path.stem}.jp2"
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output file {output_path} exists. Use --overwrite to replace it."
        )

    with Image.open(png_path) as img:
        img.load()  # ensures data is read before timing save call

        png_bit_depth = determine_bit_depth(img)

        if png_bit_depth == 16 and img.mode not in _JP2_SAFE_16BIT_MODES:
            img = img.convert("I;16")

        def _encode_action() -> None:
            img.save(output_path, format="JPEG2000", **jp2_options)

        encode_elapsed, encode_peak = measure_runtime_and_memory(_encode_action)

    decode_elapsed, decode_peak = decode_jp2(output_path)
    return encode_elapsed, encode_peak, decode_elapsed, decode_peak


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    jp2_options = build_jp2_options(args)

    input_dir: Path = args.input_dir
    output_dir: Path = args.output_dir or input_dir

    if not input_dir.exists():
        print(f"Input directory {input_dir} does not exist.", file=sys.stderr)
        return 1
    if not input_dir.is_dir():
        print(f"Input path {input_dir} is not a directory.", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)

    png_files = sorted(input_dir.glob("*.png"))
    if not png_files:
        print(f"No PNG files found in {input_dir}.", file=sys.stderr)
        return 1

    for png_path in png_files:
        try:
            # JPEG 2000 experiment
            encode_elapsed, encode_peak, decode_elapsed, decode_peak = encode_png(
                png_path, output_dir, args.overwrite, jp2_options
            )
            mode_desc = "lossless" if args.lossless else f"{args.psnr:.1f} dB target"
            print(
                f"{png_path.name} -> {png_path.stem}.jp2 | "
                f"enc {encode_elapsed:.4f}s / {encode_peak / 1024:.1f} KB | "
                f"dec {decode_elapsed:.4f}s / {decode_peak / 1024:.1f} KB | "
                f"{mode_desc}"
            )

            # PNG experiment: decode and re-encode
            png_decode_elapsed, png_decode_peak, decoded_img = decode_png(png_path)
            if decoded_img is not None:
                png_output_path = output_dir / f"{png_path.stem}_reencoded.png"
                png_encode_elapsed, png_encode_peak = encode_png_to_png(
                    decoded_img, png_output_path, args.overwrite
                )
                decoded_img.close()
                print(
                    f"{png_path.name} -> PNG | "
                    f"dec {png_decode_elapsed:.4f}s / {png_decode_peak / 1024:.1f} KB | "
                    f"enc {png_encode_elapsed:.4f}s / {png_encode_peak / 1024:.1f} KB | "
                    f"PNG"
                )
        except Exception as exc:
            print(f"Failed to process {png_path.name}: {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

