from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image
from thermal_codec.paths import PYTHON_PROJECT_DIR


BIT_DEPTH = 16  # bits per pixel for the provided grayscale samples


def calculate_stats(image_path: Path) -> dict[str, float]:
    with Image.open(image_path) as img:
        width, height = img.size

    raw_bits = width * height * BIT_DEPTH
    raw_bytes = raw_bits // 8
    encoded_bytes = image_path.stat().st_size

    if encoded_bytes == 0:
        raise ValueError(f"File {image_path} is empty, cannot compute ratio.")

    compression_ratio = raw_bytes / encoded_bytes

    return {
        "width": width,
        "height": height,
        "raw_bytes": raw_bytes,
        "encoded_bytes": encoded_bytes,
        "compression_ratio": compression_ratio,
    }


def format_report(image_path: Path, stats: dict[str, float]) -> str:
    return (
        f"{image_path.name} | "
        f"{stats['width']}x{stats['height']} px | "
        f"raw: {stats['raw_bytes']:,} B | "
        f"encoded: {stats['encoded_bytes']:,} B | "
        f"raw/encoded: {stats['compression_ratio']:.3f}×"
    )


def report_compression_ratios(image_paths: Iterable[str]) -> list[str]:
    reports: list[str] = []
    for path_str in image_paths:
        image_path = Path(path_str).expanduser().resolve()
        if not image_path.exists():
            raise FileNotFoundError(f"{image_path} does not exist.")

        stats = calculate_stats(image_path)
        reports.append(format_report(image_path, stats))
    return reports


def main() -> None:
    image_paths = [
        str(PYTHON_PROJECT_DIR / "16bit_jp2_samples/PIL_sample.jp2"),
        str(PYTHON_PROJECT_DIR / "16bit_jp2_samples/PIL_sample9.0.jp2"),
        str(PYTHON_PROJECT_DIR / "16bit_jp2_samples/PIL_sample9.2739.jp2"),
        str(PYTHON_PROJECT_DIR / "16bit_jp2_samples/PIL_sample9.3758.jp2"),
        str(PYTHON_PROJECT_DIR / "16bit_jp2_samples/PIL_sample9.5073.jp2"),
    ]

    for report in report_compression_ratios(image_paths):
        print(report)


if __name__ == "__main__":
    main()







