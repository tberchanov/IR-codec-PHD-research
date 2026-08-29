"""Sweep JPEG quality settings using the reference libjpeg `cjpeg` encoder.

`cjpeg` is an external binary (libjpeg / jpeg-9f). Point CJPEG_BIN at your
build, e.g.:

    CJPEG_BIN=~/Projects/jpeg-9f/cjpeg python -m thermal_codec.codec.run_cjpeg
"""

import os
import subprocess
import sys

#: Path to the external `cjpeg` binary; override with the CJPEG_BIN env var.
CJPEG_BIN = os.environ.get("CJPEG_BIN", "cjpeg")

DEFAULT_INPUT = "template128.bmp"
DEFAULT_OUTPUT_DIR = "cjpeg_qualities"


def compress(input_pic_path, outputs_dir, from_quality=100, to_quality=100, step=1):
    """Encode `input_pic_path` once per quality level into `outputs_dir`."""
    # ./cjpeg -quality 80 -outfile pic-test-80.jpg pic.bmp
    for quality in range(from_quality, to_quality + 1, step):
        subprocess.run([
            "sh", CJPEG_BIN,
            "-quality", quality.__str__(),
            "-outfile", f"{outputs_dir}/{outputs_dir}_{quality}.jpg",
            input_pic_path
        ])


if __name__ == '__main__':
    source = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT
    target = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT_DIR
    os.makedirs(target, exist_ok=True)
    compress(source, target)
