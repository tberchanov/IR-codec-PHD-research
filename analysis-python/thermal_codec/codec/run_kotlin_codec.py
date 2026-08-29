import subprocess
from pathlib import Path

import numpy as np
from imageio.v2 import imread, imwrite
import matplotlib.pyplot as plt

from thermal_codec.data.masks.restore_dropped_pixels_by_mask import restore_dropped_pixels_by_mask
from thermal_codec.paths import KOTLIN_PROJECT_DIR, PYTHON_PROJECT_DIR


# ---- Configuration constants ----

PYTHON_PROJECT_ROOT = PYTHON_PROJECT_DIR
GRADLE_PROJECT_ROOT = KOTLIN_PROJECT_DIR

INF_MAP_PATH = ""

# INPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/obj_thermal_088/obj_thermal_088.png")
# LABELS_PATH = str(PYTHON_PROJECT_DIR / "codec/obj_thermal_088/obj_thermal_088.txt")
# CODEC_OUTPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/obj_thermal_088/decoded_not_restored.png")
# RESTORED_OUTPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/obj_thermal_088/restored.png")
# FIRST_THRESHOLD = 80.0
# SECOND_THRESHOLD = 99.0
# SIG_COEFF = 10.0
# NONSIG_COEFF = 10000.0
# OBJ_COEFF = 1.0

# INPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/inf_thermal_002/inf_thermal_002.png")
# LABELS_PATH = ""
# CODEC_OUTPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/inf_thermal_002/decoded_not_restored.png")
# RESTORED_OUTPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/inf_thermal_002/restored.png")
# FIRST_THRESHOLD = 90.0
# SECOND_THRESHOLD = 99.0
# SIG_COEFF = 1.0
# NONSIG_COEFF = 10000.0
# OBJ_COEFF = 1.0

# INPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/thermal_100/thermal_100.png")
# LABELS_PATH = ""
# CODEC_OUTPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/thermal_100/decoded_not_restored.png")
# RESTORED_OUTPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/thermal_100/restored.png")
# FIRST_THRESHOLD = 80.0
# SECOND_THRESHOLD = 99.0
# SIG_COEFF = 10.0
# NONSIG_COEFF = 10000.0
# OBJ_COEFF = 1.0

INPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/030_01_D2_th/030_01_D2_th.png")
LABELS_PATH = str(PYTHON_PROJECT_DIR / "codec/030_01_D2_th/030_01_D2_th.txt")
INF_MAP_PATH = str(PYTHON_PROJECT_DIR / "codec/030_01_D2_th/inf_map.npy")
CODEC_OUTPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/030_01_D2_th/decoded_not_restored.png")
RESTORED_OUTPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/030_01_D2_th/restored.png")
FIRST_THRESHOLD = 80.0
SECOND_THRESHOLD = 99.9
SIG_COEFF = 100000
NONSIG_COEFF = 100000.0
OBJ_COEFF = 2.0

# INPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/sample9.3758/sample9.3758.png")
# LABELS_PATH = ""
# INF_MAP_PATH = ""
# CODEC_OUTPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/sample9.3758/decoded_not_restored.png")
# RESTORED_OUTPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/sample9.3758/restored.png")
# FIRST_THRESHOLD = 80.0
# SECOND_THRESHOLD = 99.9
# SIG_COEFF = 100000.0
# NONSIG_COEFF = 100000.0
# OBJ_COEFF = 1.0



# INPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/sample9.2739/sample9.2739.png")
# INF_MAP_PATH = str(PYTHON_PROJECT_DIR / "codec/sample9.2739/inf_map.npy")
# LABELS_PATH = ""
# CODEC_OUTPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/sample9.2739/decoded_not_restored.png")
# RESTORED_OUTPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/sample9.2739/restored.png")
# FIRST_THRESHOLD = 87.0
# SECOND_THRESHOLD = 99.9
# SIG_COEFF = 1.0
# NONSIG_COEFF = 10000.0
# OBJ_COEFF = 1.0

# INPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/thermal_019/thermal_019.png")
# LABELS_PATH = str(PYTHON_PROJECT_DIR / "codec/thermal_019/thermal_019.txt")
# INF_MAP_PATH = str(PYTHON_PROJECT_DIR / "codec/thermal_019/inf_map.npy")
# CODEC_OUTPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/thermal_019/decoded_not_restored.png")
# RESTORED_OUTPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/thermal_019/restored.png")
# FIRST_THRESHOLD = 80.0
# SECOND_THRESHOLD = 99.9
# SIG_COEFF = 10000.0
# NONSIG_COEFF = 10000.0
# OBJ_COEFF = 1.0

# INPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/thermal_062/thermal_062.png")
# LABELS_PATH = str(PYTHON_PROJECT_DIR / "codec/thermal_062/thermal_062.txt")
# INF_MAP_PATH = str(PYTHON_PROJECT_DIR / "codec/thermal_062/inf_map.npy")
# CODEC_OUTPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/thermal_062/decoded_not_restored.png")
# RESTORED_OUTPUT_IMAGE = str(PYTHON_PROJECT_DIR / "codec/thermal_062/restored.png")
# FIRST_THRESHOLD = 60.0
# SECOND_THRESHOLD = 99.9
# SIG_COEFF = 10000.0
# NONSIG_COEFF = 10000.0
# OBJ_COEFF = 1.0



def run_kotlin_codec() -> None:
    """
    Run the existing Kotlin Codec via Gradle with the configured arguments.
    """
    args = (
        f"--image {INPUT_IMAGE} "
        f"--output {CODEC_OUTPUT_IMAGE} "
        f"--labels {LABELS_PATH} "
        f"--informativeness-map-path {INF_MAP_PATH} "
        f"--first-threshold {FIRST_THRESHOLD} "
        f"--second-threshold {SECOND_THRESHOLD} "
        f"--sig-coeff {SIG_COEFF} "
        f"--nonsig-coeff {NONSIG_COEFF} "
        f"--obj-coeff {OBJ_COEFF}"
    )

    cmd = ["./gradlew", "run", f"--args={args}"]

    print("Running Kotlin Codec via Gradle...")
    print(f"Working directory: {GRADLE_PROJECT_ROOT}")
    print(f"Command: {' '.join(cmd)}")

    result = subprocess.run(
        cmd,
        cwd=str(GRADLE_PROJECT_ROOT),
        capture_output=True,
        text=True,
    )

    print(result.stdout)

    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(
            f"Gradle run failed with exit code {result.returncode}.",
        )

    if not Path(CODEC_OUTPUT_IMAGE).exists():
        raise FileNotFoundError(
            f"Expected codec output image not found: {CODEC_OUTPUT_IMAGE}",
        )


def build_binary_mask_from_image(image: np.ndarray) -> np.ndarray:
    """
    Build a binary mask from the given image:
    non-zero pixels -> 0, zero pixels -> 1.
    """
    mask = (image == 0).astype(np.uint8)
    return mask


def main() -> None:
    # Step 1: run Kotlin codec
    run_kotlin_codec()

    # Step 2: load codec output image
    output_image = imread(str(CODEC_OUTPUT_IMAGE))


    # Step 3: build binary mask
    mask = build_binary_mask_from_image(output_image)

    # Step 4: restore dropped pixels using biharmonic inpainting
    restored_image = restore_dropped_pixels_by_mask(output_image, mask)


    # Step 5: save restored image
    imwrite(RESTORED_OUTPUT_IMAGE, restored_image)


if __name__ == "__main__":
    main()

    if INF_MAP_PATH:
        inf_map_path = Path(INF_MAP_PATH)
        if inf_map_path.exists():
            inf_map = np.load(inf_map_path)
            plt.figure()
            plt.imshow(inf_map, cmap="inferno")
            plt.colorbar()
            plt.title(f"Informativeness map: {inf_map_path.name}")
            plt.show()
        else:
            print(f"Informativeness map path does not exist: {inf_map_path}")


