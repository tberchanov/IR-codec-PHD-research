import sys
from pathlib import Path

from PIL import Image


def picture_to_luma(path_str):
    luma = Image.open(path_str).convert('L')
    path = Path(path_str)
    luma_path = create_luma_path(path)
    print(f"saving to: {luma_path}")
    luma.save(luma_path)


def create_luma_path(original_path):
    return original_path.parent.absolute().__str__() + "/luma_" + original_path.name


# Converts all *.png pictures to luma in `inputDir`
def picture_to_luma_in_dir(inputDir):
    for path in Path(inputDir).iterdir():
        if not path.__str__().endswith(".png"):
            continue
        picture_to_luma(path.__str__())


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m thermal_codec.data.picture_to_luma IMAGE_DIR")
    picture_to_luma_in_dir(sys.argv[1])

