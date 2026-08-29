from PIL import Image
from pathlib import Path


def get_previous_divided_by_8(number):
    bits = number & 7
    return number - bits


def crop_image_to_nearest_8(image):
    width, height = image.size

    cropped_width = get_previous_divided_by_8(width)
    cropped_height = get_previous_divided_by_8(height)

    return image.crop((0, 0, cropped_width, cropped_height))


if __name__ == '__main__':
    inputDir = Path(r"OTIS_pictures")
    outputDir = Path(r"OTIS_pictures_cropped")

    for imagePath in inputDir.iterdir():
        croppedImage = crop_image_to_nearest_8(Image.open(imagePath))
        # croppedImage.save(Path(outputDir, imagePath.with_suffix(".gif").name))
        croppedImage.save(Path(outputDir, imagePath.with_suffix(".png").name))
