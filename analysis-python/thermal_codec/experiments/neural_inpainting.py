"""Baseline: inpaint a masked region with Stable Diffusion XL.

Used as a qualitative reference point against the biharmonic inpainting that
the codec uses to restore excluded mini-segments. The model weights are
downloaded from the Hugging Face Hub on first run (several GB) and are not
redistributed here.

    python -m thermal_codec.experiments.neural_inpainting
"""

import matplotlib.pyplot as plt
import torch
from diffusers import AutoPipelineForInpainting
from diffusers.utils import load_image

MODEL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
IMAGE_URL = ("https://raw.githubusercontent.com/CompVis/latent-diffusion/main/"
             "data/inpainting_examples/overture-creations-5sI6fQgYIuo.png")
MASK_URL = ("https://raw.githubusercontent.com/CompVis/latent-diffusion/main/"
            "data/inpainting_examples/overture-creations-5sI6fQgYIuo_mask.png")
PROMPT = "a tiger sitting on a park bench"


def run_neural_inpainting(device: str = "cpu") -> None:
    """Inpaint the sample image and plot original, mask and result side by side."""
    pipe = AutoPipelineForInpainting.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, variant="fp16"
    )
    if device != "cpu":
        pipe = pipe.to(device)

    original_image = load_image(IMAGE_URL).resize((1024, 1024))
    mask_image = load_image(MASK_URL).resize((1024, 1024))

    inpainted_image = pipe(
        prompt=PROMPT,
        image=original_image,
        mask_image=mask_image,
        guidance_scale=8.0,
        num_inference_steps=20,  # steps between 15 and 30 work well for us
        strength=0.99,  # make sure to use `strength` below 1.0
        generator=torch.Generator(device=device).manual_seed(0),
    ).images[0]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, image, title, cmap in (
        (axes[0], original_image, "Original Image", None),
        (axes[1], mask_image, "Mask", "gray"),
        (axes[2], inpainted_image, "Inpainted Image", None),
    ):
        ax.imshow(image, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    run_neural_inpainting()
