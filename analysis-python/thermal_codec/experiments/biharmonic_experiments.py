"""
biharmonic_experiments.py
=========================

This script introduces the biharmonic equation and demonstrates how the
biharmonic inpainting algorithm can restore missing pixel data in an image,
including two 3D surface visualizations:

1. A patch reconstructed purely from its boundary values (illustrating the
   fourth-order PDE smoothing effect).
2. A border-adjacent patch where an interior square is erased and restored,
   showing the inpainting result over the missing region.

Overview
--------
The *biharmonic equation* is the fourth-order partial differential equation

    Δ² u = 0,

where Δ is the Laplace operator. In the context of image inpainting, `u`
represents the pixel intensities we wish to reconstruct in a damaged or missing
region. Solving the biharmonic equation subject to boundary conditions on the
known pixels yields a smoothly varying solution that respects curvature, making
it well-suited for filling in large, smooth regions while avoiding sharp
artifacts.

In discrete settings, the PDE is approximated using finite differences on a
pixel grid. Libraries such as scikit-image provide optimized solvers that treat
image inpainting as a biharmonic boundary value problem.

What this script does
---------------------
1. Load a sample RGB image.
2. Create a square mask to simulate a missing region.
3. Apply `skimage.restoration.inpaint_biharmonic` to recover the masked area.
4. Visualize the original image, the corrupted image, the inpainted result,
   and the reconstruction error.

To run the script:
    python -m thermal_codec.experiments.biharmonic_experiments

Output figures are saved to the `output_biharmonic_inpainting` directory:

- `biharmonic_inpainting_demo.png`: 2D visualization of the inpainting workflow.
- `biharmonic_patch_surface.png`: Static 3D surface comparison for the boundary-only reconstruction.
- `biharmonic_patch_surface.html`: Interactive 3D surface you can rotate in the browser (Plotly required).
- `biharmonic_patch_comparison.png`: 2D image comparison of original vs restored patch (boundary reconstruction).
- `biharmonic_border_patch_surface.png`: Static 3D surfaces for original, damaged, and reconstructed border patch.
- `biharmonic_border_patch_surface.html`: Interactive 3D surfaces (three panels) for the border patch experiment.
- `biharmonic_border_patch_comparison.png`: 2D image comparison of original vs restored border patch (near border).
- `biharmonic_border_patch_surface2.png`: Static 3D surfaces for a second patch positioned on a gradient-rich region.
- `biharmonic_border_patch_surface2.html`: Interactive 3D surfaces for the gradient-focused experiment.
- `biharmonic_border_patch_comparison2.png`: 2D image comparison of original vs restored border patch (gradient region).
- `biharmonic_border_patch_surface3.png`: Static 3D surfaces for a homogeneous patch experiment.
- `biharmonic_border_patch_surface3.html`: Interactive 3D surfaces for the homogeneous experiment.
- `biharmonic_border_patch_comparison3.png`: 2D image comparison of original vs restored border patch (homogeneous region).
- `biharmonic_border_patch_comparison_dual.png`: Original vs Restored with both segments in one image per panel; red box = gradient segment, green box = homogeneous segment.
"""

from __future__ import annotations

import pathlib

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from skimage import img_as_float
from skimage.io import imread
from skimage.restoration import inpaint_biharmonic

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:  # pragma: no cover - optional dependency
    go = None
    make_subplots = None

# Scale factor for text labels (20% increase)
_FONT_SCALE = 1.2

# Maximum pixel value for the 16-bit grayscale sample image.
# Images are loaded as floats in [0, 1], so multiply by this to get
# original 16-bit gray levels for RMSD and 3D visualizations.
PIXEL_MAX_16BIT = 65535.0

# JavaScript to sync camera across scene, scene2, scene3 (injected into 3-panel 3D HTML)
_PLOTLY_3D_CAMERA_SYNC_SCRIPT = r"""
<script>
(function() {
  var gd = document.getElementsByClassName('plotly-graph-div')[0];
  if (!gd || !gd.layout || !gd.layout.scene) return;
  function sceneUpdated(eventData) {
    var k;
    for (k in eventData) if (k === 'scene' || k.indexOf('scene.') === 0) return 'scene';
    for (k in eventData) if (k === 'scene2' || k.indexOf('scene2.') === 0) return 'scene2';
    for (k in eventData) if (k === 'scene3' || k.indexOf('scene3.') === 0) return 'scene3';
    return null;
  }
  var syncing = false;
  gd.on('plotly_relayout', function(eventData) {
    if (syncing) return;
    var updated = sceneUpdated(eventData);
    if (!updated) return;
    var cam = gd.layout[updated] && gd.layout[updated].camera;
    if (!cam) return;
    syncing = true;
    var update = {};
    if (updated !== 'scene') update['scene.camera'] = cam;
    if (updated !== 'scene2') update['scene2.camera'] = cam;
    if (updated !== 'scene3') update['scene3.camera'] = cam;
    Plotly.relayout(gd, update).then(function() { syncing = false; });
  });
})();
</script>
"""


def _inject_plotly_3d_camera_sync(html_path: pathlib.Path) -> None:
    """Inject JavaScript into HTML so that rotating one 3D scene rotates the other two."""
    html = html_path.read_text(encoding="utf-8")
    if _PLOTLY_3D_CAMERA_SYNC_SCRIPT.strip() in html:
        return
    if "</body>" not in html:
        return
    html = html.replace("</body>", _PLOTLY_3D_CAMERA_SYNC_SCRIPT + "\n</body>")
    html_path.write_text(html, encoding="utf-8")


def describe_biharmonic_inpainting() -> str:
    """Return a concise explanation of the biharmonic model for logging."""
    return (
        "Biharmonic inpainting treats the unknown pixels as a biharmonic field "
        "Δ²u = 0, using known pixels on the mask boundary as constraints. "
        "The resulting solution preserves smooth intensity transitions and "
        "avoids over-fitting to noise, which is useful for reconstructing "
        "large, smoothly varying regions such as skies or skin."
    )


def generate_mask(shape: tuple[int, int], square_size: int = 100) -> np.ndarray:
    """
    Create a binary mask with a central missing square.

    Parameters
    ----------
    shape:
        Height and width of the mask.
    square_size:
        Side length of the central square to mask.
    """
    mask = np.zeros(shape, dtype=bool)
    center_y, center_x = np.array(shape) // 2
    half = square_size // 2
    mask[center_y - half : center_y + half, center_x - half : center_x + half] = True
    return mask


def make_square_mask(
    shape: tuple[int, int],
    top_left: tuple[int, int],
    size: int,
) -> np.ndarray:
    """Return mask with a square region set to True."""
    mask = np.zeros(shape, dtype=bool)
    y, x = top_left
    mask[y : y + size, x : x + size] = True
    return mask


def focus_bbox_around_hole(
    patch_size: int,
    hole_top_left: tuple[int, int],
    hole_size: int,
    margin: int = 8,
) -> tuple[int, int, int, int]:
    """Return (y_lo, y_hi, x_lo, x_hi) to frame the hole with margin for 3D focus view."""
    hy, hx = hole_top_left
    y_lo = max(0, hy - margin)
    y_hi = min(patch_size, hy + hole_size + margin)
    x_lo = max(0, hx - margin)
    x_hi = min(patch_size, hx + hole_size + margin)
    return (y_lo, y_hi, x_lo, x_hi)


def extract_patch(
    image: np.ndarray,
    top_left: tuple[int, int],
    size: int,
) -> np.ndarray:
    """Return a square patch from the image starting at ``top_left``."""
    y, x = top_left
    return image[y : y + size, x : x + size]


def load_sample_image(path: str | pathlib.Path) -> np.ndarray:
    """
    Load a sample image and return it as float in [0, 1], with shape (H, W) or (H, W, C).
    For inpainting, grayscale (H, W) is expanded to (H, W, 3) so the rest of the pipeline works.
    Supports 8-bit and 16-bit images.
    """
    path = pathlib.Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Sample image not found: {path}")
    raw = imread(path)
    if raw.dtype == np.uint16:
        image = raw.astype(np.float64) / 65535.0
    elif raw.dtype == np.uint8:
        image = img_as_float(raw)
    else:
        image = img_as_float(raw)
    np.clip(image, 0.0, 1.0, out=image)
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    return image


def luminance(rgb_patch: np.ndarray) -> np.ndarray:
    """Convert RGB patch to luminance using Rec. 709 coefficients."""
    transform = np.asarray([0.2126, 0.7152, 0.0722])[None, None, :]
    return (rgb_patch * transform).sum(axis=2)


def biharmonic_patch_from_boundary(
    gray_patch: np.ndarray, boundary_width: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reconstruct the interior of a grayscale patch from its boundary values.

    Parameters
    ----------
    gray_patch:
        Grayscale image patch as floats in [0, 1].
    boundary_width:
        Number of boundary pixels to preserve as known constraints.

    Returns
    -------
    tuple of (damaged_patch, reconstructed_patch).
    """
    mask = np.ones_like(gray_patch, dtype=bool)
    mask[:boundary_width, :] = False
    mask[-boundary_width:, :] = False
    mask[:, :boundary_width] = False
    mask[:, -boundary_width:] = False

    damaged = gray_patch.copy()
    damaged[mask] = 0.0

    reconstructed = inpaint_biharmonic(damaged, mask, channel_axis=None)
    return damaged, reconstructed


def save_patch_surface_plot(
    original_patch: np.ndarray,
    reconstructed_patch: np.ndarray,
    output_path: pathlib.Path,
) -> None:
    """Visualize original and biharmonic reconstructed surfaces in 3D."""
    y_size, x_size = original_patch.shape
    x = np.arange(x_size)
    y = np.arange(y_size)
    xx, yy = np.meshgrid(x, y)

    # Display real 16-bit pixel values [0, 65535]; patches are float in [0, 1]
    scale = PIXEL_MAX_16BIT
    orig_display = original_patch * scale
    recon_display = reconstructed_patch * scale
    z_min, z_max = 0.0, PIXEL_MAX_16BIT

    fig = plt.figure(figsize=(14, 6))
    shared_cmap = "viridis"
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    surf1 = ax1.plot_surface(
        xx,
        yy,
        orig_display,
        cmap=shared_cmap,
        vmin=z_min,
        vmax=z_max,
        linewidth=0,
        antialiased=False,
    )
    ax1.set_title("Original Patch Surface")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Інтенсивність")
    ax1.set_zlim(z_min, z_max)
    fig.colorbar(surf1, ax=ax1, shrink=0.6, pad=0.1)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    surf2 = ax2.plot_surface(
        xx,
        yy,
        recon_display,
        cmap=shared_cmap,
        vmin=z_min,
        vmax=z_max,
        linewidth=0,
        antialiased=False,
    )
    ax2.set_title("Biharmonic Reconstruction from Boundary")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Інтенсивність")
    ax2.set_zlim(z_min, z_max)
    fig.colorbar(surf2, ax=ax2, shrink=0.6, pad=0.1)

    fig.suptitle(
        "Fourth-Order PDE as Surface Smoother\n"
        "Interior values determined by biharmonic equation with boundary constraints."
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)


def save_patch_surface_plotly(
    original_patch: np.ndarray,
    reconstructed_patch: np.ndarray,
    output_path: pathlib.Path,
) -> None:
    """Create an interactive Plotly visualization if Plotly is available."""
    if go is None or make_subplots is None:
        raise RuntimeError(
            "Plotly is not installed. Install it with `pip install plotly` to "
            "generate interactive figures."
        )

    y_size, x_size = original_patch.shape
    x = np.arange(x_size)
    y = np.arange(y_size)
    xx, yy = np.meshgrid(x, y)

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "surface"}, {"type": "surface"}]],
        subplot_titles=(
            "Original Patch Surface",
            "Biharmonic Reconstruction",
        ),
    )

    # Display real 16-bit pixel values [0, 65535]; patches are float in [0, 1]
    scale = PIXEL_MAX_16BIT
    shared_zmin, shared_zmax = 0.0, PIXEL_MAX_16BIT
    fig.add_trace(
        go.Surface(
            x=xx,
            y=yy,
            z=original_patch * scale,
            colorscale="Viridis",
            cmin=shared_zmin,
            cmax=shared_zmax,
            showscale=True,
            colorbar=dict(
                title=dict(text="Інтенсивність", font=dict(size=round(12 * 1.6))),
                tickfont=dict(size=round(12 * 1.6)),
            ),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Surface(
            x=xx,
            y=yy,
            z=reconstructed_patch * scale,
            colorscale="Viridis",
            cmin=shared_zmin,
            cmax=shared_zmax,
            showscale=True,
            colorbar=dict(
                title=dict(text="Інтенсивність", font=dict(size=round(12 * 1.6))),
                tickfont=dict(size=round(12 * 1.6)),
            ),
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title=(
            "Fourth-Order PDE as Surface Smoother<br>"
            "Rotate to inspect how biharmonic interpolation behaves."
        ),
        scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Інтенсивність"),
        scene2=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Інтенсивність"),
        autosize=True,
        template="plotly_white",
        title_font=dict(size=round(14 * _FONT_SCALE)),
        font=dict(size=round(12 * _FONT_SCALE)),
    )

    fig.write_html(str(output_path), include_plotlyjs="cdn", full_html=True)


def save_border_patch_surface_plot(
    original_patch: np.ndarray,
    damaged_patch: np.ndarray,
    reconstructed_patch: np.ndarray,
    output_path: pathlib.Path,
    title_suffix: str = "",
    focus_bbox: tuple[int, int, int, int] | None = None,
) -> None:
    """Save Matplotlib 3D surfaces for original, damaged, and inpainted patches.

    focus_bbox : optional (y_lo, y_hi, x_lo, x_hi)
        When set, only this region is plotted so damaged/restored segment is in focus.
        Axes show the cropped coordinate range.
    """
    y_size, x_size = original_patch.shape
    if focus_bbox is not None:
        y_lo, y_hi, x_lo, x_hi = focus_bbox
        y_lo = max(0, y_lo)
        x_lo = max(0, x_lo)
        y_hi = min(y_size, y_hi)
        x_hi = min(x_size, x_hi)
        original_patch = original_patch[y_lo:y_hi, x_lo:x_hi]
        damaged_patch = damaged_patch[y_lo:y_hi, x_lo:x_hi]
        reconstructed_patch = reconstructed_patch[y_lo:y_hi, x_lo:x_hi]
        y_size, x_size = original_patch.shape
        x = np.arange(x_lo, x_lo + x_size)
        y = np.arange(y_lo, y_lo + y_size)
    else:
        x = np.arange(x_size)
        y = np.arange(y_size)
    xx, yy = np.meshgrid(x, y)

    # Display real 16-bit pixel values [0, 65535]; patches are float in [0, 1]
    scale = PIXEL_MAX_16BIT
    z_min, z_max = 0.0, PIXEL_MAX_16BIT
    shared_cmap = "viridis"

    fig = plt.figure(figsize=(18, 6))
    axes = [
        fig.add_subplot(1, 3, i + 1, projection="3d")
        for i in range(3)
    ]

    surfaces = [
        (axes[0], original_patch * scale, "Original Patch Surface"),
        (axes[1], damaged_patch * scale, "Damaged Patch Surface"),
        (axes[2], reconstructed_patch * scale, "Inpainted Patch Surface"),
    ]

    for ax, surface, title in surfaces:
        surf = ax.plot_surface(
            xx,
            yy,
            surface,
            cmap=shared_cmap,
            vmin=z_min,
            vmax=z_max,
            linewidth=0,
            antialiased=False,
        )
        ax.set_title(title)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Інтенсивність")
        ax.set_zlim(z_min, z_max)
        fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1)

    title = "Biharmonic Inpainting of Border Patch"
    if title_suffix:
        title += f" ({title_suffix})"
    fig.suptitle(
        f"{title}\n"
        "Zeroed region reconstructed by solving Δ²u = 0 in the mask."
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)


def save_border_patch_surface_plotly(
    original_patch: np.ndarray,
    damaged_patch: np.ndarray,
    reconstructed_patch: np.ndarray,
    output_path: pathlib.Path,
    title_suffix: str = "",
    focus_bbox: tuple[int, int, int, int] | None = None,
) -> None:
    """Create interactive Plotly surfaces for original, damaged, and inpainted patches.

    focus_bbox : optional (y_lo, y_hi, x_lo, x_hi)
        When set, only this region is plotted so damaged/restored segment is in focus.
    """
    if go is None or make_subplots is None:
        raise RuntimeError(
            "Plotly is not installed. Install it with `pip install plotly` to "
            "generate interactive figures."
        )

    y_size, x_size = original_patch.shape
    if focus_bbox is not None:
        y_lo, y_hi, x_lo, x_hi = focus_bbox
        y_lo = max(0, y_lo)
        x_lo = max(0, x_lo)
        y_hi = min(y_size, y_hi)
        x_hi = min(x_size, x_hi)
        original_patch = original_patch[y_lo:y_hi, x_lo:x_hi]
        damaged_patch = damaged_patch[y_lo:y_hi, x_lo:x_hi]
        reconstructed_patch = reconstructed_patch[y_lo:y_hi, x_lo:x_hi]
        y_size, x_size = original_patch.shape
        x = np.arange(x_lo, x_lo + x_size)
        y = np.arange(y_lo, y_lo + y_size)
    else:
        x = np.arange(x_size)
        y = np.arange(y_size)
    xx, yy = np.meshgrid(x, y)

    # Display real 16-bit pixel values [0, 65535]; patches are float in [0, 1]
    scale = PIXEL_MAX_16BIT
    shared_zmin, shared_zmax = 0.0, PIXEL_MAX_16BIT
    shared_colorscale = "Viridis"

    fig = make_subplots(
        rows=1,
        cols=3,
        specs=[[{"type": "surface"}] * 3],
        subplot_titles=(
            "Original Patch Surface",
            "Damaged Patch Surface",
            "Inpainted Patch Surface",
        ),
    )

    traces = [
        (
            go.Surface(
                x=xx,
                y=yy,
                z=original_patch * scale,
                colorscale=shared_colorscale,
                cmin=shared_zmin,
                cmax=shared_zmax,
                showscale=True,
                colorbar=dict(
                title=dict(text="Інтенсивність", font=dict(size=round(12 * 1.6))),
                tickfont=dict(size=round(12 * 1.6)),
            ),
            ),
            1,
        ),
        (
            go.Surface(
                x=xx,
                y=yy,
                z=damaged_patch * scale,
                colorscale=shared_colorscale,
                cmin=shared_zmin,
                cmax=shared_zmax,
                showscale=True,
                colorbar=dict(
                title=dict(text="Інтенсивність", font=dict(size=round(12 * 1.6))),
                tickfont=dict(size=round(12 * 1.6)),
            ),
            ),
            2,
        ),
        (
            go.Surface(
                x=xx,
                y=yy,
                z=reconstructed_patch * scale,
                colorscale=shared_colorscale,
                cmin=shared_zmin,
                cmax=shared_zmax,
                showscale=True,
                colorbar=dict(
                title=dict(text="Інтенсивність", font=dict(size=round(12 * 1.6))),
                tickfont=dict(size=round(12 * 1.6)),
            ),
            ),
            3,
        ),
    ]

    for trace, col in traces:
        fig.add_trace(trace, row=1, col=col)

    title = "Biharmonic Inpainting of Zeroed Region"
    if title_suffix:
        title += f" ({title_suffix})"
    fig.update_layout(
        title=(
            f"{title}<br>"
            "Rotate one surface to inspect; all three views stay synchronized."
        ),
        scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Інтенсивність"),
        scene2=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Інтенсивність"),
        scene3=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Інтенсивність"),
        autosize=True,
        template="plotly_white",
        title_font=dict(size=round(14 * _FONT_SCALE)),
        font=dict(size=round(12 * _FONT_SCALE)),
    )

    fig.write_html(str(output_path), include_plotlyjs="cdn", full_html=True)
    _inject_plotly_3d_camera_sync(output_path)


def save_patch_image_comparison(
    original_patch: np.ndarray,
    reconstructed_patch: np.ndarray,
    output_path: pathlib.Path,
    title: str = "Patch Comparison",
    restoration_top_left: tuple[int, int] | None = None,
    restoration_size: int | None = None,
) -> None:
    """
    Save a 2D image comparison of original and reconstructed patches.

    Parameters
    ----------
    original_patch:
        Original patch image (grayscale or RGB).
    reconstructed_patch:
        Reconstructed patch image (grayscale or RGB).
    output_path:
        Path to save the comparison image.
    title:
        Title for the figure.
    restoration_top_left:
        Optional (row, col) of the restoration region top-left within the patch.
    restoration_size:
        Optional side length of the square restoration region. Used only if
        restoration_top_left is also provided.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    ax_original, ax_reconstructed = axes

    # Determine if grayscale or RGB
    is_grayscale = len(original_patch.shape) == 2

    if is_grayscale:
        ax_original.imshow(original_patch, cmap="gray", vmin=0, vmax=1)
        ax_reconstructed.imshow(reconstructed_patch, cmap="gray", vmin=0, vmax=1)
    else:
        ax_original.imshow(original_patch)
        ax_reconstructed.imshow(reconstructed_patch)

    # Red square highlight around restoration region on both panels
    if restoration_top_left is not None and restoration_size is not None:
        ry, rx = restoration_top_left
        rect_kw = dict(linewidth=2, edgecolor="red", facecolor="none")
        ax_original.add_patch(
            Rectangle((rx, ry), restoration_size, restoration_size, **rect_kw)
        )
        ax_reconstructed.add_patch(
            Rectangle((rx, ry), restoration_size, restoration_size, **rect_kw)
        )

    ax_original.set_title("Original Patch")
    ax_original.axis("off")

    ax_reconstructed.set_title("Restored Patch")
    ax_reconstructed.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_dual_segment_comparison(
    original_patch: np.ndarray,
    restored_patch: np.ndarray,
    gradient_hole_top_left: tuple[int, int],
    gradient_hole_size: int,
    homogeneous_hole_top_left: tuple[int, int],
    homogeneous_hole_size: int,
    output_path: pathlib.Path,
    title: str = "Gradient and homogeneous segments: Original vs Restored",
) -> None:
    """
    Save one figure with two panels (Original Patch | Restored Patch). Each panel
    is a single image (one sample) with two bounding boxes: red = gradient
    segment, green = homogeneous segment.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    ax_orig, ax_rest = axes

    ax_orig.imshow(original_patch, cmap="gray", vmin=0, vmax=1)
    ax_rest.imshow(restored_patch, cmap="gray", vmin=0, vmax=1)

    # Red box: gradient segment
    g_ry, g_rx = gradient_hole_top_left
    for ax in (ax_orig, ax_rest):
        ax.add_patch(
            Rectangle(
                (g_rx, g_ry),
                gradient_hole_size,
                gradient_hole_size,
                linewidth=2,
                edgecolor="red",
                facecolor="none",
            )
        )

    # Green box: homogeneous segment
    h_ry, h_rx = homogeneous_hole_top_left
    for ax in (ax_orig, ax_rest):
        ax.add_patch(
            Rectangle(
                (h_rx, h_ry),
                homogeneous_hole_size,
                homogeneous_hole_size,
                linewidth=2,
                edgecolor="green",
                facecolor="none",
            )
        )

    ax_orig.set_title("Original Patch")
    ax_orig.axis("off")
    ax_rest.set_title("Restored Patch")
    ax_rest.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Load data, perform inpainting, and save the visualization."""
    # Increase all text labels font size by 20%
    for key in (
        "font.size",
        "axes.titlesize",
        "axes.labelsize",
        "figure.titlesize",
        "xtick.labelsize",
        "ytick.labelsize",
        "legend.fontsize",
    ):
        try:
            v = plt.rcParams[key]
            if isinstance(v, (int, float)):
                plt.rcParams[key] = v * 1.2
        except KeyError:
            pass

    print(describe_biharmonic_inpainting())

    # Load sample image (float [0, 1]); grayscale is expanded to 3 channels for the pipeline.
    sample_image_path = pathlib.Path(__file__).resolve().parent / "16bit_png_samples" / "sample9.2739.png"
    image = load_sample_image(sample_image_path)

    # Build a square mask that affects all channels.
    mask = generate_mask(image.shape[:2], square_size=120)

    # Apply mask to create a damaged image.
    damaged = image.copy()
    damaged[mask] = 0.0

    # Perform biharmonic inpainting across RGB channels.
    inpainted = inpaint_biharmonic(damaged, mask, channel_axis=-1)

    # Compute reconstruction error for visualization.
    error_map = np.linalg.norm(image - inpainted, axis=2)

    # Prepare output_biharmonic_inpainting directory.
    output_dir = pathlib.Path("output_biharmonic_inpainting")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "biharmonic_inpainting_demo.png"

    # Plot results.
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    ax_original, ax_damaged, ax_inpainted, ax_error = axes.flatten()

    ax_original.imshow(image)
    ax_original.set_title("Original Image")
    ax_original.axis("off")

    ax_damaged.imshow(damaged)
    ax_damaged.set_title("Damaged Image (Mask Applied)")
    ax_damaged.axis("off")

    ax_inpainted.imshow(inpainted)
    ax_inpainted.set_title("Biharmonic Inpainted")
    ax_inpainted.axis("off")

    error_im = ax_error.imshow(error_map, cmap="inferno")
    ax_error.set_title("Residual Error ‖u* - u‖")
    ax_error.axis("off")
    fig.colorbar(error_im, ax=ax_error, fraction=0.046, pad=0.04, label="Error magnitude")

    fig.suptitle(
        "Biharmonic Inpainting Demo\n"
        "Unknown pixels solved from Δ²u = 0 with boundary conditions from known data."
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    print(f"Visualization saved to: {output_path}")

    # -- Biharmonic reconstruction of a small patch for 3D visualization ---
    patch_top_left = (0, 0)
    patch_size = 80
    boundary_width = 2

    patch_rgb = extract_patch(image, patch_top_left, patch_size)
    patch_gray = luminance(patch_rgb)
    _, reconstructed_patch = biharmonic_patch_from_boundary(
        patch_gray, boundary_width=boundary_width
    )

    surface_output_path = output_dir / "biharmonic_patch_surface.png"
    save_patch_surface_plot(
        original_patch=patch_gray,
        reconstructed_patch=reconstructed_patch,
        output_path=surface_output_path,
    )
    rmse = np.sqrt(np.mean((patch_gray - reconstructed_patch) ** 2))
    rmse_16bit = rmse * PIXEL_MAX_16BIT
    print(f"Patch surface visualization saved to: {surface_output_path}")
    print(
        f"Patch RMSD (biharmonic reconstruction vs original, 16-bit): {rmse_16bit:.4f} "
        f"using boundary width {boundary_width}px."
    )

    # Save 2D patch image comparison (restoration = interior, boundary preserved)
    patch_image_path = output_dir / "biharmonic_patch_comparison.png"
    save_patch_image_comparison(
        original_patch=patch_gray,
        reconstructed_patch=reconstructed_patch,
        output_path=patch_image_path,
        title="Boundary Reconstruction: Original vs Restored Patch",
        restoration_top_left=(boundary_width, boundary_width),
        restoration_size=patch_size - 2 * boundary_width,
    )
    print(f"Patch image comparison saved to: {patch_image_path}")

    if go is not None:
        surface_html_path = output_dir / "biharmonic_patch_surface.html"
        try:
            save_patch_surface_plotly(
                original_patch=patch_gray,
                reconstructed_patch=reconstructed_patch,
                output_path=surface_html_path,
            )
            print(
                "Interactive patch surface saved to: "
                f"{surface_html_path} (open in a browser to rotate)."
            )
        except Exception as exc:  # pragma: no cover - diagnostic output_biharmonic_inpainting
            print(f"Failed to create interactive Plotly figure: {exc}")
    else:
        print(
            "Plotly is not installed; skip interactive surface. "
            "Install with `pip install plotly` for browser-based 3D rotation."
        )

    # -- Border patch experiment: zeroed region near edge and biharmonic repair --
    border_patch_top_left = (40, 40)
    border_patch_size = 96
    hole_top_left = (8, 4)
    hole_size = 8

    border_patch_rgb = extract_patch(image, border_patch_top_left, border_patch_size)
    missing_mask = make_square_mask(border_patch_rgb.shape[:2], hole_top_left, hole_size)
    border_damaged_rgb = border_patch_rgb.copy()
    border_damaged_rgb[missing_mask] = 0.0
    border_inpainted_rgb = inpaint_biharmonic(
        border_damaged_rgb, missing_mask, channel_axis=-1
    )

    border_patch_gray = luminance(border_patch_rgb)
    border_damaged_gray = luminance(border_damaged_rgb)
    border_inpainted_gray = luminance(border_inpainted_rgb)

    border_focus = focus_bbox_around_hole(
        border_patch_size, hole_top_left, hole_size, margin=8
    )
    border_surface_path = output_dir / "biharmonic_border_patch_surface.png"
    save_border_patch_surface_plot(
        original_patch=border_patch_gray,
        damaged_patch=border_damaged_gray,
        reconstructed_patch=border_inpainted_gray,
        output_path=border_surface_path,
        title_suffix="Near Border",
        focus_bbox=border_focus,
    )
    border_rmse = np.sqrt(np.mean((border_patch_gray - border_inpainted_gray) ** 2))
    border_rmse_16bit = border_rmse * PIXEL_MAX_16BIT
    print(f"Border patch static surfaces saved to: {border_surface_path}")
    print(
        f"Border patch RMSD (inpainted vs original, 16-bit): {border_rmse_16bit:.4f} "
        f"with hole origin {hole_top_left} and size {hole_size}px."
    )

    # Save 2D patch image comparison
    border_image_path = output_dir / "biharmonic_border_patch_comparison.png"
    save_patch_image_comparison(
        original_patch=border_patch_gray,
        reconstructed_patch=border_inpainted_gray,
        output_path=border_image_path,
        title="Border Patch: Original vs Restored (Near Border)",
        restoration_top_left=hole_top_left,
        restoration_size=hole_size,
    )
    print(f"Border patch image comparison saved to: {border_image_path}")

    if go is not None:
        border_surface_html = output_dir / "biharmonic_border_patch_surface.html"
        try:
            save_border_patch_surface_plotly(
                original_patch=border_patch_gray,
                damaged_patch=border_damaged_gray,
                reconstructed_patch=border_inpainted_gray,
                output_path=border_surface_html,
                title_suffix="Near Border",
                focus_bbox=border_focus,
            )
            print(
                "Border patch interactive surfaces saved to: "
                f"{border_surface_html} (open in a browser to rotate)."
            )
        except Exception as exc:  # pragma: no cover - diagnostic output_biharmonic_inpainting
            print(f"Failed to create border patch Plotly figure: {exc}")
    else:
        print(
            "Plotly not installed; border patch interactive surface skipped. "
            "Install with `pip install plotly` to enable."
        )

    # -- Second border patch on gradient-rich region --
    gradient_patch_top_left = (
        0, # top
        0 # left
    )
    gradient_patch_size = 96
    gradient_hole_top_left = (
        55, # top
        57 # left
    )
    gradient_hole_size = 8

    gradient_patch_rgb = extract_patch(
        image, gradient_patch_top_left, gradient_patch_size
    )
    gradient_missing_mask = make_square_mask(
        gradient_patch_rgb.shape[:2], gradient_hole_top_left, gradient_hole_size
    )
    gradient_damaged_rgb = gradient_patch_rgb.copy()
    gradient_damaged_rgb[gradient_missing_mask] = 0.0
    gradient_inpainted_rgb = inpaint_biharmonic(
        gradient_damaged_rgb, gradient_missing_mask, channel_axis=-1
    )

    gradient_patch_gray = luminance(gradient_patch_rgb)
    gradient_damaged_gray = luminance(gradient_damaged_rgb)
    gradient_inpainted_gray = luminance(gradient_inpainted_rgb)

    gradient_focus = focus_bbox_around_hole(
        gradient_patch_size, gradient_hole_top_left, gradient_hole_size, margin=8
    )
    gradient_surface_path = output_dir / "biharmonic_border_patch_surface2.png"
    save_border_patch_surface_plot(
        original_patch=gradient_patch_gray,
        damaged_patch=gradient_damaged_gray,
        reconstructed_patch=gradient_inpainted_gray,
        output_path=gradient_surface_path,
        title_suffix="Gradient Region",
        focus_bbox=gradient_focus,
    )
    gradient_rmse = np.sqrt(
        np.mean((gradient_patch_gray - gradient_inpainted_gray) ** 2)
    )
    gradient_rmse_16bit = gradient_rmse * PIXEL_MAX_16BIT
    # RMSD restricted to the damaged/restored gradient segment (hole only)
    gradient_hole_mask = make_square_mask(
        gradient_patch_gray.shape, gradient_hole_top_left, gradient_hole_size
    )
    gradient_segment_rmsd = np.sqrt(
        np.mean(
            (
                gradient_patch_gray[gradient_hole_mask]
                - gradient_inpainted_gray[gradient_hole_mask]
            )
            ** 2
        )
    )
    print(f"Gradient patch static surfaces saved to: {gradient_surface_path}")
    print(
        f"Gradient patch RMSD (inpainted vs original, 16-bit): {gradient_rmse_16bit:.4f} "
        f"with hole origin {gradient_hole_top_left} and size {gradient_hole_size}px."
    )
    gradient_segment_rmsd_16bit = gradient_segment_rmsd * PIXEL_MAX_16BIT
    print(
        f"Gradient segment RMSD (hole only, 16-bit): {gradient_segment_rmsd_16bit:.4f} "
        f"with hole origin {gradient_hole_top_left} and size {gradient_hole_size}px."
    )

    # Save 2D patch image comparison
    gradient_image_path = output_dir / "biharmonic_border_patch_comparison2.png"
    save_patch_image_comparison(
        original_patch=gradient_patch_gray,
        reconstructed_patch=gradient_inpainted_gray,
        output_path=gradient_image_path,
        title="Border Patch: Original vs Restored (Gradient Region)",
        restoration_top_left=gradient_hole_top_left,
        restoration_size=gradient_hole_size,
    )
    print(f"Gradient patch image comparison saved to: {gradient_image_path}")

    if go is not None:
        gradient_surface_html = output_dir / "biharmonic_border_patch_surface2.html"
        try:
            save_border_patch_surface_plotly(
                original_patch=gradient_patch_gray,
                damaged_patch=gradient_damaged_gray,
                reconstructed_patch=gradient_inpainted_gray,
                output_path=gradient_surface_html,
                title_suffix="Gradient Region",
                focus_bbox=gradient_focus,
            )
            print(
                "Gradient patch interactive surfaces saved to: "
                f"{gradient_surface_html} (open in a browser to rotate)."
            )
        except Exception as exc:  # pragma: no cover - diagnostic output_biharmonic_inpainting
            print(f"Failed to create gradient patch Plotly figure: {exc}")
    else:
        print(
            "Plotly not installed; gradient patch interactive surface skipped. "
            "Install with `pip install plotly` to enable."
        )

    # -- Third patch experiment: segment in lower-left (area with subtle visible line) --
    homogeneous_patch_top_left = (0, 0)
    homogeneous_patch_size = border_patch_size
    homogeneous_hole_size = 8
    # Hole in lower-left of patch (green-highlight area: subtle line, not flat)
    homogeneous_hole_top_left = (
        60,  # bottom
        70,                                               # left
    )

    homogeneous_patch_rgb = extract_patch(
        image, homogeneous_patch_top_left, homogeneous_patch_size
    )
    homogeneous_missing_mask = make_square_mask(
        homogeneous_patch_rgb.shape[:2], homogeneous_hole_top_left, homogeneous_hole_size
    )
    homogeneous_damaged_rgb = homogeneous_patch_rgb.copy()
    homogeneous_damaged_rgb[homogeneous_missing_mask] = 0.0
    homogeneous_inpainted_rgb = inpaint_biharmonic(
        homogeneous_damaged_rgb, homogeneous_missing_mask, channel_axis=-1
    )

    homogeneous_patch_gray = luminance(homogeneous_patch_rgb)
    homogeneous_damaged_gray = luminance(homogeneous_damaged_rgb)
    homogeneous_inpainted_gray = luminance(homogeneous_inpainted_rgb)

    homogeneous_focus = focus_bbox_around_hole(
        homogeneous_patch_size,
        homogeneous_hole_top_left,
        homogeneous_hole_size,
        margin=8,
    )
    homogeneous_surface_path = output_dir / "biharmonic_border_patch_surface3.png"
    save_border_patch_surface_plot(
        original_patch=homogeneous_patch_gray,
        damaged_patch=homogeneous_damaged_gray,
        reconstructed_patch=homogeneous_inpainted_gray,
        output_path=homogeneous_surface_path,
        title_suffix="Homogeneous Region",
        focus_bbox=homogeneous_focus,
    )
    homogeneous_rmse = np.sqrt(
        np.mean((homogeneous_patch_gray - homogeneous_inpainted_gray) ** 2)
    )
    homogeneous_rmse_16bit = homogeneous_rmse * PIXEL_MAX_16BIT
    # RMSD restricted to the damaged/restored homogeneous segment (hole only)
    homogeneous_hole_mask = make_square_mask(
        homogeneous_patch_gray.shape, homogeneous_hole_top_left, homogeneous_hole_size
    )
    homogeneous_segment_rmsd = np.sqrt(
        np.mean(
            (
                homogeneous_patch_gray[homogeneous_hole_mask]
                - homogeneous_inpainted_gray[homogeneous_hole_mask]
            )
            ** 2
        )
    )
    homogeneous_segment_rmsd_16bit = homogeneous_segment_rmsd * PIXEL_MAX_16BIT
    print(f"Homogeneous patch static surfaces saved to: {homogeneous_surface_path}")
    print(
        "Homogeneous patch RMSD (inpainted vs original, 16-bit): "
        f"{homogeneous_rmse_16bit:.4f} with hole origin {homogeneous_hole_top_left} "
        f"and size {homogeneous_hole_size}px."
    )
    print(
        f"Homogeneous segment RMSD (hole only, 16-bit): {homogeneous_segment_rmsd_16bit:.4f} "
        f"with hole origin {homogeneous_hole_top_left} and size {homogeneous_hole_size}px."
    )

    # Save 2D patch image comparison
    homogeneous_image_path = output_dir / "biharmonic_border_patch_comparison3.png"
    save_patch_image_comparison(
        original_patch=homogeneous_patch_gray,
        reconstructed_patch=homogeneous_inpainted_gray,
        output_path=homogeneous_image_path,
        title="Border Patch: Original vs Restored (Homogeneous Region)",
        restoration_top_left=homogeneous_hole_top_left,
        restoration_size=homogeneous_hole_size,
    )
    print(f"Homogeneous patch image comparison saved to: {homogeneous_image_path}")

    # One-sample, two-segment dual comparison: both holes on same patch, one inpainting
    patch_shape = gradient_patch_rgb.shape[:2]
    combined_mask = make_square_mask(
        patch_shape, gradient_hole_top_left, gradient_hole_size
    )
    combined_mask |= make_square_mask(
        patch_shape, homogeneous_hole_top_left, homogeneous_hole_size
    )
    dual_damaged_rgb = gradient_patch_rgb.copy()
    dual_damaged_rgb[combined_mask] = 0.0
    dual_inpainted_rgb = inpaint_biharmonic(
        dual_damaged_rgb, combined_mask, channel_axis=-1
    )
    dual_original_gray = luminance(gradient_patch_rgb)
    dual_restored_gray = luminance(dual_inpainted_rgb)
    dual_comparison_path = output_dir / "biharmonic_border_patch_comparison_dual.png"
    save_dual_segment_comparison(
        original_patch=dual_original_gray,
        restored_patch=dual_restored_gray,
        gradient_hole_top_left=gradient_hole_top_left,
        gradient_hole_size=gradient_hole_size,
        homogeneous_hole_top_left=homogeneous_hole_top_left,
        homogeneous_hole_size=homogeneous_hole_size,
        output_path=dual_comparison_path,
    )
    print(f"Dual-segment comparison saved to: {dual_comparison_path}")

    if go is not None:
        homogeneous_surface_html = output_dir / "biharmonic_border_patch_surface3.html"
        try:
            save_border_patch_surface_plotly(
                original_patch=homogeneous_patch_gray,
                damaged_patch=homogeneous_damaged_gray,
                reconstructed_patch=homogeneous_inpainted_gray,
                output_path=homogeneous_surface_html,
                title_suffix="Homogeneous Region",
                focus_bbox=homogeneous_focus,
            )
            print(
                "Homogeneous patch interactive surfaces saved to: "
                f"{homogeneous_surface_html} (open in a browser to rotate)."
            )
        except Exception as exc:  # pragma: no cover - diagnostic output_biharmonic_inpainting
            print(f"Failed to create homogeneous patch Plotly figure: {exc}")
    else:
        print(
            "Plotly not installed; homogeneous patch interactive surface skipped. "
            "Install with `pip install plotly` to enable."
        )


if __name__ == "__main__":
    main()

