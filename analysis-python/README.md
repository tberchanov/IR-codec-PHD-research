# analysis-python — experiments and analysis (Python)

The `thermal_codec` package: everything around the Kotlin codec — driving it,
measuring it, comparing it against existing codecs, and plotting the results.

## Install

```sh
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt        # or: pip install -e .
```

`requirements.txt` lists only the packages actually imported by the code (found
by static analysis, not `pip freeze`).

**Two external dependencies are not pip-installable:**

- **`libturbojpeg`** — needed by `PyTurboJPEG`.
  macOS: `brew install jpeg-turbo`; Debian/Ubuntu: `apt install libturbojpeg`.
  Note the requirement is `PyTurboJPEG`, *not* the unrelated `turbojpeg`
  package on PyPI, which does not provide the `TurboJPEG` class.
- **`cjpeg`** — the reference libjpeg encoder used by
  `thermal_codec.codec.run_cjpeg`. Point `CJPEG_BIN` at your build.

The Stable Diffusion inpainting baseline needs `torch` and `diffusers`
(`pip install -e '.[neural]'`); nothing else in the package requires them.

## Package layout

| Subpackage | What |
|---|---|
| `thermal_codec.analysis` | Entropy, correlation, RMSD/PSNR/SSIM, informativeness binary matrices, standard-deviation stats |
| `thermal_codec.codec` | Drivers for the Kotlin codec and for JPEG 2000 / JPEG XL / JPEG reference encoders |
| `thermal_codec.data` | Dataset download, TIFF/PNG and 8→16-bit conversion, mask generation |
| `thermal_codec.experiments` | Ablation, biharmonic inpainting, and the existing-codec comparison suite |
| `thermal_codec.utils` | Test-image generation, matrix/text conversion |
| `thermal_codec.visualization` | Plotting, heatmaps, 3-D surfaces, image rendering |
| `thermal_codec.paths` | Repository-relative path constants used by every script |

Every module runs as `python -m thermal_codec.<subpackage>.<module>`.

## Examples

```sh
python -m thermal_codec.analysis.entropy_analysis
python -m thermal_codec.experiments.biharmonic_experiments
python -m thermal_codec.codec.run_kotlin_codec
python -m thermal_codec.data.convert_tiff_to_png input.tiff output.png
```

## Regenerating artifacts

`.npy` intermediates, and the `.jp2`/`.jxl`/`.jxr` encoder outputs, are
generated rather than committed (see the root `.gitignore`). Regenerate them by
running the script that produces them — for example
`thermal_codec.codec.encode_pngs_to_jpeg2000` for the JPEG 2000 outputs, and
the Kotlin codec (via `thermal_codec.codec.run_kotlin_codec`) for the
informativeness maps and high-frequency matrices.

The YOLO detection labels the object informativeness map depends on **are**
committed, next to their frame under `codec/<image>/<image>.txt`, so that step
does not require running a detector.
