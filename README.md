# Semantics-Aware Compression of 16-bit Thermal Imagery

A lossy codec for 16-bit infrared images that spends its bit budget where the
image is informative. Segments carrying little information are quantized
coarsely or dropped entirely and reconstructed by biharmonic inpainting, which
buys a large compression gain at almost no perceptual cost for important information.

## How it works

1. Split the 16-bit image into MSB/LSB byte planes.
2. Partition into 8x8 segments, each split into 4-wide mini-segments.
3. Haar wavelet each mini-segment, transfer it to difference space, apply
   L-correction.
4. Build an **informativeness map** — per-segment coding cost thresholded at a
   percentile, OR'd across both byte planes and combined with object detections.
5. Quantize adaptively: fine where informative, coarse where not.
6. Drop non-informative mini-segments on a chessboard pattern.
7. Spectral-group coding.
8. On decode, restore the dropped pixels by biharmonic inpainting.

### The informativeness map

![Stages of building the informative-segment map](figures/informative-segments.png)

Each byte plane gets its own informativeness metric per 8x8 segment — `Amsb`
and `Alsb`. Thresholding those at `T_MSB` and `T_LSB` and OR-ing the results
gives the combined map `M` that every later stage keys off. Nearly all the
structure sits in the MSB plane; the LSB plane is close to noise, which is what
makes it safe to quantize hard.

### Object-informative segments

![Building the object-informative map](figures/object-informative-map.png)

*(a) input IR image; (b) informativeness map without object segments;
(c) detected object regions; (d) informativeness map with object-informative
segments.*

Segments overlapping a detected object are promoted to object-informative even
when their local statistics look flat, so a pedestrian against a uniform road
is never coarse-quantized away.

### Adaptive quantization

![Adaptive quantization vs uniform quantization](figures/adaptive-quantization.png)

*(a) input IR image; (b) after adaptive quantization; (c) after uniform quantization.*

The same average bit budget, spent two ways. The thermal signature survives in (b) and dissolves in (c).

### Mini-segment exclusion

![Mini-segment exclusion map](figures/structural-chopping.png)

*(a) informativeness map; (b) exclusion map; (c) the frame with its non-informative regions thinned.*

Inside a non-informative segment, every other 4-wide mini-segment is dropped on a chessboard pattern. The decoder fills the holes back in by biharmonic inpainting.

### Where the error lands

![RMSD with and without mini-segment exclusion](figures/loss-map.png)

*(a) input frame; (b) decoded without exclusion; (c) decoded with exclusion; (d) RMSD map without exclusion; (e) RMSD map with exclusion; (f) the effect of exclusion and inpainting on RMSD.*

Dropping and inpainting mini-segments shifts the error by up to ±1700 on
scattered individual mini-segments, and leaves the object signature — the dark region through the middle of (d) and (e) — untouched.

### Against JPEG 2000 and HEVC

![RMSD maps compared against JPEG 2000 and HEVC](figures/codecs-loss-comparison.png)

*(a) object-informative frame; (b) RMSD after the proposed method; (c) RMSD after JPEG 2000; (d) RMSD after HEVC.*

On the same frame the proposed method reaches a higher compression ratio at a lower RMSD — 11.03x at 1730, against 10.6x at 1760 for JPEG 2000 and 10.1x at 1798 for HEVC.

## Worth further research

Two parts of the pipeline are modelled analytically rather than implemented, so
the reported compression ratios are estimates rather than measurements of a
file on disk.

1. **Bitstream encoding.** The codec never emits compressed bytes. Spectral-group
   coding folds the quantized Haar coefficients into a positional code and the
   cost is estimated as `ceil(log2(code))`; the decoder reconstructs from the
   coefficients in memory rather than parsing that code back. Writing a real
   bitstream — and a decoder that reads it — would turn the estimated ratios into
   measured ones and expose any gap between the analytical cost and the actual
   one.

2. **Side-information encoding.** Each segment needs side data to be decodable:
   the four mini-segment minima, the coefficient maxima, the sign components and
   `maxL`. These are already Huffman-coded into `additionalInfoGroupsBits`, but
   that total is not added to the reported compression ratio. The informativeness
   and exclusion maps are in the same position — they are derived from the
   *original* image, so the decoder cannot regenerate them and they would have to
   be transmitted too. Folding both into the bit budget, and compressing the maps
   themselves, is what would make the ratios directly comparable with JPEG 2000
   and HEVC.

## Repository layout

| Path               | What                                                                                                      |
|--------------------|-----------------------------------------------------------------------------------------------------------|
| `codec-kotlin/`    | The codec itself implemented with Kotlin: encode/decode, Haar wavelet, quantization, informativeness and exclusion maps    |
| `analysis-python/` | The `thermal_codec` package: experiments, analysis, charts, inpainting, and comparison against JPEG 2000 / JPEG XL / JPEG XR |

## Quick start

### Codec (Kotlin, JDK 17+)

```sh
cd codec-kotlin
./gradlew run --args="\
  --image ../analysis-python/16bit_converted/030_01_D2_th.png \
  --output decoded.png \
  --labels ../analysis-python/codec/030_01_D2_th/030_01_D2_th.txt \
  --first-threshold 80.0 \
  --second-threshold 99.0 \
  --sig-coeff 1.0"
```

Run `./gradlew run` with no arguments for the full flag list, and
`./gradlew test` for the unit tests. See [`codec-kotlin/README.md`](codec-kotlin/README.md).

### Experiments (Python 3.9+)

```sh
cd analysis-python
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m thermal_codec.analysis.entropy_analysis
```

See [`analysis-python/README.md`](analysis-python/README.md).

## Dissertation

The full PhD dissertation this repository is based on is available at
[Electronic Kharkiv National University Institutional Repository](https://ekhnuir.karazin.ua/items/fed34602-3bd3-45b8-97fd-634e88a5ff83).

## License

Apache-2.0 — see [LICENSE](LICENSE).

### Attribution

- Sample turbulence imagery is from the **Open Turbulent Image Set (OTIS)** by
  J. Gilles and N. B. Ferrante, licensed CC BY 4.0
  ([doi:10.5281/zenodo.161440](https://doi.org/10.5281/zenodo.161440)).
- The thermal samples are the author's own IR-camera captures.
