# codec-kotlin — the codec (Kotlin)

The encoder/decoder for semantics-aware compression of 16-bit thermal imagery.
Kotlin 2.0 on JDK 17, built with Gradle; the wrapper is committed, so no
toolchain setup is needed beyond a JDK.

## Build and test

```sh
./gradlew build     # compile + run the unit tests
./gradlew test      # tests only
```

## Run the codec

```sh
./gradlew run --args="\
  --image ../analysis-python/16bit_converted/030_01_D2_th.png \
  --output decoded.png \
  --labels ../analysis-python/codec/030_01_D2_th/030_01_D2_th.txt \
  --first-threshold 80.0 \
  --second-threshold 99.0 \
  --sig-coeff 1.0"
```

`./gradlew run` with no arguments prints the usage text. The process exits
non-zero on any error.

| Flag | Required | Meaning |
|---|---|---|
| `--image <path>` | yes | Input 16-bit grayscale PNG |
| `--output <path>` | yes | Output PNG for the decoded 16-bit image |
| `--labels <path>` | no | Object detections (YOLO-format `.txt`) feeding the object informativeness map |
| `--informativeness-map-path <path>` | no | Where to write the object informativeness map (`.npy`) |
| `--first-threshold <n>` | no | First-byte informativeness percentile (default 80.0) |
| `--second-threshold <n>` | no | Second-byte informativeness percentile (default 99.0) |
| `--sig-coeff <n>` | no | Quantization coefficient for informative regions (default 1.0) |
| `--nonsig-coeff <n>` | no | Quantization coefficient for non-informative regions (default 10000.0) |
| `--obj-coeff <n>` | no | Quantization coefficient for detected objects (default 1.0) |

## Source layout

| Package | What |
|---|---|
| `org.example` | `Codec.kt` — the encode/decode pipeline and the CLI; `Configs.kt` — pipeline flags |
| `org.example.method` | The algorithm: Haar transform, difference space, group codes, Huffman, segment/mini-segment processing |
| `org.example.method.quantization` | Mini-segment quantizers and the providers that select them per segment |
| `org.example.method.semantic` | Informativeness map and chessboard exclusion map |
| `org.example.method.metrics` | Compression ratio, PSNR, MSE, standard deviation |
| `org.example.data` | Sample image descriptors |
| `org.example.experiment` | Experiment drivers (ablation, rate–distortion, quantization sweeps) |
| `org.example.utils` | Image IO, byte splitting, path resolution |

**Only `org.example.CodecKt` is wired as the Gradle `mainClass`.** Every file in
`org.example.experiment` has its own `main()` and is meant to be run from the
IDE — they are research drivers, not part of the codec's public surface.

## Data

Sample images, matrices and experiment outputs live in `data/`, resolved by
`org.example.utils.Paths` relative to the working directory (the `codec-kotlin`
directory under Gradle and the IDE). Override with `PHD_DATA_DIR`.

Experiments over the FLIR ADAS dataset read `FLIR_ADAS_DIR`; see the FLIR
section of the [root README](../README.md). They skip that pass while it is
unset — the dataset is not redistributable and is therefore not in this
repository.
