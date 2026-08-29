"""Download the Teledyne FLIR Free ADAS Thermal Dataset v2 from Kaggle.

The dataset is licensed for non-commercial research use only and may not be
redistributed, so it is not included in this repository. Fetch it locally with:

    python -m thermal_codec.data.download_flir_adas_dataset

Requires Kaggle credentials to be configured for `kagglehub` (see
https://github.com/Kaggle/kagglehub#authenticate). kagglehub caches the
download under ~/.cache/kagglehub/datasets/samdazel/.
"""

import kagglehub

DATASET = "samdazel/teledyne-flir-adas-thermal-dataset-v2"


def download_flir_adas_dataset(dataset: str = DATASET) -> str:
    """Download the dataset and return the local path kagglehub cached it to."""
    return kagglehub.dataset_download(dataset)


if __name__ == '__main__':
    print("Path to dataset files:", download_flir_adas_dataset())
