"""Repository-relative path helpers.

Scripts in this package refer to sample data through these constants rather
than through absolute paths, so a checkout works from any location.
"""

from pathlib import Path

# thermal_codec/paths.py -> thermal_codec/ -> analysis-python/ -> repository root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: Root of the Python experiment project (this package's parent).
PYTHON_PROJECT_DIR = PROJECT_ROOT / "analysis-python"

#: Root of the Kotlin codec project.
KOTLIN_PROJECT_DIR = PROJECT_ROOT / "codec-kotlin"

#: Sample images, matrices and experiment outputs produced by the Kotlin codec.
KOTLIN_DATA_DIR = KOTLIN_PROJECT_DIR / "data"
