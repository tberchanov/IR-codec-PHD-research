#!/usr/bin/env python3
"""Compute averages and confidence intervals for SGC_vs_EMC.csv columns."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path
from typing import Dict, List, Tuple
from statistics import NormalDist

COLUMNS = ("SGC CC", "EMC CC")
ALPHA = 0.05


def load_numeric_columns(csv_path: Path, columns: Tuple[str, str]) -> Dict[str, List[float]]:
    """Load specified numeric columns from a CSV file."""
    data = {col: [] for col in columns}
    with csv_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            for col in columns:
                value = row.get(col)
                if value is None:
                    raise ValueError(f"Column '{col}' missing in CSV header")
                data[col].append(float(value))
    return data


def normal_critical() -> float:
    """Return the two-tailed critical value using the standard normal distribution."""
    prob = 1 - ALPHA / 2
    return float(NormalDist().inv_cdf(prob))


def mean_ci(values: List[float]) -> Tuple[float, float, float]:
    """Compute mean and 95% CI for the provided sample."""
    n = len(values)
    if n < 2:
        raise ValueError("Need at least two samples to compute a confidence interval.")
    mean_val = statistics.fmean(values)
    std_val = statistics.stdev(values)
    critical = normal_critical()
    margin = critical * std_val / math.sqrt(n)
    return mean_val, mean_val - margin, mean_val + margin


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute mean and 95%% confidence intervals for SGC and EMC CC columns."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default="SGC_vs_EMC.csv",
        help="Path to the CSV file (default: %(default)s)",
    )
    args = parser.parse_args()
    csv_path = Path(args.csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    column_data = load_numeric_columns(csv_path, COLUMNS)
    for col in COLUMNS:
        mean_val, lower, upper = mean_ci(column_data[col])
        print(f"{col}: mean={mean_val:.4f}, 95% CI=({lower:.4f}, {upper:.4f})")


if __name__ == "__main__":
    main()

