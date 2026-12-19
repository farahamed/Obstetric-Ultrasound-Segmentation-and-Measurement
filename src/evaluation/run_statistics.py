"""Run statistical analysis on saved per-image biometric prediction CSVs (CPU only, no checkpoint needed).

Examples (from the repository root):
    python src/evaluation/run_statistics.py
    python src/evaluation/run_statistics.py --split test --arms raw_norm despeckled
    # Phase 3: compare a new model against the baseline
    python src/evaluation/run_statistics.py --arms raw_norm phase3_final --reference raw_norm

Reads   reports/{split}_biometric_predictions_{arm}.csv for each arm.
Writes  reports/{split}_statistical_summary.csv        (bootstrap CIs, Bland-Altman, failure counts)
        reports/{split}_relative_error_by_trimester.csv
        reports/{split}_paired_wilcoxon.csv             (every arm vs. the reference arm)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.config import RANDOM_SEED, REPORTS_DIR
from src.evaluation.stats_analysis import (
    paired_wilcoxon_comparison,
    relative_error_by_trimester,
    summarize_with_confidence_intervals,
)


def run_statistics(
    split: str = "test",
    arms: Sequence[str] = ("raw_norm", "despeckled"),
    reference: Optional[str] = None,
    exclude_for_sensitivity: Optional[Sequence[str]] = None,
    n_boot: int = 5000,
    seed: int = RANDOM_SEED,
    reports_dir: Path = REPORTS_DIR,
    output_prefix: str = "",
) -> List[pd.DataFrame]:
    """Compute and save CI summary, relative-error table, and paired tests for the given arms.

    ``output_prefix`` (e.g. ``"phase3_"``) keeps Phase 3 tables from overwriting the Phase 2 ones.
    """
    reference = reference or arms[0]
    pred = {}
    for arm in arms:
        path = reports_dir / f"{split}_biometric_predictions_{arm}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run postprocessing/evaluation for '{arm}' first.")
        pred[arm] = pd.read_csv(path)

    summary_df = pd.DataFrame(
        [summarize_with_confidence_intervals(pred[a], label=a, n_boot=n_boot, seed=seed) for a in arms]
    )
    rel_df = pd.concat([relative_error_by_trimester(pred[a], label=a) for a in arms], ignore_index=True)

    tests = []
    for arm in arms:
        if arm == reference:
            continue
        tests.append(paired_wilcoxon_comparison(pred[reference], pred[arm], reference, arm))
        if exclude_for_sensitivity:
            tests.append(
                paired_wilcoxon_comparison(
                    pred[reference], pred[arm], reference, arm, exclude_filenames=exclude_for_sensitivity
                )
            )
    tests_df = pd.concat(tests, ignore_index=True) if tests else pd.DataFrame()

    summary_df.to_csv(reports_dir / f"{output_prefix}{split}_statistical_summary.csv", index=False)
    rel_df.to_csv(reports_dir / f"{output_prefix}{split}_relative_error_by_trimester.csv", index=False)
    if not tests_df.empty:
        tests_df.to_csv(reports_dir / f"{output_prefix}{split}_paired_wilcoxon.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(f"\n=== Bootstrap 95% CIs & Bland-Altman ({split}, n_boot={n_boot}, seed={seed}) ===")
        print(summary_df.T.to_string(header=False))
        print("\n=== Relative HC error by trimester ===")
        print(rel_df.to_string(index=False))
        if not tests_df.empty:
            print(f"\n=== Paired Wilcoxon signed-rank tests (reference = {reference}) ===")
            print(tests_df.to_string(index=False))
    return [summary_df, rel_df, tests_df]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bootstrap CIs, Bland-Altman and paired tests on saved predictions.")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--arms", nargs="+", default=["raw_norm", "despeckled"])
    parser.add_argument("--reference", default=None, help="Arm every other arm is compared against.")
    parser.add_argument(
        "--exclude-for-sensitivity",
        nargs="*",
        default=None,
        help="Filenames to drop in an extra sensitivity test (e.g. a single catastrophic case).",
    )
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--output-prefix", default="", help="Prefix for the output CSVs, e.g. phase3_")
    args = parser.parse_args()
    run_statistics(
        split=args.split,
        arms=args.arms,
        reference=args.reference,
        exclude_for_sensitivity=args.exclude_for_sensitivity,
        n_boot=args.n_boot,
        output_prefix=args.output_prefix,
    )
