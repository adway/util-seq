"""Combine paired AVI/legacy-test comparison chunks."""

import glob
from pathlib import Path

import pandas as pd

OUTDIR = Path(__file__).resolve().parent.parent / "comparison_results"
files = sorted(glob.glob(str(OUTDIR / "results_chunk_*.csv")))
if not files:
    raise FileNotFoundError(f"No chunk files found in {OUTDIR}")

results = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
clean = results.dropna(subset=[
    "avi_stopping_time", "legacy_stopping_time",
    "oracle_legacy_stopping_time", "avi_reject", "legacy_reject",
    "oracle_legacy_reject",
]).copy()

clean["comparison"] = clean["beta"].map(
    lambda beta: "oracle" if pd.isna(beta) else "user"
)
summary = (
    clean.groupby(["theta", "N", "alpha", "lambda", "comparison", "beta"], as_index=False, dropna=False)
    .agg(
        rho_B=("rho", "first"),
        z_oracle=("z_oracle", "first"),
        beta_oracle=("beta_oracle", "first"),
        utility_bound=("utility_bound", "first"),
        avi_mean_stopping_time=("avi_stopping_time", "mean"),
        legacy_mean_stopping_time=("legacy_stopping_time", "mean"),
        avi_mean_stopping_fraction=("avi_stopping_fraction", "mean"),
        legacy_mean_stopping_fraction=("legacy_stopping_fraction", "mean"),
        avi_power=("avi_reject", "mean"),
        legacy_power=("legacy_reject", "mean"),
        avi_early_stop_prob=("avi_stopped_early", "mean"),
        legacy_early_stop_prob=("legacy_stopped_early", "mean"),
        oracle_legacy_mean_stopping_time=("oracle_legacy_stopping_time", "mean"),
        oracle_legacy_mean_stopping_fraction=("oracle_legacy_stopping_fraction", "mean"),
        oracle_legacy_power=("oracle_legacy_reject", "mean"),
        oracle_legacy_early_stop_prob=("oracle_legacy_stopped_early", "mean"),
        n_success=("rep", "size"),
    )
)
summary["stopping_time_difference"] = (
    summary["avi_mean_stopping_time"]
    - summary["legacy_mean_stopping_time"]
)
summary["power_difference"] = summary["avi_power"] - summary["legacy_power"]
summary.to_csv(OUTDIR / "summary.csv", index=False)
