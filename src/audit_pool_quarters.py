"""Audit quarterly coverage of candidate pool P for span-transfer experiments.

Place this file in the repository's src/ directory and run:
    python3 src/audit_pool_quarters.py

Alternatively, specify the repository location with --repo-root.
Only rows assigned to P are audited; no models are trained or evaluated.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root; defaults to the parent of the script directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory; defaults to REPO_ROOT/outputs/span_transfer.",
    )
    args = parser.parse_args()
    root = args.repo_root.expanduser().resolve()
    panel_path = root / "data/interim/panel.parquet"
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else root / "outputs/span_transfer"
    )

    if not panel_path.is_file():
        raise FileNotFoundError(f"Panel not found: {panel_path}")

    panel = pd.read_parquet(panel_path)
    pool = panel.loc[panel["role"].eq("P")].copy()
    pool["date"] = pd.to_datetime(pool["date"], errors="raise")
    if pool["date"].isna().any():
        raise ValueError("Missing dates in candidate pool P.")
    pool["quarter"] = pool["date"].dt.to_period("Q").astype(str)

    if len(pool) != 509957:
        raise ValueError(f"Unexpected candidate-pool size: {len(pool):,}; expected 509,957.")
    if pool.duplicated(["symbol", "date"]).any():
        raise ValueError("Duplicate stock-day keys in candidate pool P.")
    numeric = pool.select_dtypes(include="number")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Non-finite numeric values in candidate pool P.")

    audit = pool.groupby("quarter", sort=True).agg(
        rows=("y", "size"),
        trading_days=("date", "nunique"),
        symbols=("symbol", "nunique"),
        start_date=("date", "min"),
        end_date=("date", "max"),
        news_share=("has_news", "mean"),
        mean_abs_target=("y", lambda values: values.abs().mean()),
        target_std=("y", "std"),
        mean_volatility_20d=("volatility_20d", "mean"),
    )
    expected = pd.period_range("2012Q1", "2016Q4", freq="Q").astype(str)
    if audit.index.tolist() != expected.tolist():
        raise ValueError("Unexpected quarter coverage; expected 2012Q1 through 2016Q4.")

    audit["supports_20000"] = audit["rows"].ge(20000)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "pool_quarter_audit.csv"
    audit.to_csv(output_path, index_label="quarter")

    print(audit.to_string())
    print(f"\nTotal pool rows: {len(pool):,}")
    print(f"Smallest quarter: {audit['rows'].idxmin()}")
    print(f"Minimum quarter rows: {audit['rows'].min():,}")
    print(f"Every quarter supports 20,000 rows: {audit['supports_20000'].all()}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
